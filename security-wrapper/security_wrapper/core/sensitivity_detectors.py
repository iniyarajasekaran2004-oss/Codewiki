"""Local Gitleaks and Presidio detectors. Findings never carry matched values."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GITLEAKS_ENV_VAR = "SECURITY_WRAPPER_GITLEAKS_PATH"
PRESIDIO_MODEL = "en_core_web_sm"
GITLEAKS_TIMEOUT_SECONDS = 60


def resolve_gitleaks_path() -> str:
    """Administrator-configured Gitleaks executable, else ``gitleaks`` on PATH.

    ``CODEWIKI_GITLEAKS_PATH`` is admin-only (never loaded from a repository ``.env``).
    Returns "" when nothing is found; the detector then fails closed.
    """
    configured = (os.environ.get(GITLEAKS_ENV_VAR) or os.environ.get("CODEWIKI_GITLEAKS_PATH", "")).strip()
    if configured:
        return configured
    return shutil.which("gitleaks") or ""

# PII types treated as high risk (blocked rather than redacted).
HIGH_RISK_PII_ENTITIES = frozenset({
    "CREDIT_CARD",
    "US_SSN",
    "US_BANK_NUMBER",
    "US_PASSPORT",
    "IBAN_CODE",
    "CRYPTO",
})


class DetectorError(RuntimeError):
    """Raised when a detection tool is unavailable or fails."""


# spaCy/URL recognizers misfire on ordinary code paths and component ids
# ("pkg/cli.py", "alpha/f0.py::C0"). Only these entity types are re-checked, and only
# when the whole surrounding token is a plain filesystem path with a code/config extension.
_PATH_FALSE_POSITIVE_ENTITIES = frozenset({"URL", "ORGANIZATION"})
_CODE_EXTENSIONS = frozenset({
    "py", "pyi", "java", "js", "jsx", "mjs", "cjs", "ts", "tsx", "c", "h", "cc", "cpp", "hpp",
    "cs", "go", "rs", "rb", "php", "kt", "kts", "swift", "scala", "dart", "vue", "lua", "pl",
    "sh", "bat", "ps1", "sql", "json", "yaml", "yml", "toml", "ini", "cfg", "md", "txt",
    "xml", "html", "css", "scss", "gradle", "lock", "mk", "am", "ac", "proto", "tf",
})
_PATH_SEGMENT = r"[\w.\-+~$]+"
_COMPONENT_PATH_RE = re.compile(
    rf"^(?:[A-Za-z]:[\\/])?(?:\.{{0,2}}[\\/])?(?:{_PATH_SEGMENT}[\\/])*"
    rf"(?P<file>{_PATH_SEGMENT}\.(?P<ext>[A-Za-z0-9]+))"
    r"(?::\d+)*(?:::[\w.$\-<>]+)*$"
)
_TOKEN_EDGE = "`'\"()[]{}<>,;"
# Conventional layout words; anything else (a product, customer or company name) is kept
# as an ORGANIZATION finding.
_GENERIC_PATH_WORDS = frozenset({
    "src", "source", "sources", "lib", "libs", "pkg", "pkgs", "package", "packages", "cmd",
    "bin", "main", "java", "kotlin", "python", "js", "web", "app", "apps", "api", "cli",
    "util", "utils", "common", "core", "base", "test", "tests", "spec", "specs", "docs", "doc",
    "mod", "module", "modules", "sub", "dir", "repo", "usr", "local", "home", "var", "opt",
    "etc", "tmp", "build", "dist", "out", "target", "config", "configs", "conf", "setup",
    "init", "index", "helper", "helpers", "model", "models", "view", "views", "controller",
    "service", "services", "handler", "handlers", "server", "client", "alpha", "beta", "gamma", "delta", "epsilon", "omega",
    "foo", "bar", "baz", "example", "examples", "sample", "samples", "demo", "script",
    "scripts", "tool", "tools", "internal", "public", "private", "static", "assets", "data",
    "types", "type", "com", "org", "net", "io", "file", "files", "run", "make", "makefile",
    "dockerfile", "readme", "license", "package", "requirements", "pyproject", "gradle",
    "pom", "cargo", "go", "rs", "rb", "cc", "cpp", "hpp",
})


def _surrounding_token(content: str, start: int, end: int) -> str:
    left, right = start, end
    while left > 0 and not content[left - 1].isspace():
        left -= 1
    while right < len(content) and not content[right].isspace():
        right += 1
    return content[left:right].strip(_TOKEN_EDGE).rstrip(":.")


def is_code_path_token(token: str) -> bool:
    """True for a plain relative/absolute file path or ``path::name`` component id.

    URLs (scheme, ``www.``, host-first paths such as ``example.com/x.py``), e-mail-like
    tokens, queries and fragments never qualify, and neither do non-code extensions.
    """
    match = _COMPONENT_PATH_RE.match(token)
    if not match or match.group("ext").lower() not in _CODE_EXTENSIONS:
        return False
    if token.lower().startswith("www."):
        return False
    path = re.sub(r"^[A-Za-z]:[\\/]", "", token.split("::", 1)[0])
    segments = [s for s in re.split(r"[\\/]", path) if s]
    if len(segments) > 1:
        first = segments[0]
        if "." in first.strip(".") and not first.startswith("."):
            return False
    return True


def _path_words(token: str) -> list[str]:
    path = re.sub(r"^[A-Za-z]:[\\/]", "", token.split("::", 1)[0])
    path = re.sub(r"(?::\d+)+$", "", path)
    words: list[str] = []
    for segment in re.split(r"[\\/]", path):
        for part in re.split(r"[\W_]+", segment):
            words.extend(w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", part))
    return words


def _is_generic_path(token: str) -> bool:
    """True when every word in the path is conventional code-layout vocabulary.

    A name that could identify an organization or customer ("customers/acme/x.py") is
    not generic, so an ORGANIZATION finding on it is kept and redacted.
    """
    words = _path_words(token)
    return bool(words) and all(
        w in _GENERIC_PATH_WORDS or w in _CODE_EXTENSIONS or w.isdigit() or re.fullmatch(r"[a-z]\d*", w)
        for w in words
    )


def drop_path_false_positives(content: str, findings: list["PiiFinding"]) -> list["PiiFinding"]:
    kept = []
    for f in findings:
        if f.entity_type in _PATH_FALSE_POSITIVE_ENTITIES:
            token = _surrounding_token(content, f.start, f.end)
            if is_code_path_token(token) and (
                f.entity_type == "URL" or _is_generic_path(token)
            ):
                continue
        kept.append(f)
    return kept


@dataclass(frozen=True)
class SecretFinding:
    rule_id: str


@dataclass(frozen=True)
class PiiFinding:
    entity_type: str
    start: int
    end: int
    score: float


class GitleaksDetector:
    def __init__(self, executable: str | Path | None = None, timeout: int = GITLEAKS_TIMEOUT_SECONDS) -> None:
        self._executable = str(executable) if executable else resolve_gitleaks_path()
        self._timeout = timeout

    def ensure_available(self) -> None:
        if not self._executable or not Path(self._executable).is_file():
            raise DetectorError("Gitleaks executable not found")

    def scan(self, content: str) -> list[SecretFinding]:
        self.ensure_available()

        with tempfile.TemporaryDirectory(prefix="cw_gitleaks_") as tmp:
            source = Path(tmp) / "content.txt"
            report = Path(tmp) / "report.json"
            source.write_text(content, encoding="utf-8")
            cmd = [
                self._executable, "dir", str(source),
                "--report-format", "json",
                "--report-path", str(report),
                "--redact",
                "--no-banner",
                "--no-color",
                "--log-level", "error",
                "--exit-code", "2",
            ]
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, timeout=self._timeout, check=False, shell=False
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise DetectorError("Gitleaks could not be executed") from exc

            if proc.returncode not in (0, 2):
                raise DetectorError("Gitleaks exited with an error")
            if proc.returncode == 0:
                return []

            try:
                data = json.loads(report.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise DetectorError("Gitleaks report could not be read") from exc
            if not isinstance(data, list):
                raise DetectorError("Gitleaks report was malformed")
            return [SecretFinding(str(item.get("RuleID") or "secret")) for item in data if isinstance(item, dict)]


class PresidioDetector:
    """Presidio analyzer/anonymizer pinned to the already-installed small spaCy model."""

    def __init__(self, model_name: str = PRESIDIO_MODEL, score_threshold: float = 0.5) -> None:
        self._model_name = model_name
        self._threshold = score_threshold
        self._analyzer: Any = None
        self._anonymizer: Any = None

    def ensure_ready(self) -> None:
        self._load()

    def _load(self) -> None:
        if self._analyzer is not None and self._anonymizer is not None:
            return
        try:
            import spacy
            from presidio_analyzer import AnalyzerEngine
            from presidio_analyzer.nlp_engine import NlpEngineProvider
            from presidio_anonymizer import AnonymizerEngine

            if not spacy.util.is_package(self._model_name):
                raise DetectorError("Required spaCy model is not installed")
            nlp_engine = NlpEngineProvider(nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": self._model_name}],
            }).create_engine()
            analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
            anonymizer = AnonymizerEngine()
            self._analyzer, self._anonymizer = analyzer, anonymizer
        except DetectorError:
            raise
        except Exception as exc:
            raise DetectorError("Presidio could not be initialized") from exc

    def analyze(self, content: str) -> list[PiiFinding]:
        self._load()
        try:
            results = self._analyzer.analyze(text=content, language="en", score_threshold=self._threshold)
        except Exception as exc:
            raise DetectorError("Presidio analysis failed") from exc
        findings = [PiiFinding(r.entity_type, r.start, r.end, r.score) for r in results]
        return drop_path_false_positives(content, findings)

    def anonymize(self, content: str, findings: list[PiiFinding]) -> str:
        self._load()
        try:
            from presidio_analyzer import RecognizerResult
            from presidio_anonymizer.entities import OperatorConfig

            results = [RecognizerResult(f.entity_type, f.start, f.end, f.score) for f in findings]
            operators = {"DEFAULT": OperatorConfig("replace", {"new_value": "[REDACTED]"})}
            return self._anonymizer.anonymize(text=content, analyzer_results=results, operators=operators).text
        except Exception as exc:
            raise DetectorError("Presidio anonymization failed") from exc
