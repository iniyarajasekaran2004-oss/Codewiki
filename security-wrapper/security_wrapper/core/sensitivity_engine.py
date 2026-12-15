"""Configurable, non-integrated content sensitivity detection."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Protocol

from .sensitivity_detectors import (
    HIGH_RISK_PII_ENTITIES,
    PRESIDIO_MODEL,
    DetectorError,
    GitleaksDetector,
    PresidioDetector,
    resolve_gitleaks_path,
)

logger = logging.getLogger(__name__)

# TEMPORARY DIAGNOSTIC: only these fixed, content-free messages may be logged.
_SAFE_DETECTOR_MESSAGES = frozenset({
    "Gitleaks executable not found",
    "Gitleaks could not be executed",
    "Gitleaks exited with an error",
    "Gitleaks report could not be read",
    "Gitleaks report was malformed",
    "Required spaCy model is not installed",
    "Presidio could not be initialized",
    "Presidio analysis failed",
    "Presidio anonymization failed",
})


def _append_diagnostic_line(line: str) -> None:
    # TEMPORARY DIAGNOSTIC: best-effort, never affects the fail-closed outcome.
    try:
        target = Path(tempfile.gettempdir()) / "codewiki_sensitivity_diag.log"
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} pid={os.getpid()} {line}\n")
    except Exception:
        pass


def _safe_chain_summary(exc: BaseException, max_depth: int = 4) -> str:
    parts: list[str] = []
    current: BaseException | None = exc
    while current is not None and len(parts) < max_depth:
        name = type(current).__name__
        message = str(current)
        if isinstance(current, DetectorError) and message in _SAFE_DETECTOR_MESSAGES:
            name = f"{name}({message})"
        parts.append(name)
        current = current.__cause__
    return " <- ".join(parts)


class SensitivityDecision(str, Enum):
    ALLOW = "ALLOW"
    REDACT = "REDACT"
    BLOCK = "BLOCK"


ALLOWED_DECISIONS = {
    SensitivityDecision.ALLOW.value,
    SensitivityDecision.REDACT.value,
    SensitivityDecision.BLOCK.value,
}


class SensitivityPolicyError(ValueError):
    """Raised when a sensitivity policy is missing required or invalid configuration."""


@dataclass(frozen=True)
class SensitivityResult:
    decision: SensitivityDecision
    detected_category: str | None
    finding_count: int
    sanitized_content: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class _SensitivityRule:
    category: str
    action: SensitivityDecision
    pattern: re.Pattern[str]
    replacement: str


class SensitivityEngine:
    """Apply external regex policies and fail closed on invalid or failed detection."""

    def __init__(
        self,
        policy_path: str | Path | None = None,
        policy: Mapping[str, Any] | None = None,
        gitleaks: GitleaksDetector | None = None,
        presidio: PresidioDetector | None = None,
    ) -> None:
        self._gitleaks = gitleaks
        self._presidio = presidio
        if policy_path is not None and policy is not None:
            raise SensitivityPolicyError("Provide policy_path or policy, not both")

        if policy is not None:
            raw_policy = dict(policy)
        elif policy_path is not None:
            raw_policy = self._load_policy(Path(policy_path))
        else:
            raw_policy = {"rules": []}

        self._rules = self._validate_policy(raw_policy)

    @staticmethod
    def _load_policy(path: Path) -> Mapping[str, Any]:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise SensitivityPolicyError("Sensitivity policy could not be read") from exc

        suffix = path.suffix.lower()
        try:
            if suffix == ".json":
                data = json.loads(text)
            elif suffix in {".yaml", ".yml"}:
                try:
                    import yaml
                except ImportError as exc:
                    raise SensitivityPolicyError("YAML policy support is unavailable") from exc
                data = yaml.safe_load(text)
            else:
                raise SensitivityPolicyError("Sensitivity policy must use JSON or YAML")
        except SensitivityPolicyError:
            raise
        except Exception as exc:
            raise SensitivityPolicyError("Sensitivity policy could not be parsed") from exc

        if not isinstance(data, Mapping):
            raise SensitivityPolicyError("Sensitivity policy root must be an object")
        return data

    @staticmethod
    def _compile_flags(raw_flags: Any) -> int:
        if raw_flags is None:
            return 0
        if not isinstance(raw_flags, list) and not isinstance(raw_flags, str):
            raise SensitivityPolicyError("Rule flags must be a string or list")

        names = raw_flags if isinstance(raw_flags, list) else raw_flags.split("|")
        flags = 0
        supported = {
            "IGNORECASE": re.IGNORECASE,
            "MULTILINE": re.MULTILINE,
            "DOTALL": re.DOTALL,
        }
        for name in names:
            if not isinstance(name, str) or name.strip().upper() not in supported:
                raise SensitivityPolicyError("Sensitivity rule contains an unsupported regex flag")
            flags |= supported[name.strip().upper()]
        return flags

    @classmethod
    def _validate_policy(cls, policy: Mapping[str, Any]) -> tuple[_SensitivityRule, ...]:
        if not isinstance(policy, Mapping):
            raise SensitivityPolicyError("Sensitivity policy root must be an object")

        raw_rules = policy.get("rules", [])
        if not isinstance(raw_rules, list):
            raise SensitivityPolicyError("Sensitivity policy rules must be a list")

        rules: list[_SensitivityRule] = []
        for index, raw in enumerate(raw_rules):
            if not isinstance(raw, Mapping):
                raise SensitivityPolicyError(f"Sensitivity rule {index} must be an object")

            category = raw.get("category")
            pattern_text = raw.get("regex")
            action_text = raw.get("action")

            if not isinstance(category, str) or not category.strip():
                raise SensitivityPolicyError(f"Sensitivity rule {index} has no valid category")
            if not isinstance(pattern_text, str) or not pattern_text:
                raise SensitivityPolicyError(f"Sensitivity rule {index} has no valid regex")
            if not isinstance(action_text, str) or action_text.upper() not in ALLOWED_DECISIONS:
                raise SensitivityPolicyError(f"Sensitivity rule {index} has no valid action")

            try:
                pattern = re.compile(pattern_text, cls._compile_flags(raw.get("flags")))
            except re.error as exc:
                raise SensitivityPolicyError(f"Sensitivity rule {index} has an invalid regex") from exc

            replacement = raw.get("replacement", "[REDACTED]")
            if not isinstance(replacement, str):
                raise SensitivityPolicyError(f"Sensitivity rule {index} has an invalid replacement")

            rules.append(
                _SensitivityRule(
                    category=category.strip(),
                    action=SensitivityDecision(action_text.upper()),
                    pattern=pattern,
                    replacement=replacement,
                )
            )
        return tuple(rules)

    def detect(self, content: str, source_name: str | None = None) -> SensitivityResult:
        """Classify content without returning matched sensitive values."""
        if not isinstance(content, str):
            return SensitivityResult(
                SensitivityDecision.BLOCK,
                "detection",
                0,
                None,
                "Detection input was not text",
            )

        sanitized = content
        categories: list[str] = []
        finding_count = 0
        highest = SensitivityDecision.ALLOW

        try:
            for rule in self._rules:
                if rule.action == SensitivityDecision.BLOCK:
                    matches = tuple(rule.pattern.finditer(sanitized))
                    count = len(matches)
                    if count:
                        finding_count += count
                        categories.append(rule.category)
                        highest = SensitivityDecision.BLOCK
                elif rule.action == SensitivityDecision.REDACT:
                    sanitized, count = self._apply_redaction(rule, sanitized)
                    if count:
                        finding_count += count
                        categories.append(rule.category)
                        if highest == SensitivityDecision.ALLOW:
                            highest = SensitivityDecision.REDACT

            if self._gitleaks is not None:
                secrets = self._gitleaks.scan(sanitized)
                if secrets:
                    finding_count += len(secrets)
                    categories.extend(f"secret:{s.rule_id}" for s in secrets)
                    highest = SensitivityDecision.BLOCK

            if self._presidio is not None:
                pii = self._presidio.analyze(sanitized)
                if pii:
                    finding_count += len(pii)
                    categories.extend(f"pii:{p.entity_type}" for p in pii)
                    if any(p.entity_type in HIGH_RISK_PII_ENTITIES for p in pii):
                        highest = SensitivityDecision.BLOCK
                    else:
                        sanitized = self._presidio.anonymize(sanitized, pii)
                        if highest == SensitivityDecision.ALLOW:
                            highest = SensitivityDecision.REDACT
        except Exception:
            return SensitivityResult(
                SensitivityDecision.BLOCK,
                "detection",
                0,
                None,
                "Detection failed; content blocked as a fail-closed safeguard",
            )

        if highest == SensitivityDecision.BLOCK:
            return SensitivityResult(
                highest,
                ", ".join(dict.fromkeys(categories)) or None,
                finding_count,
                None,
                "Block rule or high-risk detection matched content",
            )

        if highest == SensitivityDecision.REDACT:
            return SensitivityResult(
                highest,
                ", ".join(dict.fromkeys(categories)) or None,
                finding_count,
                sanitized,
                "Redaction rule or PII detection matched content",
            )

        return SensitivityResult(
            SensitivityDecision.ALLOW,
            None,
            0,
            content,
            "No configured sensitivity rule matched",
        )

    @staticmethod
    def _apply_redaction(rule: _SensitivityRule, content: str) -> tuple[str, int]:
        return rule.pattern.subn(lambda _match: rule.replacement, content)


class SensitivityInitializationError(RuntimeError):
    """Raised when the default sensitivity engine cannot be built (fail closed)."""


class _HasPolicyPath(Protocol):
    sensitivity_policy_path: str | None


_factory_lock = threading.Lock()
_detectors: tuple[GitleaksDetector, PresidioDetector] | None = None
_detectors_key: str | None = None
_engine_cache: dict[tuple, SensitivityEngine] = {}


def _get_detectors(gitleaks_path: str) -> tuple[GitleaksDetector, PresidioDetector]:
    global _detectors, _detectors_key
    if _detectors is not None and _detectors_key == gitleaks_path:
        return _detectors
    gitleaks = GitleaksDetector(gitleaks_path)
    presidio = PresidioDetector(PRESIDIO_MODEL)
    step = "gitleaks.ensure_available"
    try:
        gitleaks.ensure_available()
        step = "presidio.ensure_ready"
        presidio.ensure_ready()
    except DetectorError as exc:
        logger.warning(
            "Sensitivity detector initialization failed at %s: %s",
            step,
            _safe_chain_summary(exc),
        )
        _append_diagnostic_line(f"failed at {step}: {_safe_chain_summary(exc)}")
        raise SensitivityInitializationError(
            "Required sensitivity detector could not be initialized"
        ) from exc
    _detectors, _detectors_key = (gitleaks, presidio), gitleaks_path
    return _detectors


def get_default_sensitivity_engine(
    config: _HasPolicyPath | None = None,
    gitleaks_path: str | Path | None = None,
) -> SensitivityEngine:
    """Return the production engine with Gitleaks and Presidio always enabled.

    The optional organization policy comes only from ``config.sensitivity_policy_path``.
    Raises SensitivityInitializationError or SensitivityPolicyError (fail closed);
    a broken setup is never cached.
    """
    # The administrator environment variable is the fallback so callers without a Config
    # (graph caches, updater) are still governed by the same organization policy.
    # Without an administrator-configured executable, fall back to PATH; if neither exists
    # the detector fails to initialize and the engine fails closed.
    gitleaks_path = str(gitleaks_path) if gitleaks_path else resolve_gitleaks_path()
    policy_path = (
        getattr(config, "sensitivity_policy_path", None) if config is not None else None
    ) or os.environ.get("SECURITY_WRAPPER_POLICY") or os.environ.get("CODEWIKI_SENSITIVITY_POLICY") or None
    stamp: tuple = (None, 0, 0)
    if policy_path:
        try:
            st = Path(policy_path).stat()
        except OSError as exc:
            raise SensitivityPolicyError("Sensitivity policy could not be read") from exc
        stamp = (str(Path(policy_path).resolve()), st.st_mtime_ns, st.st_size)

    with _factory_lock:
        key = stamp + (str(gitleaks_path),)
        cached = _engine_cache.get(key)
        if cached is not None:
            return cached
        gitleaks, presidio = _get_detectors(str(gitleaks_path))
        engine = SensitivityEngine(
            policy_path=policy_path or None, gitleaks=gitleaks, presidio=presidio
        )
        _engine_cache.clear()
        _engine_cache[key] = engine
        return engine


def reset_default_sensitivity_engine() -> None:
    """Drop cached engine and detectors (used by tests and policy reloads)."""
    global _detectors, _detectors_key
    with _factory_lock:
        _detectors, _detectors_key = None, None
        _engine_cache.clear()
