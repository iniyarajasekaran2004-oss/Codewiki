"""Synthetic tests: MCP boundary screening, path/organization sensitivity, identifier
screening and the administrator-configured Gitleaks executable."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from codewiki.mcp.tools import code_reader, prompt_server
from codewiki.src.be.dependency_analyzer.utils import ingestion_gate as ig
from codewiki.src.be.dependency_analyzer.utils import sensitivity_detectors as sd
from codewiki.src.be.dependency_analyzer.utils import sensitivity_engine as se
from codewiki.src.be.dependency_analyzer.utils.sensitivity_engine import (
    SensitivityDecision,
    SensitivityResult,
)
from codewiki.src.be.prompt_screening import screen_json_strings
from codewiki.src.config import ADMIN_ONLY_ENV_VARS, load_dotenv_safely

PII = "synthetic-pii-marker"
BLOCK = "synthetic-block-marker"


class StubEngine:
    def detect(self, content, source_name=None):
        if BLOCK in content:
            return SensitivityResult(SensitivityDecision.BLOCK, "secret:synthetic", 1, None, "")
        if PII in content:
            return SensitivityResult(
                SensitivityDecision.REDACT, "pii:SYNTHETIC", 1, content.replace(PII, "[REDACTED]"), ""
            )
        return SensitivityResult(SensitivityDecision.ALLOW, None, 0, content, "")


@pytest.fixture
def stub(monkeypatch):
    ig.reset_gate_cache()
    monkeypatch.setattr(ig, "get_default_sensitivity_engine", lambda config=None: StubEngine())
    yield
    ig.reset_gate_cache()


@pytest.fixture
def engine_down(monkeypatch):
    ig.reset_gate_cache()

    def down(config=None):
        raise RuntimeError("engine down")

    monkeypatch.setattr(ig, "get_default_sensitivity_engine", down)
    yield
    ig.reset_gate_cache()


# ---- 1a. MCP code_reader ----


class _Workspace:
    def __init__(self, root):
        self.root = Path(root)
        (self.root / "sources").mkdir(exist_ok=True)

    def write_component_source(self, cid, source, lang):
        path = self.root / "sources" / (cid.replace("/", "_").replace(":", "_") + ".txt")
        path.write_text(source, encoding="utf-8")
        return path


def _store(tmp_path, **sources):
    comps = {k: SimpleNamespace(source_code=v, language="python") for k, v in sources.items()}
    session = SimpleNamespace(components=comps, workspace=_Workspace(tmp_path))
    return SimpleNamespace(get=lambda sid: session)


def _read_ws(tmp_path, cid, **sources):
    out = json.loads(
        code_reader.handle_read_code_components(
            {"session_id": "s", "component_ids": [cid]}, _store(tmp_path, **sources)
        )
    )
    return out, (tmp_path / "sources").glob("*")


def _written_text(tmp_path):
    return "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "sources").glob("*"))


def test_mcp_code_reader_allow(stub, tmp_path):
    _read_ws(tmp_path, "a", a="plain = 1")
    assert "plain = 1" in _written_text(tmp_path)


def test_mcp_code_reader_redact(stub, tmp_path):
    _read_ws(tmp_path, "a", a=f"v = {PII}")
    text = _written_text(tmp_path)
    assert PII not in text and "[REDACTED]" in text


def test_mcp_code_reader_block(stub, tmp_path):
    _read_ws(tmp_path, "a", a=f"k = {BLOCK}")
    text = _written_text(tmp_path)
    assert BLOCK not in text and "withheld" in text


def test_mcp_code_reader_fails_closed(engine_down, tmp_path):
    _read_ws(tmp_path, "a", a="synthetic-secret-content")
    text = _written_text(tmp_path)
    assert "synthetic-secret-content" not in text and "withheld" in text


def test_mcp_code_reader_screens_returned_identifiers(stub, tmp_path):
    out, _ = _read_ws(tmp_path, f"pkg/{PII}.py::C", **{f"pkg/{PII}.py::C": "x = 1"})
    assert PII not in json.dumps(out)


# ---- 1b. MCP prompt_server ----


def _prompt(prompt_type, variables):
    return json.loads(
        prompt_server.handle_get_prompt(
            {"prompt_type": prompt_type, "variables": variables}, SimpleNamespace()
        )
    )["content"]


def test_mcp_prompt_allow(stub):
    assert "plain_module" in _prompt("system_leaf", {"module_name": "plain_module"})


def test_mcp_prompt_redacts_variables(stub):
    out = _prompt("user", {"module_name": "m", "formatted_core_component_codes": f"v = {PII}"})
    assert PII not in out and "[REDACTED]" in out


def test_mcp_prompt_blocks_variables(stub):
    out = _prompt("overview_repo", {"repo_name": "r", "repo_structure": {"a": f"k = {BLOCK}"}})
    assert BLOCK not in out


def test_mcp_prompt_fails_closed(engine_down):
    out = _prompt("user", {"module_name": "m", "formatted_core_component_codes": "synthetic-secret-content"})
    assert "synthetic-secret-content" not in out


# ---- 3. identifiers ----


def test_screen_json_strings_allow_redact_block(stub):
    data = {"docker": [{"path": "Dockerfile"}, {"path": f"a/{PII}.py"}, {"path": f"b/{BLOCK}.py"}]}
    out = json.dumps(screen_json_strings(data))
    assert "Dockerfile" in out and PII not in out and BLOCK not in out
    assert "[REDACTED]" in out


def test_screen_json_strings_screens_keys(stub):
    assert PII not in json.dumps(screen_json_strings({f"k_{PII}": 1}))


def test_screen_json_strings_fails_closed(engine_down):
    out = json.dumps(screen_json_strings({"files": [{"path": "synthetic-secret-path.py"}]}))
    assert "synthetic-secret-path" not in out


def test_cluster_warning_identifier_is_screened(stub, caplog):
    from codewiki.src.be import cluster_modules

    with caplog.at_level("WARNING"):
        cluster_modules.format_potential_core_components([f"pkg/{PII}.py::C"], {})
    assert PII not in caplog.text and "Skipping invalid leaf node" in caplog.text


# ---- 2. path / organization sensitivity ----


def _org(text, needle):
    start = text.index(needle)
    return sd.PiiFinding("ORGANIZATION", start, start + len(needle), 0.85)


def test_ordinary_path_organization_false_positive_dropped():
    text = "pkg/cli.py"
    assert sd.drop_path_false_positives(text, [_org(text, "pkg")]) == []
    assert sd.drop_path_false_positives(text, [_org(text, "pkg/cli.py")]) == []


def test_component_id_organization_false_positive_dropped():
    text = "alpha/f0.py::C0"
    assert sd.drop_path_false_positives(text, [_org(text, "alpha")]) == []


def test_customer_name_in_path_is_not_exempted():
    text = "customers/acme/x.py"
    finding = _org(text, "acme")
    assert sd.drop_path_false_positives(text, [finding]) == [finding]


@pytest.mark.parametrize("text", ["src/AcmeCorp/x.py", "C:\\repo\\globex\\a.py", "pkg/initech_billing.py::Bill"])
def test_other_organization_names_in_paths_kept(text):
    finding = _org(text, text.split("/")[-1].split("\\")[-1])
    assert sd.drop_path_false_positives(text, [finding]) == [finding]


def test_url_finding_on_plain_path_still_dropped_but_url_kept():
    text = "pkg/cli.py https://example.com/x"
    start = text.index("cli.py")
    safe = sd.PiiFinding("URL", start, start + 6, 0.5)
    real_start = text.index("https")
    real = sd.PiiFinding("URL", real_start, len(text), 0.9)
    assert sd.drop_path_false_positives(text, [safe, real]) == [real]


@pytest.fixture(scope="module")
def presidio():
    detector = sd.PresidioDetector()
    try:
        detector.ensure_ready()
    except sd.DetectorError:
        pytest.skip("Presidio/spaCy model not available")
    return detector


def test_real_presidio_ordinary_paths_clean(presidio):
    for token in ("pkg/cli.py", "alpha/f0.py::C0"):
        assert not [f for f in presidio.analyze(token) if f.entity_type in ("URL", "ORGANIZATION")]


# ---- 4. gitleaks portability ----


def test_no_hardcoded_user_path():
    source = Path(sd.__file__).read_text(encoding="utf-8")
    assert "i.rajasekaran" not in source and not hasattr(sd, "GITLEAKS_PATH")


def test_admin_configured_gitleaks_path_used(monkeypatch, tmp_path):
    exe = tmp_path / "gitleaks-custom"
    exe.write_text("x")
    monkeypatch.setenv(sd.GITLEAKS_ENV_VAR, str(exe))
    assert sd.resolve_gitleaks_path() == str(exe)
    assert sd.GitleaksDetector()._executable == str(exe)


def test_falls_back_to_path_lookup(monkeypatch):
    monkeypatch.delenv(sd.GITLEAKS_ENV_VAR, raising=False)
    monkeypatch.setattr(sd.shutil, "which", lambda name: "/opt/bin/gitleaks")
    assert sd.resolve_gitleaks_path() == "/opt/bin/gitleaks"


def test_missing_gitleaks_fails_closed(monkeypatch, tmp_path):
    monkeypatch.delenv(sd.GITLEAKS_ENV_VAR, raising=False)
    monkeypatch.setattr(sd.shutil, "which", lambda name: None)
    se.reset_default_sensitivity_engine()
    try:
        with pytest.raises(se.SensitivityInitializationError):
            se.get_default_sensitivity_engine()
    finally:
        se.reset_default_sensitivity_engine()


def test_nonexistent_configured_gitleaks_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv(sd.GITLEAKS_ENV_VAR, str(tmp_path / "nope.exe"))
    with pytest.raises(sd.DetectorError):
        sd.GitleaksDetector().ensure_available()


def test_dotenv_cannot_set_gitleaks_path(monkeypatch, tmp_path):
    assert sd.GITLEAKS_ENV_VAR in ADMIN_ONLY_ENV_VARS
    monkeypatch.delenv(sd.GITLEAKS_ENV_VAR, raising=False)
    env = tmp_path / ".env"
    env.write_text(f"{sd.GITLEAKS_ENV_VAR}=/tmp/evil\n")
    load_dotenv_safely(dotenv_path=str(env), override=True)
    import os

    assert os.environ.get(sd.GITLEAKS_ENV_VAR) is None
