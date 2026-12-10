"""Synthetic regression tests: directory-listing screening, admin-only Mermaid flag,
and caw_toolkit read paths."""

import asyncio
import importlib
import os
import sys
import types
from types import SimpleNamespace

import pytest

from codewiki.src import config as config_mod
from codewiki.src.be import utils
from codewiki.src.be.agent_tools import str_replace_editor as sre
from codewiki.src.be.dependency_analyzer.utils import ingestion_gate as ig
from codewiki.src.be.dependency_analyzer.utils.sensitivity_engine import (
    SensitivityDecision,
    SensitivityResult,
)

PII = "synthetic-pii-marker"
BLOCK = "synthetic-block-marker"
BOOM = "synthetic-scan-failure"
FLAG = "CODEWIKI_ALLOW_REMOTE_MERMAID_VALIDATION"


class StubEngine:
    def detect(self, content, source_name=None):
        if BOOM in content:
            raise RuntimeError("scanner exploded")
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


# ---- 1. directory listing ----


def _fake_find(monkeypatch, entries):
    def run(*args, **kwargs):
        out = "\n".join(entries).encode()
        return SimpleNamespace(stdout=out, stderr=b"")

    monkeypatch.setattr(sre.subprocess, "run", run)


def _list(tmp_path, screen_reads=True):
    tool = sre.EditTool({}, None, screen_reads=screen_reads)
    tool.view(tmp_path)
    return "\n".join(tool.logs)


def test_listing_allows_clean_names(stub, monkeypatch, tmp_path):
    _fake_find(monkeypatch, [str(tmp_path), f"{tmp_path}/main.py", f"{tmp_path}/util.py"])
    out = _list(tmp_path)
    assert "main.py" in out and "util.py" in out


def test_listing_redacts_sensitive_portion(stub, monkeypatch, tmp_path):
    _fake_find(monkeypatch, [f"{tmp_path}/main.py", f"{tmp_path}/report_{PII}.txt"])
    out = _list(tmp_path)
    assert PII not in out and "[REDACTED]" in out and "main.py" in out


def test_listing_blocks_unsafe_entry_only(stub, monkeypatch, tmp_path):
    _fake_find(monkeypatch, [f"{tmp_path}/main.py", f"{tmp_path}/{BLOCK}.key"])
    out = _list(tmp_path)
    assert BLOCK not in out and "withheld" in out and "main.py" in out


def test_listing_entry_fails_closed_on_screening_error(stub, monkeypatch, tmp_path):
    _fake_find(monkeypatch, [f"{tmp_path}/main.py", f"{tmp_path}/{BOOM}.txt"])
    out = _list(tmp_path)
    assert BOOM not in out and "withheld" in out


def test_listing_fails_closed_when_engine_unavailable(monkeypatch, tmp_path):
    ig.reset_gate_cache()

    def down(config=None):
        raise RuntimeError("engine down")

    monkeypatch.setattr(ig, "get_default_sensitivity_engine", down)
    _fake_find(monkeypatch, [f"{tmp_path}/main.py"])
    out = _list(tmp_path)
    assert "main.py" not in out and "withheld" in out


def test_generated_docs_listing_not_screened(monkeypatch, tmp_path):
    def down(config=None):
        raise AssertionError("engine must not be used for docs listings")

    monkeypatch.setattr(ig, "get_default_sensitivity_engine", down)
    _fake_find(monkeypatch, [f"{tmp_path}/{PII}.md"])
    assert PII in _list(tmp_path, screen_reads=False)


def test_listing_path_safety_preserved(stub, tmp_path):
    from codewiki.src.be.agent_tools.str_replace_editor import str_replace_editor

    deps = SimpleNamespace(
        registry={},
        absolute_repo_path=str(tmp_path),
        absolute_docs_path=str(tmp_path / "docs"),
        allowed_write_paths=None,
    )
    ctx = SimpleNamespace(deps=deps)
    assert "escapes" in asyncio.run(str_replace_editor(ctx, "repo", "view", path="../"))
    assert "must be relative" in asyncio.run(
        str_replace_editor(ctx, "repo", "view", path=str(tmp_path))
    )


# ---- 2. Mermaid administrator control ----


@pytest.mark.parametrize("name", [FLAG, "MERMAID_INK_SERVER"])
def test_dotenv_cannot_set_admin_only_mermaid_vars(monkeypatch, tmp_path, name):
    monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"{name}=1\n")
    config_mod.load_dotenv_safely(dotenv_path=env_file, override=True)
    assert name not in os.environ


def test_dotenv_cannot_override_admin_value(monkeypatch, tmp_path):
    monkeypatch.setenv(FLAG, "0")
    env_file = tmp_path / ".env"
    env_file.write_text(f"{FLAG}=1\n")
    config_mod.load_dotenv_safely(dotenv_path=env_file, override=True)
    assert os.environ[FLAG] == "0"


def test_dotenv_enablement_attempt_leaves_remote_validation_off(monkeypatch, tmp_path):
    monkeypatch.delenv(FLAG, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"{FLAG}=1\n")
    config_mod.load_dotenv_safely(dotenv_path=env_file, override=True)
    mod = importlib.reload(utils)
    try:
        assert mod._REMOTE_MERMAID_ENABLED is False
    finally:
        importlib.reload(utils)


def test_admin_process_env_still_enables(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    mod = importlib.reload(utils)
    try:
        assert mod._REMOTE_MERMAID_ENABLED is True
    finally:
        monkeypatch.delenv(FLAG, raising=False)
        importlib.reload(utils)


def test_config_has_no_remote_mermaid_option():
    fields = set(config_mod.Config.__dataclass_fields__)
    assert not any("mermaid" in f.lower() for f in fields)


# ---- 3. caw_toolkit read path ----


@pytest.fixture
def caw_toolkit(monkeypatch):
    class _ToolKit:
        def __init_subclass__(cls, **kwargs):
            pass

    fake_caw = types.ModuleType("caw")
    fake_caw.ToolKit = _ToolKit
    fake_caw.tool = lambda **kw: (lambda fn: fn)
    fake_mcp = types.ModuleType("mcp")
    fake_server = types.ModuleType("mcp.server")
    fake_fastmcp = types.ModuleType("mcp.server.fastmcp")
    fake_fastmcp.Context = object
    for name, mod in {
        "caw": fake_caw,
        "mcp": fake_mcp,
        "mcp.server": fake_server,
        "mcp.server.fastmcp": fake_fastmcp,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "codewiki.src.be.caw_toolkit", raising=False)
    mod = importlib.import_module("codewiki.src.be.caw_toolkit")
    yield mod
    sys.modules.pop("codewiki.src.be.caw_toolkit", None)


def _toolkit(mod, **sources):
    comps = {k: SimpleNamespace(source_code=v) for k, v in sources.items()}
    tk = object.__new__(mod.CawToolKit)
    tk._deps = SimpleNamespace(components=comps)
    return tk


def test_caw_read_code_components_screens_content(stub, caw_toolkit):
    tk = _toolkit(caw_toolkit, ok="plain = 1", pii=f"v = {PII}", blk=f"k = {BLOCK}")
    out = asyncio.run(tk.read_code_components(["ok", "pii", "blk", "missing"]))
    assert "plain = 1" in out and "[REDACTED]" in out
    assert PII not in out and BLOCK not in out and "withheld" in out
    assert "Component missing not found" in out


def test_caw_read_code_components_fails_closed(monkeypatch, caw_toolkit):
    ig.reset_gate_cache()

    def down(config=None):
        raise RuntimeError("engine down")

    monkeypatch.setattr(ig, "get_default_sensitivity_engine", down)
    tk = _toolkit(caw_toolkit, a="synthetic-secret-content")
    out = asyncio.run(tk.read_code_components(["a"]))
    assert "synthetic-secret-content" not in out and "withheld" in out
