"""Synthetic regression tests for subscription-backend refusal, repo-read screening and
remote Mermaid validation being off by default."""

import asyncio
import importlib
import subprocess
from types import SimpleNamespace

import pytest

from codewiki.src.be import backend as backend_mod
from codewiki.src.be import utils
from codewiki.src.be.agent_tools.str_replace_editor import str_replace_editor
from codewiki.src.be.dependency_analyzer.utils import ingestion_gate as ig
from codewiki.src.be.dependency_analyzer.utils.sensitivity_engine import (
    SensitivityDecision,
    SensitivityResult,
)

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


# ---- 1. subscription backends ----


@pytest.mark.parametrize("provider", ["claude-code", "codex"])
def test_subscription_backends_refused_before_any_cli_launch(monkeypatch, provider):
    import shutil

    launched = []
    monkeypatch.setattr(shutil, "which", lambda name: launched.append(name) or "x")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: launched.append("popen"))
    cfg = SimpleNamespace(provider=provider, main_model="m", repo_path=".")
    with pytest.raises(backend_mod.SubscriptionBackendDisabledError) as exc:
        backend_mod.get_backend(cfg)
    assert "disabled for security enforcement" in str(exc.value)
    assert launched == []


@pytest.mark.parametrize("provider", ["claude-code", "codex"])
def test_caw_backend_constructor_refuses(provider):
    pytest.importorskip("caw")
    from codewiki.src.be import caw_backend

    cfg = SimpleNamespace(provider=provider, main_model="m", repo_path=".")
    with pytest.raises(backend_mod.SubscriptionBackendDisabledError):
        caw_backend.CawBackend(cfg)


@pytest.mark.parametrize("provider", ["claude-code", "codex"])
def test_already_built_caw_backend_cannot_run(provider):
    pytest.importorskip("caw")
    from codewiki.src.be import caw_backend

    b = object.__new__(caw_backend.CawBackend)
    b._config = SimpleNamespace(provider=provider)
    with pytest.raises(backend_mod.SubscriptionBackendDisabledError):
        b.complete("synthetic prompt")
    with pytest.raises(backend_mod.SubscriptionBackendDisabledError):
        b._run_update_agent_sync("s", "u", None)
    with pytest.raises(backend_mod.SubscriptionBackendDisabledError):
        b._run_module_agent_sync("m", {}, [], [], ".")


def test_api_providers_not_refused():
    backend_mod.ensure_subscription_backend_allowed("openai-compatible")
    backend_mod.ensure_subscription_backend_allowed("google")


# ---- 2. str_replace_editor repo reads ----


def _ctx(tmp_path):
    repo, docs = tmp_path / "repo", tmp_path / "docs"
    repo.mkdir()
    docs.mkdir()
    deps = SimpleNamespace(
        registry={}, absolute_repo_path=str(repo), absolute_docs_path=str(docs), allowed_write_paths=None
    )
    return SimpleNamespace(deps=deps), repo, docs


def _view(ctx, wd, path, **kw):
    return asyncio.run(str_replace_editor(ctx, wd, "view", path=path, **kw))


def test_repo_read_allow_redact_block(stub, tmp_path):
    ctx, repo, _ = _ctx(tmp_path)
    (repo / "ok.txt").write_text("plain line\n")
    (repo / "pii.txt").write_text(f"value = {PII}\n")
    (repo / "blocked.txt").write_text(f"value = {BLOCK}\n")
    assert "plain line" in _view(ctx, "repo", "ok.txt")
    out = _view(ctx, "repo", "pii.txt")
    assert PII not in out and "[REDACTED]" in out
    out = _view(ctx, "repo", "blocked.txt")
    assert BLOCK not in out and "withheld" in out


def test_repo_read_view_range_cannot_leak(stub, tmp_path):
    ctx, repo, _ = _ctx(tmp_path)
    (repo / "pii.txt").write_text(f"a\n{PII}\nc\n")
    out = _view(ctx, "repo", "pii.txt", view_range=[1, 3])
    assert PII not in out


def test_repo_read_fails_closed_when_engine_unavailable(monkeypatch, tmp_path):
    ig.reset_gate_cache()

    def boom(config=None):
        raise RuntimeError("engine down")

    monkeypatch.setattr(ig, "get_default_sensitivity_engine", boom)
    ctx, repo, _ = _ctx(tmp_path)
    (repo / "f.txt").write_text("synthetic-secret-content\n")
    out = _view(ctx, "repo", "f.txt")
    assert "synthetic-secret-content" not in out and "withheld" in out


def test_docs_reads_are_not_screened(monkeypatch, tmp_path):
    def boom(config=None):
        raise AssertionError("engine must not be used for docs reads")

    monkeypatch.setattr(ig, "get_default_sensitivity_engine", boom)
    ctx, _, docs = _ctx(tmp_path)
    (docs / "page.md").write_text(f"# page\n{PII}\n")
    assert PII in _view(ctx, "docs", "page.md")


def test_path_safety_checks_preserved(stub, tmp_path):
    ctx, repo, _ = _ctx(tmp_path)
    (tmp_path / "outside.txt").write_text("x")
    assert "escapes" in _view(ctx, "repo", "../outside.txt")
    assert "must be relative" in _view(ctx, "repo", str(tmp_path / "outside.txt"))
    out = asyncio.run(str_replace_editor(ctx, "repo", "create", path="n.txt", file_text="x"))
    assert "only allowed command" in out


# ---- 3. Mermaid remote validation ----


def test_remote_mermaid_disabled_by_default(monkeypatch):
    monkeypatch.delenv("CODEWIKI_ALLOW_REMOTE_MERMAID_VALIDATION", raising=False)
    mod = importlib.reload(utils)
    try:
        assert mod._REMOTE_MERMAID_ENABLED is False
    finally:
        importlib.reload(utils)


def test_remote_mermaid_not_called_when_disabled(monkeypatch):
    async def no_local(_):
        return None

    calls = []
    monkeypatch.setattr(utils, "_try_pythonmonkey_parse", no_local)
    monkeypatch.setattr(utils, "_REMOTE_MERMAID_ENABLED", False)
    monkeypatch.setattr(utils, "_MERMAID_PY_BROKEN", False)
    monkeypatch.setattr(utils, "_parse_via_mermaid_py", lambda s: calls.append(s))
    result = asyncio.run(utils._validate_diagram("graph TD\n A-->B"))
    assert result.status == "unavailable" and "disabled by policy" in result.message
    assert calls == []


def test_legacy_mermaid_validate_env_cannot_enable_remote(monkeypatch):
    monkeypatch.delenv("CODEWIKI_ALLOW_REMOTE_MERMAID_VALIDATION", raising=False)
    monkeypatch.setenv("MERMAID_VALIDATE", "1")
    mod = importlib.reload(utils)
    try:
        assert mod._REMOTE_MERMAID_ENABLED is False
    finally:
        importlib.reload(utils)
