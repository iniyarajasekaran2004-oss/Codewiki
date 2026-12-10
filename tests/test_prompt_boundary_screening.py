"""Synthetic regression tests: LLM-boundary screening of component source and prompt identifiers."""

import asyncio
from types import SimpleNamespace

import pytest

from codewiki.src.be import prompt_template as pt
from codewiki.src.be.agent_tools.read_code_components import read_code_components
from codewiki.src.be.dependency_analyzer.utils import ingestion_gate as ig
from codewiki.src.be.dependency_analyzer.utils.sensitivity_engine import (
    SensitivityDecision,
    SensitivityResult,
)
from codewiki.src.be.overview_support import bounded_overview_prompt
from codewiki.src.be.prompt_screening import screen_for_prompt, screen_source_for_llm
from codewiki.src.be.updater import prompts as up

PII = "synthetic-pii-marker"
BLOCK = "synthetic-block-marker"
BOOM = "synthetic-scan-failure"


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


@pytest.fixture
def engine_down(monkeypatch):
    ig.reset_gate_cache()

    def down(config=None):
        raise RuntimeError("engine down")

    monkeypatch.setattr(ig, "get_default_sensitivity_engine", down)
    yield
    ig.reset_gate_cache()


def _ctx(**sources):
    comps = {k: SimpleNamespace(source_code=v) for k, v in sources.items()}
    return SimpleNamespace(deps=SimpleNamespace(components=comps))


def _read(ctx, ids):
    return asyncio.run(read_code_components(ctx, ids))


# ---- 1. read_code_components ----


def test_read_allow_returns_original(stub):
    assert "plain = 1" in _read(_ctx(a="plain = 1"), ["a"])


def test_read_redact_returns_sanitized(stub):
    out = _read(_ctx(a=f"v = {PII}"), ["a"])
    assert PII not in out and "[REDACTED]" in out


def test_read_block_returns_withheld(stub):
    out = _read(_ctx(a=f"k = {BLOCK}"), ["a"])
    assert BLOCK not in out and "withheld" in out


def test_read_scan_failure_withholds(stub):
    out = _read(_ctx(a=f"x = {BOOM}"), ["a"])
    assert BOOM not in out and "withheld" in out


def test_read_engine_unavailable_withholds(engine_down):
    out = _read(_ctx(a="synthetic-secret-content"), ["a"])
    assert "synthetic-secret-content" not in out and "withheld" in out


def test_read_lookup_preserved(stub):
    out = _read(_ctx(a="x = 1"), ["a", "missing"])
    assert "Component missing not found" in out and "x = 1" in out


def test_read_non_text_source_withheld(stub):
    assert "withheld" in _read(_ctx(a=None), ["a"])


def test_read_component_id_is_screened(stub):
    out = _read(_ctx(**{f"f_{BLOCK}.py::C": "x = 1"}), [f"f_{BLOCK}.py::C"])
    assert BLOCK not in out and "x = 1" in out


# ---- 2. prompt identifier screening: helper ----


def test_helper_allow_redact_block(stub):
    assert screen_for_prompt("a/b.py::C") == "a/b.py::C"
    assert screen_for_prompt(f"a/{PII}.py") == "a/[REDACTED].py"
    out = screen_for_prompt(f"ok.py\nf_{BLOCK}.py\nfine.py")
    assert BLOCK not in out and "withheld" in out and "ok.py" in out and "fine.py" in out


def test_helper_scan_failure_blocks_entry_only(stub):
    out = screen_for_prompt(f"ok.py\n{BOOM}.py")
    assert BOOM not in out and "ok.py" in out and "withheld" in out


def test_helper_engine_unavailable_withholds_all(engine_down):
    out = screen_for_prompt("a.py\nb.py")
    assert "a.py" not in out and "withheld" in out


def test_helper_source_unit_screening(stub, engine_down):
    assert "withheld" in screen_source_for_llm("anything")


# ---- 2. prompt identifier screening: assembly points ----


def _tree(*names):
    return {n: {"components": [f"{n}.py::Thing"], "children": {}} for n in names}


def test_module_tree_outline_screened(stub):
    out = pt._format_module_tree_str(_tree("clean", f"mod_{PII}", f"bad_{BLOCK}"), None)
    assert "clean" in out and PII not in out and BLOCK not in out
    assert "[REDACTED]" in out and "withheld" in out


def test_module_tree_outline_fails_closed(engine_down):
    out = pt._format_module_tree_str(_tree("clean"), None)
    assert "clean" not in out and "withheld" in out


def test_cluster_prompt_screens_paths_and_ids(stub):
    comps = f"# src/{PII}.py\n\tsrc/{PII}.py::A\n# src/{BLOCK}.py\n\tsrc/{BLOCK}.py::B\n# ok.py\n\tok.py::C\n"
    out = pt.format_cluster_prompt(comps)
    assert PII not in out and BLOCK not in out and "ok.py::C" in out and "[REDACTED]" in out


def test_cluster_prompt_with_module_tree_screened(stub):
    out = pt.format_cluster_prompt("# ok.py\n\tok.py::C\n", _tree(f"m_{BLOCK}"), f"name_{PII}")
    assert PII not in out and BLOCK not in out


def test_cluster_prompt_fails_closed(engine_down):
    assert "ok.py::C" not in pt.format_cluster_prompt("# ok.py\n\tok.py::C\n")


def test_super_group_prompt_screened(stub):
    tree = {
        "ok": {"path": "a", "components": ["a.py::X"]},
        f"m_{BLOCK}": {"path": f"p_{PII}", "components": [f"{BLOCK}.py::Y"]},
    }
    out = pt.format_super_group_prompt(tree)
    assert "a.py::X" in out and BLOCK not in out and PII not in out


def test_super_group_prompt_fails_closed(engine_down):
    out = pt.format_super_group_prompt({"ok": {"path": "a", "components": ["a.py::X"]}})
    assert "a.py::X" not in out


def _node(rel, src="code"):
    return SimpleNamespace(
        relative_path=rel,
        file_path=rel,
        source_code=src,
        component_type="function",
        node_type="function",
        parameters=[],
        start_line=1,
        end_line=2,
    )


def test_user_prompt_screens_headers_and_tree(stub, monkeypatch):
    monkeypatch.setattr(pt.file_manager, "load_text", lambda p: "body")
    comps = {
        "ok.py::A": _node("ok.py"),
        f"{PII}.py::B": _node(f"{PII}.py"),
        f"{BLOCK}.py::C": _node(f"{BLOCK}.py"),
    }
    tree = _tree("clean", f"m_{BLOCK}")
    out = pt.format_user_prompt(f"mod_{PII}", list(comps), comps, tree, [])
    assert "ok.py::A" in out and PII not in out and BLOCK not in out
    assert "[REDACTED]" in out and "withheld" in out


def test_user_prompt_fails_closed(engine_down, monkeypatch):
    monkeypatch.setattr(pt.file_manager, "load_text", lambda p: "body")
    comps = {"ok.py::A": _node("ok.py")}
    out = pt.format_user_prompt("mod", list(comps), comps, _tree("clean"), [])
    assert "ok.py::A" not in out and "withheld" in out


def test_overview_child_labels_screened(stub):
    out = bounded_overview_prompt("base", {f"c_{BLOCK}": "doc", "fine": "doc"}, None)
    assert BLOCK not in out and "fine" in out


def test_update_prompt_helpers_screened(stub):
    out = up.render_write_set({f"s_{BLOCK}": ["leaf"], "ok": ["leaf"]})
    assert BLOCK not in out and "ok.md" in out
    graph = {"ok.py::A": _node("ok.py"), f"{PII}.py::B": _node(f"{PII}.py")}
    out = up.render_leaf_components(list(graph) + ["gone.py::Z"], graph, set())
    assert "ok.py::A" in out and PII not in out and "[REDACTED]" in out
    out = up.format_stale_prompt("page", [{"kind": "deleted", "old": f"x_{BLOCK}"}])
    assert BLOCK not in out


def test_update_prompt_fails_closed(engine_down):
    out = up.render_write_set({"ok": ["leaf"]})
    assert "ok.md" not in out and "withheld" in out
