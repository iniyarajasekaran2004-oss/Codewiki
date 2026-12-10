import json
import os

import pytest

from codewiki.src.be.dependency_analyzer.analysis.analysis_service import AnalysisService
from codewiki.src.be.dependency_analyzer.analyzers.artifact import ArtifactOptions
from codewiki.src.be.dependency_analyzer.ast_parser import DependencyParser
from codewiki.src.be.dependency_analyzer.models.core import Node
from codewiki.src.be.dependency_analyzer.utils import ingestion_gate as ig
from codewiki.src.be.dependency_analyzer.utils import sensitivity_engine as se
from codewiki.src.be.dependency_analyzer.utils.sensitivity_engine import (
    SensitivityDecision,
    SensitivityInitializationError,
    SensitivityResult,
)
from codewiki.src.be.updater import graph_store

BLOCK = "synthetic-block-marker"
PII = "synthetic-pii-marker"
BOOM = "synthetic-scan-failure"


class StubEngine:
    def __init__(self):
        self.scanned = []

    def detect(self, content, source_name=None):
        self.scanned.append(content)
        if BOOM in content:
            raise RuntimeError("scanner exploded")
        if BLOCK in content:
            return SensitivityResult(SensitivityDecision.BLOCK, "secret:synthetic-rule", 1, None, "")
        if PII in content:
            return SensitivityResult(
                SensitivityDecision.REDACT, "pii:SYNTHETIC", 1, content.replace(PII, "[REDACTED]"), ""
            )
        return SensitivityResult(SensitivityDecision.ALLOW, None, 0, content, "")


@pytest.fixture
def engine(monkeypatch):
    ig.reset_gate_cache()
    stub = StubEngine()
    monkeypatch.setattr(ig, "get_default_sensitivity_engine", lambda config=None: stub)
    yield stub
    ig.reset_gate_cache()


def gate():
    return ig.IngestionGate.default()


# ---- gate core ----


def test_allow_keeps_text(engine):
    r = gate().screen_text("def ok(): pass")
    assert (r.decision, r.text, r.category) == ("ALLOW", "def ok(): pass", None)


def test_redact_returns_sanitized(engine):
    r = gate().screen_text(f"x = '{PII}'")
    assert r.decision == "REDACT" and PII not in r.text and "[REDACTED]" in r.text


def test_block_returns_placeholder_without_value(engine):
    r = gate().screen_text(f"token = {BLOCK}")
    assert r.decision == "BLOCK"
    assert BLOCK not in r.text and "withheld" in r.text
    assert r.category == "secret:synthetic-rule"


def test_empty_text_is_allowed_and_not_scanned(engine):
    assert gate().screen_text("").decision == "ALLOW"
    assert engine.scanned == []


@pytest.mark.parametrize("bad", [b"bytes", 123, bytearray(b"x")])
def test_non_text_is_blocked(engine, bad):
    assert gate().screen_text(bad).decision == "BLOCK"


def test_binary_content_is_blocked(engine):
    r = gate().screen_text("abc\x00def")
    assert r.decision == "BLOCK" and engine.scanned == []


def test_undecodable_replacement_text_is_still_scanned(engine):
    r = gate().screen_text(f"caf\ufffd {BLOCK}")
    assert r.decision == "BLOCK"


def test_scan_failure_blocks_content(engine):
    r = gate().screen_text(f"oops {BOOM}")
    assert r.decision == "BLOCK" and BOOM not in r.text


def test_engine_initialization_failure_propagates(monkeypatch):
    def fail(config=None):
        raise SensitivityInitializationError("no detectors")

    monkeypatch.setattr(ig, "get_default_sensitivity_engine", fail)
    with pytest.raises(SensitivityInitializationError):
        ig.IngestionGate.default()


def test_category_is_sanitized(engine, monkeypatch):
    class Odd(StubEngine):
        def detect(self, content, source_name=None):
            return SensitivityResult(SensitivityDecision.BLOCK, "a<b>\n{value}", 1, None, "")

    monkeypatch.setattr(ig, "get_default_sensitivity_engine", lambda config=None: Odd())
    r = ig.IngestionGate.default().screen_text("anything")
    assert "<" not in r.text and "\n" not in r.text and "{" not in r.text


def test_large_text_is_chunked_and_block_in_any_chunk_wins(engine, monkeypatch):
    monkeypatch.setattr(ig, "_CHUNK_CHARS", 50)
    text = ("line of clean text\n" * 20) + BLOCK + "\n" + ("more\n" * 10)
    assert gate().screen_text(text).decision == "BLOCK"
    assert len(engine.scanned) > 1


def test_identical_text_is_scanned_once(engine):
    gate().screen_text("same body")
    count = len(engine.scanned)
    gate().screen_text("same body")
    assert len(engine.scanned) == count


def test_node_screening_covers_source_and_docstring(engine):
    n = Node(id="a", name="a", component_type="function", file_path="f", relative_path="f",
             source_code=f"code {BLOCK}", docstring=f"doc {PII}", has_docstring=True)
    assert gate().screen_node(n) == "BLOCK"
    assert BLOCK not in n.source_code and PII not in n.docstring
    assert n.sensitivity_decision == "BLOCK"
    assert "secret:synthetic-rule" in n.sensitivity_category


def test_node_without_content_is_marked_allow(engine):
    n = Node(id="a", name="a", component_type="function", file_path="f", relative_path="f")
    assert gate().screen_node(n) == "ALLOW" and n.source_code is None


def test_block_record_is_sticky(engine):
    rec = {"source_code": "clean", "sensitivity_decision": "BLOCK", "sensitivity_category": "x"}
    assert gate().screen_record(rec) == "BLOCK"


def test_redact_node_stays_redact_on_repeated_screening(engine):
    n = Node(id="a", name="a", component_type="function", file_path="f", relative_path="f",
             source_code=f"code {PII}", docstring="clean doc", has_docstring=True)
    g = gate()
    assert g.screen_node(n) == "REDACT"
    sanitized = n.source_code
    category = n.sensitivity_category
    for _ in range(3):
        assert g.screen_node(n) == "REDACT"
        assert n.sensitivity_decision == "REDACT"
        assert n.sensitivity_category == category
        assert n.source_code == sanitized and PII not in n.source_code


def test_redact_record_stays_redact_on_repeated_screening(engine):
    rec = {"source_code": f"code {PII}"}
    g = gate()
    assert g.screen_record(rec) == "REDACT"
    sanitized, category = rec["source_code"], rec["sensitivity_category"]
    assert g.screen_record(rec) == "REDACT"
    assert g.screen_record(rec) == "REDACT"
    assert rec["source_code"] == sanitized and PII not in rec["source_code"]
    assert rec["sensitivity_category"] == category


def test_redact_sticky_without_content_and_with_cleared_cache(engine):
    rec = {"source_code": "", "sensitivity_decision": "REDACT", "sensitivity_category": "pii:SYNTHETIC"}
    assert gate().screen_record(rec) == "REDACT"
    assert rec["sensitivity_category"] == "pii:SYNTHETIC"
    ig.reset_gate_cache()
    assert gate().screen_record(rec) == "REDACT"


def test_redact_upgrades_to_block_and_block_still_wins(engine):
    rec = {"source_code": f"x {BLOCK}", "sensitivity_decision": "REDACT", "sensitivity_category": "pii:X"}
    assert gate().screen_record(rec) == "BLOCK"
    rec = {"source_code": "clean", "sensitivity_decision": "BLOCK", "sensitivity_category": "x"}
    assert gate().screen_record(rec) == "BLOCK"


def test_redact_sticky_does_not_weaken_fail_closed(engine):
    rec = {"source_code": f"x {BOOM}", "sensitivity_decision": "REDACT", "sensitivity_category": "pii:X"}
    assert gate().screen_record(rec) == "BLOCK"
    assert BOOM not in rec["source_code"]


# ---- ingestion path: DependencyParser (all analyzers feed this) ----


def _make_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "clean.py").write_text("def clean():\n    return 1\n")
    (repo / "pkg" / "leaky.py").write_text(f'def leaky():\n    return "{BLOCK}"\n')
    (repo / "pkg" / "person.py").write_text(f'def person():\n    return "{PII}"\n')
    (repo / "pkg" / "documented.py").write_text(
        f'def documented():\n    """Docs {PII}."""\n    return 2\n'
    )
    (repo / "pkg" / "consts.py").write_text(f'SECRET_VALUE = "{BLOCK}"\n')
    (repo / "pkg" / "skipped.py").write_text(f'def skipped():\n    return "{BLOCK}"\n')
    (repo / "Dockerfile").write_text(f"FROM python:3\nENV TOKEN={BLOCK}\nRUN echo {PII}\n")
    return repo


def _parse(repo, **kw):
    parser = DependencyParser(
        str(repo), use_gitignore=False,
        artifact_options=ArtifactOptions(enabled=True), **kw,
    )
    parser.parse_repository()
    return parser


def test_parser_screens_symbols_artifacts_and_file_nodes(engine, tmp_path):
    parser = _parse(_make_repo(tmp_path))
    comps = parser.components
    assert comps
    for node in comps.values():
        assert BLOCK not in (node.source_code or "") and PII not in (node.source_code or "")
        assert PII not in node.docstring
        assert node.sensitivity_decision in {"ALLOW", "REDACT", "BLOCK"}
    by_name = {n.name: n for n in comps.values()}
    assert by_name["clean"].sensitivity_decision == "ALLOW"
    assert by_name["leaky"].sensitivity_decision == "BLOCK"
    assert "withheld" in by_name["leaky"].source_code
    assert by_name["person"].sensitivity_decision == "REDACT"
    assert by_name["documented"].sensitivity_decision == "REDACT"
    assert any(n.component_type == "artifact" and n.sensitivity_decision == "BLOCK"
               for n in comps.values())
    assert any(n.component_type == "file" and n.sensitivity_decision == "BLOCK"
               for n in comps.values())


def test_parser_persisted_graph_never_contains_unscreened_content(engine, tmp_path):
    parser = _parse(_make_repo(tmp_path))
    out = tmp_path / "out" / "graph.json"
    parser.save_dependency_graph(str(out))
    text = out.read_text(encoding="utf-8")
    assert BLOCK not in text and PII not in text
    assert "withheld" in text and "sensitivity_decision" in text


def test_save_rescreens_nodes_modified_after_parsing(engine, tmp_path):
    parser = _parse(_make_repo(tmp_path))
    next(iter(parser.components.values())).source_code = f"late {BLOCK}"
    out = tmp_path / "graph.json"
    parser.save_dependency_graph(str(out))
    assert BLOCK not in out.read_text(encoding="utf-8")


def test_include_exclude_behaviour_is_preserved(engine, tmp_path):
    parser = _parse(_make_repo(tmp_path), exclude_patterns=["*skipped*"])
    assert "skipped" not in {n.name for n in parser.components.values()}
    assert "leaky" in {n.name for n in parser.components.values()}


def test_parser_fails_closed_when_engine_cannot_initialize(monkeypatch, tmp_path):
    def fail(config=None):
        raise SensitivityInitializationError("no detectors")

    monkeypatch.setattr(ig, "get_default_sensitivity_engine", fail)
    with pytest.raises(SensitivityInitializationError):
        _parse(_make_repo(tmp_path))


def test_parser_scan_failure_blocks_only_affected_content(engine, tmp_path):
    repo = _make_repo(tmp_path)
    (repo / "pkg" / "boom.py").write_text(f'def boom():\n    return "{BOOM}"\n')
    parser = _parse(repo)
    by_name = {n.name: n for n in parser.components.values()}
    assert by_name["boom"].sensitivity_decision == "BLOCK"
    assert BOOM not in by_name["boom"].source_code
    assert by_name["clean"].sensitivity_decision == "ALLOW"


# ---- other ingestion paths ----


def test_analyze_local_repository_results_are_screened(engine, tmp_path):
    result = AnalysisService().analyze_local_repository(str(_make_repo(tmp_path)), use_gitignore=False)
    dumped = json.dumps(result, default=str)
    assert BLOCK not in dumped and PII not in dumped


def test_readme_content_is_screened(engine):
    assert BLOCK not in gate().screen_text(f"# Title {BLOCK}").text


# ---- graph cache and updater snapshots ----


def _raw_graph(path):
    raw = {
        "a": {"id": "a", "name": "a", "component_type": "function", "file_path": "f",
              "relative_path": "f", "depends_on": [], "source_code": f"x {BLOCK}",
              "docstring": f"d {PII}"},
        "b": {"id": "b", "name": "b", "component_type": "function", "file_path": "g",
              "relative_path": "g", "depends_on": ["a"], "source_code": "clean"},
    }
    path.write_text(json.dumps(raw), encoding="utf-8")


def test_save_graph_screens_before_writing(engine, tmp_path):
    graph = {"a": Node(id="a", name="a", component_type="function", file_path="f",
                       relative_path="f", source_code=f"x {BLOCK}", docstring=f"d {PII}")}
    out = tmp_path / "g.json"
    graph_store.save_graph(graph, str(out))
    text = out.read_text(encoding="utf-8")
    assert BLOCK not in text and PII not in text


def test_load_graph_screens_legacy_raw_graph(engine, tmp_path):
    p = tmp_path / "legacy.json"
    _raw_graph(p)
    graph = graph_store.load_graph(str(p))
    assert BLOCK not in graph["a"].source_code and PII not in graph["a"].docstring
    assert graph["b"].source_code == "clean" and graph["b"].depends_on == {"a"}


def test_snapshot_rewrites_through_gate_instead_of_copying(engine, tmp_path):
    d = tmp_path / "graphs"
    d.mkdir()
    src = graph_store.graph_file_path(str(d), "myrepo")
    _raw_graph(type(tmp_path)(src))
    dst = graph_store.snapshot_old_graph(str(d), "myrepo")
    snap = open(dst, encoding="utf-8").read()
    assert BLOCK not in snap and PII not in snap
    assert BLOCK in open(src, encoding="utf-8").read()  # source file untouched


# ---- LLM gateway keeps its own final screening ----


def test_llm_gateway_still_screens_independently(engine, monkeypatch):
    from codewiki.src.be import llm_guard

    llm_guard._verdicts.clear()
    monkeypatch.setattr(llm_guard, "get_default_sensitivity_engine", lambda config=None: engine)
    with pytest.raises(llm_guard.LLMRequestBlocked):
        llm_guard.sanitize_text(None, f"prompt built elsewhere {BLOCK}")


# ---- real engine, synthetic data only ----


def test_real_engine_end_to_end(tmp_path):
    se.reset_default_sensitivity_engine()
    ig.reset_gate_cache()
    token = "ghp_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3zA5"
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "leaky.py").write_text(f'def leaky():\n    return "{token}"\n')
    (repo / "fine.py").write_text("def fine():\n    return 1\n")
    parser = _parse(repo)
    out = tmp_path / "graph.json"
    parser.save_dependency_graph(str(out))
    assert token not in out.read_text(encoding="utf-8")
    by_name = {n.name: n for n in parser.components.values()}
    assert by_name["leaky"].sensitivity_decision == "BLOCK"
    assert by_name["fine"].sensitivity_decision == "ALLOW"
    se.reset_default_sensitivity_engine()
