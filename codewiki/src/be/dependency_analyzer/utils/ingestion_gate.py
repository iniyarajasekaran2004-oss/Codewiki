"""Central sensitivity gate for repository content entering the CodeWiki pipeline.

Screens component source and docstrings with the default Sensitivity Engine before
they are stored, cached, persisted or forwarded:

* ALLOW  - content is kept.
* REDACT - content is replaced by the engine's sanitized text.
* BLOCK  - the original is dropped and replaced by a fixed placeholder; only the
           decision and a classification are recorded.

Content that cannot be scanned (non-text, binary, scan failure) is blocked, never
passed through. If the engine itself cannot be created, the exception propagates so
that nothing is ingested unscreened. Matched values are never logged or recorded.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterable, MutableMapping

from codewiki.src.be.dependency_analyzer.utils.sensitivity_engine import (
    SensitivityDecision,
    get_default_sensitivity_engine,
)

logger = logging.getLogger(__name__)

ALLOW = SensitivityDecision.ALLOW.value
REDACT = SensitivityDecision.REDACT.value
BLOCK = SensitivityDecision.BLOCK.value
_SEVERITY = {ALLOW: 0, REDACT: 1, BLOCK: 2}

_CHUNK_CHARS = 200_000
_CACHE_LIMIT = 4096
_CATEGORY_SAFE = re.compile(r"[^A-Za-z0-9_:.,\- ]")
_RECORD_TEXT_FIELDS = ("source_code", "code_snippet", "docstring")


@dataclass(frozen=True)
class ScreenedText:
    text: str
    decision: str
    category: str | None = None


@dataclass
class GateSummary:
    screened: int = 0
    redacted: int = 0
    blocked: int = 0


def placeholder(category: str | None) -> str:
    return f"[CODEWIKI: content withheld by sensitivity policy ({category or 'unspecified'})]"


def _clean_category(category: str | None) -> str | None:
    if not category:
        return None
    return _CATEGORY_SAFE.sub("", category)[:200] or None


def _chunks(text: str):
    start = 0
    while start < len(text):
        end = min(start + _CHUNK_CHARS, len(text))
        if end < len(text):
            newline = text.rfind("\n", start, end)
            if newline > start:
                end = newline + 1
        yield text[start:end]
        start = end


_cache: "OrderedDict[tuple[int, str], ScreenedText]" = OrderedDict()
_cache_lock = threading.Lock()


def reset_gate_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _blocked(category: str) -> ScreenedText:
    return ScreenedText(placeholder(category), BLOCK, category)


class IngestionGate:
    def __init__(self, engine: Any) -> None:
        self._engine = engine

    @classmethod
    def default(cls, config: Any = None) -> "IngestionGate":
        """Gate backed by the default engine; raises if the engine cannot be built."""
        return cls(get_default_sensitivity_engine(config))

    def screen_text(self, text: Any) -> ScreenedText:
        if isinstance(text, str) and not text:
            return ScreenedText("", ALLOW)
        if not isinstance(text, str):
            return _blocked("unscannable-content")
        if "\x00" in text:
            return _blocked("binary-content")

        key = (id(self._engine), hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest())
        with _cache_lock:
            hit = _cache.get(key)
            if hit is not None:
                _cache.move_to_end(key)
                return hit

        result = self._scan(text)
        with _cache_lock:
            _cache[key] = result
            while len(_cache) > _CACHE_LIMIT:
                _cache.popitem(last=False)
        return result

    def _scan(self, text: str) -> ScreenedText:
        parts: list[str] = []
        categories: list[str] = []
        decision = ALLOW
        try:
            for chunk in _chunks(text):
                outcome = self._engine.detect(chunk)
                kind = getattr(outcome.decision, "value", outcome.decision)
                if kind == BLOCK:
                    return _blocked(_clean_category(outcome.detected_category) or "sensitive-content")
                if kind == REDACT:
                    if outcome.sanitized_content is None:
                        return _blocked(_clean_category(outcome.detected_category) or "detection")
                    decision = REDACT
                    parts.append(outcome.sanitized_content)
                    if outcome.detected_category:
                        categories.append(outcome.detected_category)
                elif kind == ALLOW:
                    parts.append(chunk)
                else:
                    return _blocked("detection")
        except Exception as exc:
            logger.error("Ingestion scan failed (%s); content withheld", type(exc).__name__)
            return _blocked("detection")
        if decision == REDACT:
            return ScreenedText("".join(parts), REDACT, _clean_category(", ".join(dict.fromkeys(categories))))
        return ScreenedText(text, ALLOW)

    @staticmethod
    def _merge(results: Iterable[ScreenedText]) -> tuple[str, str | None]:
        decision, categories = ALLOW, []
        for r in results:
            if _SEVERITY[r.decision] > _SEVERITY[decision]:
                decision = r.decision
            if r.category:
                categories.append(r.category)
        return decision, (", ".join(dict.fromkeys(categories)) or None)

    @staticmethod
    def _sticky(previous: Any, prev_category: Any, decision: str, category: str | None) -> tuple[str, str | None]:
        """BLOCK and REDACT never downgrade on re-screening (sanitized text rescans as ALLOW)."""
        if previous == BLOCK:
            return BLOCK, prev_category or category
        if previous == REDACT and decision == ALLOW:
            return REDACT, prev_category or category
        return decision, category

    def screen_record(self, record: MutableMapping[str, Any]) -> str:
        """Screen a function/node dict in place; returns the combined decision."""
        results = []
        for name in _RECORD_TEXT_FIELDS:
            value = record.get(name)
            if value is None or value == "":
                continue
            r = self.screen_text(value)
            if r.decision != ALLOW:
                record[name] = r.text
            results.append(r)
        previous = record.get("sensitivity_decision")
        decision, category = self._merge(results)
        decision, category = self._sticky(previous, record.get("sensitivity_category"), decision, category)
        record["sensitivity_decision"] = decision
        record["sensitivity_category"] = category
        return decision

    def screen_records(self, records: Any) -> GateSummary:
        summary = GateSummary()
        items = records.values() if isinstance(records, dict) else records
        for record in items:
            if not isinstance(record, MutableMapping):
                continue
            decision = self.screen_record(record)
            self._log_item(record, decision, record.get("sensitivity_category"))
            self._count(summary, decision)
        self._log(summary)
        return summary

    def screen_node(self, node: Any) -> str:
        results = []
        for name in ("source_code", "docstring"):
            value = getattr(node, name, None)
            if value is None or value == "":
                continue
            r = self.screen_text(value)
            if r.decision != ALLOW:
                setattr(node, name, r.text)
            results.append(r)
        decision, category = self._merge(results)
        decision, category = self._sticky(
            getattr(node, "sensitivity_decision", None),
            getattr(node, "sensitivity_category", None),
            decision,
            category,
        )
        node.sensitivity_decision = decision
        node.sensitivity_category = category
        return decision

    def screen_components(self, components: dict[str, Any]) -> GateSummary:
        summary = GateSummary()
        for node in components.values():
            decision = self.screen_node(node)
            self._log_item(node, decision, getattr(node, "sensitivity_category", None))
            self._count(summary, decision)
        self._log(summary)
        return summary

    @staticmethod
    def _log_item(item: Any, decision: str, category: str | None) -> None:
        identifier = None
        for field in ("relative_path", "file_path", "path", "name", "qualified_name"):
            value = item.get(field) if isinstance(item, MutableMapping) else getattr(item, field, None)
            if isinstance(value, str) and value:
                identifier = re.sub(r"[^\w:./\-]", "_", value)[:200]
                break
        logger.warning(
            "Sensitivity screening: item=%s decision=%s category=%s",
            identifier or "unknown", decision, _clean_category(category) or "none",
        )

    @staticmethod
    def _count(summary: GateSummary, decision: str) -> None:
        summary.screened += 1
        if decision == REDACT:
            summary.redacted += 1
        elif decision == BLOCK:
            summary.blocked += 1

    @staticmethod
    def _log(summary: GateSummary) -> None:
        logger.info(
            "Ingestion screening: %d screened, %d redacted, %d blocked",
            summary.screened, summary.redacted, summary.blocked,
        )
