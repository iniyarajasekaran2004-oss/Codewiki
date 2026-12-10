"""Sensitivity screening for repository-derived text just before it enters an LLM prompt.

* ALLOW  - text is returned unchanged.
* REDACT - the sanitized text is returned.
* BLOCK  - the text is replaced by a fixed placeholder.
* Any screening or initialization error withholds the text (fail closed).

Multi-line values (outlines, path lists) are screened as a whole first; only when that
is not ALLOW is each line screened on its own, so one unsafe entry does not hide the rest.
"""

from __future__ import annotations

import logging
from typing import Any

from codewiki.src.be.dependency_analyzer.utils.ingestion_gate import (
    ALLOW,
    IngestionGate,
    placeholder,
)

logger = logging.getLogger(__name__)


def screen_for_prompt(text: Any) -> str:
    """Screen a label or multi-line block of paths/IDs; entries are screened individually."""
    if isinstance(text, str) and not text:
        return text
    try:
        gate = IngestionGate.default()
        if gate.screen_text(text).decision == ALLOW:
            return text
        return "\n".join(gate.screen_text(line).text for line in text.split("\n"))
    except Exception as exc:  # noqa: BLE001 — withhold rather than pass unscreened text
        logger.error("Prompt screening failed (%s); text withheld", type(exc).__name__)
        return placeholder("detection")


def _collect_strings(value: Any, out: set[str]) -> None:
    if isinstance(value, str):
        out.add(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            _collect_strings(key, out)
            _collect_strings(item, out)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            _collect_strings(item, out)


def _screened_map(strings: set[str]) -> dict[str, str]:
    ordered = sorted(strings)
    if ordered and not any("\n" in s for s in ordered):
        lines = screen_for_prompt("\n".join(ordered)).split("\n")
        if len(lines) == len(ordered):
            return dict(zip(ordered, lines))
    return {s: screen_for_prompt(s) for s in ordered}


def _apply(value: Any, mapping: dict[str, str]) -> Any:
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, dict):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            new_key = mapping.get(key, key) if isinstance(key, str) else key
            while new_key in result:
                new_key = f"{new_key}#"
            result[new_key] = _apply(item, mapping)
        return result
    if isinstance(value, (list, tuple, set)):
        return [_apply(item, mapping) for item in value]
    return value


def screen_json_strings(value: Any) -> Any:
    """Screen every string (and dict key) in a JSON-like structure; unsafe ones are
    redacted or replaced by a placeholder, and any screening error withholds them all."""
    strings: set[str] = set()
    _collect_strings(value, strings)
    if not strings:
        return value
    return _apply(value, _screened_map(strings))


def screen_source_for_llm(text: Any) -> str:
    """Screen component source code as one unit immediately before returning it to the LLM."""
    try:
        return IngestionGate.default().screen_text(text).text
    except Exception as exc:  # noqa: BLE001 — withhold rather than pass unscreened text
        logger.error("Source screening failed (%s); text withheld", type(exc).__name__)
        return placeholder("detection")
