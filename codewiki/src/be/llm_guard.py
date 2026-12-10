"""Mandatory sensitivity enforcement for every outbound LLM request.

All text is scanned by the default Sensitivity Engine (Gitleaks + Presidio + the
administrator policy) before any provider call. ALLOW sends the text, REDACT sends
only the sanitized text, BLOCK and every failure raise LLMRequestBlocked. There is
deliberately no switch to disable this module.

Verdicts are cached by the SHA-256 of the exact text, so any content that changes
after scanning has a new hash and is scanned again. Content is never logged.
"""

from __future__ import annotations

import copy
import dataclasses
import enum
import functools
import hashlib
import inspect
import logging
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import date, datetime, time, timedelta
from typing import Any

from pydantic import BaseModel
from pydantic_ai.models.wrapper import WrapperModel

from codewiki.src.be.dependency_analyzer.utils.sensitivity_engine import (
    SensitivityDecision,
    get_default_sensitivity_engine,
)

logger = logging.getLogger(__name__)

_CHUNK_CHARS = 200_000
_CACHE_LIMIT = 2048
# Metadata that is not prompt content (dataclass field names only).
_METADATA_FIELDS = frozenset({
    "part_kind", "kind", "tool_name", "tool_call_id", "model_name", "provider_name",
    "provider_response_id", "finish_reason", "media_type", "identifier", "id",
    "signature", "strict", "outer_typed_dict_key", "name",
})
# JSON-schema keywords whose values are structural, not text.
_SCHEMA_STRUCTURAL_KEYS = frozenset({"type", "$ref", "format", "$schema", "title", "required"})
_PASSTHROUGH = (type(None), bool, int, float, datetime, date, time, timedelta, enum.Enum)

_ALLOW, _REDACT, _BLOCK = "A", "R", "B"
_verdicts: "OrderedDict[tuple[int, str], tuple[str, str | None]]" = OrderedDict()
_verdict_lock = threading.Lock()


class LLMRequestBlocked(RuntimeError):
    """The outbound request was stopped by the Sensitivity Engine (fail closed)."""


def _digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _remember(key: tuple[int, str], verdict: tuple[str, str | None]) -> None:
    with _verdict_lock:
        _verdicts[key] = verdict
        _verdicts.move_to_end(key)
        while len(_verdicts) > _CACHE_LIMIT:
            _verdicts.popitem(last=False)


def _recall(key: tuple[int, str]) -> tuple[str, str | None] | None:
    with _verdict_lock:
        verdict = _verdicts.get(key)
        if verdict is not None:
            _verdicts.move_to_end(key)
        return verdict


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


def _scan(engine: Any, text: str) -> tuple[str, str | None]:
    parts: list[str] = []
    changed = False
    for chunk in _chunks(text):
        result = engine.detect(chunk)
        if result.decision == SensitivityDecision.BLOCK:
            return _BLOCK, result.detected_category
        if result.decision == SensitivityDecision.REDACT:
            if result.sanitized_content is None:
                return _BLOCK, result.detected_category
            changed = True
            parts.append(result.sanitized_content)
        elif result.decision == SensitivityDecision.ALLOW:
            parts.append(chunk)
        else:
            return _BLOCK, None
    return (_REDACT, "".join(parts)) if changed else (_ALLOW, None)


def sanitize_text(config: Any, text: str) -> str:
    """Return approved text or raise LLMRequestBlocked."""
    if not isinstance(text, str):
        raise LLMRequestBlocked("LLM request blocked: content is not scannable text")
    if not text:
        return text
    try:
        engine = get_default_sensitivity_engine(config)
        key = (id(engine), _digest_text(text))
        verdict = _recall(key)
        if verdict is None:
            verdict = _scan(engine, text)
            if verdict[0] == _ALLOW:
                _remember(key, verdict)
            elif verdict[0] == _REDACT:
                _remember(key, verdict)
                _remember((id(engine), _digest_text(verdict[1])), (_ALLOW, None))
            else:
                _remember(key, verdict)
    except LLMRequestBlocked:
        raise
    except Exception as exc:
        logger.error("Sensitivity scan failed (%s); LLM request blocked", type(exc).__name__)
        raise LLMRequestBlocked("LLM request blocked: sensitivity scan failed") from None

    kind, payload = verdict
    if kind == _ALLOW:
        return text
    if kind == _REDACT:
        return payload  # type: ignore[return-value]
    logger.warning("LLM request blocked by sensitivity policy (%s)", payload or "unspecified")
    raise LLMRequestBlocked(
        f"LLM request blocked by sensitivity policy ({payload or 'unspecified'})"
    )


def _sanitize(config: Any, obj: Any, field: str | None = None, schema: bool = False) -> Any:
    """Return obj with every string approved; unchanged subtrees keep identity."""
    if isinstance(obj, _PASSTHROUGH):
        return obj
    if isinstance(obj, str):
        if field in _METADATA_FIELDS:
            return obj
        return sanitize_text(config, obj)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        if field in _METADATA_FIELDS:
            return obj
        raise LLMRequestBlocked("LLM request blocked: binary content cannot be scanned")
    if isinstance(obj, dict):
        out = {}
        changed = False
        for key, value in obj.items():
            if schema and key in _SCHEMA_STRUCTURAL_KEYS:
                new = value
            else:
                new = _sanitize(config, value, None, schema)
            changed |= new is not value
            out[key] = new
        return out if changed else obj
    if isinstance(obj, (list, tuple, set, frozenset)):
        items = [_sanitize(config, item, None, schema) for item in obj]
        if all(new is old for new, old in zip(items, obj)):
            return obj
        return type(obj)(items) if not hasattr(obj, "_fields") else type(obj)(*items)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        updates = {}
        for f in dataclasses.fields(obj):
            value = getattr(obj, f.name, None)
            new = _sanitize(config, value, f.name, schema)
            if new is not value:
                updates[f.name] = new
        if not updates:
            return obj
        clone = copy.copy(obj)
        for name, value in updates.items():
            object.__setattr__(clone, name, value)
        return clone
    if isinstance(obj, BaseModel):
        updates = {}
        for name in type(obj).model_fields:
            value = getattr(obj, name, None)
            new = _sanitize(config, value, name, schema)
            if new is not value:
                updates[name] = new
        return obj.model_copy(update=updates) if updates else obj
    raise LLMRequestBlocked("LLM request blocked: content type cannot be scanned")


def _fingerprint(obj: Any) -> str:
    """Hash of all string/bytes leaves, used to detect post-scan modification."""
    h = hashlib.sha256()

    def walk(node: Any) -> None:
        if isinstance(node, str):
            h.update(b"s")
            h.update(node.encode("utf-8", "surrogatepass"))
        elif isinstance(node, (bytes, bytearray)):
            h.update(b"b")
            h.update(bytes(node))
        elif isinstance(node, dict):
            for key, value in node.items():
                walk(str(key))
                walk(value)
        elif isinstance(node, (list, tuple, set, frozenset)):
            for item in node:
                walk(item)
        elif dataclasses.is_dataclass(node) and not isinstance(node, type):
            for f in dataclasses.fields(node):
                walk(getattr(node, f.name, None))
        elif isinstance(node, BaseModel):
            for name in type(node).model_fields:
                walk(getattr(node, name, None))
        h.update(b"|")

    walk(obj)
    return h.hexdigest()


def approve(config: Any, obj: Any, schema: bool = False) -> tuple[Any, str]:
    approved = _sanitize(config, obj, None, schema)
    return approved, _fingerprint(approved)


def finalize(config: Any, approved: Any, digest: str, schema: bool = False) -> Any:
    """Last check before sending; content changed since scanning is scanned again."""
    if _fingerprint(approved) != digest:
        approved = _sanitize(config, approved, None, schema)
    return approved


def guard_prompt(config: Any, prompt: Any, system_prompt: Any) -> tuple[Any, Any]:
    pair, digest = approve(config, [prompt, system_prompt])
    prompt, system_prompt = finalize(config, pair, digest)
    return prompt, system_prompt


def guarded_call(fn):
    """Decorator for call_llm-style functions: (prompt, config, model, system_prompt)."""
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        arguments["prompt"], arguments["system_prompt"] = guard_prompt(
            arguments["config"], arguments["prompt"], arguments.get("system_prompt")
        )
        return fn(*bound.args, **bound.kwargs)

    return wrapper


class SensitivityGuardModel(WrapperModel):
    """Scans the complete outbound request of the wrapped pydantic-ai model."""

    def __init__(self, wrapped, config: Any):
        super().__init__(wrapped)
        self._guard_config = config

    def _approve(self, messages, model_request_parameters):
        cfg = self._guard_config
        msgs, msgs_digest = approve(cfg, messages)
        params, params_digest = (
            approve(cfg, model_request_parameters, schema=True)
            if model_request_parameters is not None
            else (None, "")
        )
        # Re-verify immediately before the provider call.
        msgs = finalize(cfg, msgs, msgs_digest)
        if params is not None:
            params = finalize(cfg, params, params_digest, schema=True)
        return msgs, params

    async def request(self, messages, model_settings, model_request_parameters):
        messages, model_request_parameters = self._approve(messages, model_request_parameters)
        return await self.wrapped.request(messages, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(
        self, messages, model_settings, model_request_parameters, *args, **kwargs
    ):
        messages, model_request_parameters = self._approve(messages, model_request_parameters)
        async with self.wrapped.request_stream(
            messages, model_settings, model_request_parameters, *args, **kwargs
        ) as stream:
            yield stream

    async def count_tokens(self, messages, model_settings, model_request_parameters):
        messages, model_request_parameters = self._approve(messages, model_request_parameters)
        return await self.wrapped.count_tokens(messages, model_settings, model_request_parameters)

    # CodeWiki never uses these provider paths; refuse rather than leave them unscanned.
    async def compact_messages(self, *args, **kwargs):
        raise LLMRequestBlocked("LLM request blocked: unsupported unscanned request path")

    async def batch_encode(self, *args, **kwargs):
        raise LLMRequestBlocked("LLM request blocked: unsupported unscanned request path")

    async def batch_create(self, *args, **kwargs):
        raise LLMRequestBlocked("LLM request blocked: unsupported unscanned request path")


def guard_model(model: Any, config: Any) -> SensitivityGuardModel:
    return SensitivityGuardModel(model, config)
