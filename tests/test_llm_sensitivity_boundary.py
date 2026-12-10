"""Synthetic tests for mandatory sensitivity enforcement at the LLM boundary.

No network is used: every provider route is replaced by a recorder.
"""

import asyncio
import sys
import types

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.exceptions import ModelHTTPError

from codewiki.src.be import llm_guard, llm_services
from codewiki.src.be.dependency_analyzer.utils.sensitivity_engine import (
    SensitivityDecision,
    SensitivityResult,
)
from codewiki.src.be.llm_guard import LLMRequestBlocked
from codewiki.src.config import Config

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
            return SensitivityResult(SensitivityDecision.BLOCK, "secret", 1, None, "")
        if PII in content:
            return SensitivityResult(
                SensitivityDecision.REDACT, "pii", 1, content.replace(PII, "[REDACTED]"), ""
            )
        return SensitivityResult(SensitivityDecision.ALLOW, None, 0, content, "")


@pytest.fixture
def engine(monkeypatch):
    llm_guard._verdicts.clear()
    stub = StubEngine()
    monkeypatch.setattr(llm_guard, "get_default_sensitivity_engine", lambda config=None: stub)
    yield stub
    llm_guard._verdicts.clear()


def make_config(provider="openai-compatible", **kw):
    return Config.from_cli(
        repo_path="r", output_dir="o", llm_base_url="http://localhost:1/v1",
        llm_api_key="k", main_model="main-m", cluster_model="c-m",
        fallback_model="fb-m", provider=provider, **kw,
    )


class Recorder:
    """Stands in for the network layer of each provider route."""

    def __init__(self):
        self.sent = []

    def text(self):
        return " ".join(map(str, self.sent))


def _fake_response(text="ok"):
    msg = types.SimpleNamespace(content=text)
    choice = types.SimpleNamespace(message=msg, finish_reason="stop")
    return types.SimpleNamespace(choices=[choice], usage=None, model="m")


@pytest.fixture
def routes(monkeypatch):
    rec = Recorder()

    class _Completions:
        def create(self, **kwargs):
            rec.sent.append(kwargs["messages"])
            return _fake_response()

    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=_Completions()))
    monkeypatch.setattr(llm_services, "create_openai_client", lambda config: client)
    monkeypatch.setattr("openai.AzureOpenAI", lambda **kw: client)

    def fake_litellm(**kwargs):
        rec.sent.append(kwargs["messages"])
        return _fake_response()

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=fake_litellm))

    def fake_google(prompt, config, model, system_prompt):
        rec.sent.append([system_prompt, prompt])
        return "ok", None

    monkeypatch.setattr("codewiki.src.be.google_provider.call_google", fake_google)
    monkeypatch.setattr(llm_services, "_extract_content", lambda response, model: "ok")
    return rec


PROVIDERS = ["openai-compatible", "bedrock", "anthropic", "azure-openai", "google", "google-vertex"]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_call_llm_allow_sends_original(engine, routes, provider):
    assert llm_services.call_llm("hello world", make_config(provider), system_prompt="be nice") == "ok"
    assert "hello world" in routes.text() and "be nice" in routes.text()


@pytest.mark.parametrize("provider", PROVIDERS)
def test_call_llm_redact_sends_only_sanitized(engine, routes, provider):
    llm_services.call_llm(f"a {PII} b", make_config(provider), system_prompt=f"s {PII}")
    assert PII not in routes.text()
    assert "[REDACTED]" in routes.text()


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("where", ["prompt", "system"])
def test_call_llm_block_stops_before_network(engine, routes, provider, where):
    kwargs = {"system_prompt": BLOCK} if where == "system" else {}
    prompt = "fine" if where == "system" else BLOCK
    with pytest.raises(LLMRequestBlocked):
        llm_services.call_llm(prompt, make_config(provider), **kwargs)
    assert routes.sent == []


@pytest.mark.parametrize("provider", PROVIDERS)
def test_call_llm_scan_failure_blocks(engine, routes, provider):
    with pytest.raises(LLMRequestBlocked):
        llm_services.call_llm(BOOM, make_config(provider))
    assert routes.sent == []


def test_call_llm_non_text_blocks(engine, routes):
    with pytest.raises(LLMRequestBlocked):
        llm_services.call_llm(b"bytes", make_config())
    assert routes.sent == []


def test_initialization_failure_blocks(monkeypatch, routes):
    def fail(config=None):
        raise RuntimeError("detector init failed")

    monkeypatch.setattr(llm_guard, "get_default_sensitivity_engine", fail)
    with pytest.raises(LLMRequestBlocked):
        llm_services.call_llm("hello", make_config())
    assert routes.sent == []


def test_private_routes_are_guarded_directly(engine, routes):
    cfg = make_config("azure-openai")
    with pytest.raises(LLMRequestBlocked):
        llm_services._call_llm_via_azure(BLOCK, cfg, "m")
    cfg = make_config("bedrock")
    with pytest.raises(LLMRequestBlocked):
        llm_services._call_llm_via_litellm(BLOCK, cfg, "m")
    assert routes.sent == []


def test_modified_content_is_rescanned(engine):
    cfg = make_config()
    pair, digest = llm_guard.approve(cfg, ["clean", None])
    scanned_before = len(engine.scanned)
    tampered = [f"changed {BLOCK}", None]
    with pytest.raises(LLMRequestBlocked):
        llm_guard.finalize(cfg, tampered, digest)
    assert len(engine.scanned) > scanned_before


def test_unchanged_content_is_not_rescanned(engine):
    cfg = make_config()
    pair, digest = llm_guard.approve(cfg, ["clean", None])
    count = len(engine.scanned)
    llm_guard.finalize(cfg, pair, digest)
    assert len(engine.scanned) == count


def test_verdicts_are_bound_to_exact_content(engine):
    cfg = make_config()
    assert llm_guard.sanitize_text(cfg, "same") == "same"
    with pytest.raises(LLMRequestBlocked):
        llm_guard.sanitize_text(cfg, f"same {BLOCK}")


def test_logs_never_contain_content(engine, caplog):
    with caplog.at_level("DEBUG"), pytest.raises(LLMRequestBlocked):
        llm_guard.sanitize_text(make_config(), f"prefix {BLOCK} suffix")
    assert BLOCK not in caplog.text


# ---- pydantic-ai model route (agents, sub-agents, fallback chain) ----


class Seen:
    def __init__(self):
        self.calls = []


def _inner_model(seen, fail_with=None):
    async def fn(messages, info):
        seen.calls.append(repr(messages) + repr(info.instructions if hasattr(info, "instructions") else ""))
        if fail_with is not None:
            raise fail_with
        return ModelResponse(parts=[TextPart("fine")])

    return FunctionModel(fn)


def _run(coro):
    return asyncio.run(coro)


def test_agent_through_guard_allow_and_redact(engine):
    seen = Seen()
    model = llm_guard.guard_model(_inner_model(seen), make_config())
    agent = Agent(model, system_prompt=f"sys {PII}")
    result = _run(agent.run(f"user {PII}"))
    assert result.output == "fine"
    assert PII not in seen.calls[0]
    assert "[REDACTED]" in seen.calls[0]


@pytest.mark.parametrize("place", ["user", "system", "history"])
def test_agent_block_never_reaches_model(engine, place):
    seen = Seen()
    model = llm_guard.guard_model(_inner_model(seen), make_config())
    kwargs = {"system_prompt": BLOCK} if place == "system" else {}
    agent = Agent(model, **kwargs)
    history = None
    if place == "history":
        history = [
            ModelRequest(parts=[UserPromptPart(f"earlier {BLOCK}")]),
            ModelResponse(parts=[TextPart("reply")]),
        ]
    with pytest.raises(LLMRequestBlocked):
        _run(agent.run("hello" if place != "user" else BLOCK, message_history=history))
    assert seen.calls == []


def test_agent_response_text_in_history_is_scanned(engine):
    seen = Seen()
    model = llm_guard.guard_model(_inner_model(seen), make_config())
    history = [ModelResponse(parts=[TextPart(f"model said {BLOCK}")])]
    with pytest.raises(LLMRequestBlocked):
        _run(Agent(model).run("hi", message_history=history))
    assert seen.calls == []


def test_agent_tool_definitions_are_scanned(engine):
    seen = Seen()
    model = llm_guard.guard_model(_inner_model(seen), make_config())
    agent = Agent(model)

    @agent.tool_plain
    def helper(x: int) -> int:
        """Harmless description."""
        return x

    for tool in agent._function_toolset.tools.values():
        tool.description = BLOCK
    with pytest.raises(LLMRequestBlocked):
        _run(agent.run("hi"))
    assert seen.calls == []


def test_agent_with_tools_and_normal_content_works(engine):
    seen = Seen()
    model = llm_guard.guard_model(_inner_model(seen), make_config())
    agent = Agent(model)

    @agent.tool_plain
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    assert _run(agent.run("hi")).output == "fine"
    assert len(seen.calls) == 1


def test_agent_scan_failure_blocks(engine):
    seen = Seen()
    model = llm_guard.guard_model(_inner_model(seen), make_config())
    with pytest.raises(LLMRequestBlocked):
        _run(Agent(model).run(BOOM))
    assert seen.calls == []


def test_streaming_route_is_guarded(engine):
    from pydantic_ai.models import ModelRequestParameters

    seen = Seen()
    model = llm_guard.guard_model(_inner_model(seen), make_config())
    messages = [ModelRequest(parts=[UserPromptPart(BLOCK)])]

    async def go():
        async with model.request_stream(messages, None, ModelRequestParameters()):
            pass

    with pytest.raises(LLMRequestBlocked):
        _run(go())
    assert seen.calls == []


def test_unscanned_provider_paths_are_refused(engine):
    model = llm_guard.guard_model(_inner_model(Seen()), make_config())
    for name in ("compact_messages", "batch_encode", "batch_create"):
        with pytest.raises(LLMRequestBlocked):
            _run(getattr(model, name)())


# ---- factories and fallback chain ----


def test_factories_return_guarded_models():
    cfg = make_config()
    for factory in (llm_services.create_main_model, llm_services.create_fallback_model):
        assert isinstance(factory(cfg), llm_guard.SensitivityGuardModel)
    for provider in ("google", "google-vertex"):
        cfg = make_config(provider, google_project="p")
        for factory in (llm_services.create_main_model, llm_services.create_fallback_model):
            assert isinstance(factory(cfg), llm_guard.SensitivityGuardModel)


def test_fallback_chain_wraps_every_leg_in_guard():
    chain = llm_services.create_fallback_models(make_config())
    for leg in chain.models:
        assert isinstance(leg.wrapped, llm_guard.SensitivityGuardModel)


def _patch_legs(monkeypatch, main_seen, fb_seen, main_error=None):
    cfg = make_config()
    monkeypatch.setattr(
        llm_services, "create_main_model",
        lambda c: llm_guard.guard_model(_inner_model(main_seen, main_error), c),
    )
    monkeypatch.setattr(
        llm_services, "create_fallback_model",
        lambda c: llm_guard.guard_model(_inner_model(fb_seen), c),
    )
    return cfg


def test_fallback_receives_only_sanitized_content(engine, monkeypatch):
    main_seen, fb_seen = Seen(), Seen()
    cfg = _patch_legs(monkeypatch, main_seen, fb_seen,
                      ModelHTTPError(status_code=500, model_name="m", body=None))
    chain = llm_services.create_fallback_models(cfg)
    assert _run(Agent(chain).run(f"u {PII}")).output == "fine"
    assert main_seen.calls and fb_seen.calls
    assert PII not in main_seen.calls[0] + fb_seen.calls[0]


def test_blocked_request_does_not_fall_back(engine, monkeypatch):
    main_seen, fb_seen = Seen(), Seen()
    cfg = _patch_legs(monkeypatch, main_seen, fb_seen)
    chain = llm_services.create_fallback_models(cfg)
    with pytest.raises(LLMRequestBlocked):
        _run(Agent(chain).run(BLOCK))
    assert main_seen.calls == [] and fb_seen.calls == []


# ---- real engine end to end (synthetic data, local tools only) ----


def test_real_default_engine_blocks_synthetic_secret(routes):
    from codewiki.src.be.dependency_analyzer.utils import sensitivity_engine as se

    se.reset_default_sensitivity_engine()
    llm_guard._verdicts.clear()
    token = "ghp_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3zA5"
    with pytest.raises(LLMRequestBlocked):
        llm_services.call_llm(f'token = "{token}"', make_config())
    assert routes.sent == []
    assert llm_services.call_llm("def add(a, b): return a + b", make_config()) == "ok"
    se.reset_default_sensitivity_engine()


def test_real_engine_allows_normal_agent_with_tools(monkeypatch):
    from codewiki.src.be.dependency_analyzer.utils import sensitivity_engine as se

    se.reset_default_sensitivity_engine()
    llm_guard._verdicts.clear()
    monkeypatch.undo()
    seen = Seen()
    model = llm_guard.guard_model(_inner_model(seen), make_config())
    agent = Agent(model, system_prompt="You write documentation.")

    @agent.tool_plain
    def read_code_components(component_ids: list[str]) -> str:
        """Read the source of the given components."""
        return "x"

    assert _run(agent.run("Document the module.")).output == "fine"
    assert len(seen.calls) == 1
    se.reset_default_sensitivity_engine()
