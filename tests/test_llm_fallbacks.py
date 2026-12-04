"""Failover behaviour of the backup-provider chain built by ``llm_factory``.

In-process fake chat models stand in for the providers (no network): the
primary raises, the backup answers. The chain must hand a call over only on
provider/API errors, work under ``create_react_agent`` with tools bound, and
log which provider failed and which one took over, and skip a failed
provider process-wide while its cooldown runs.
"""

import asyncio
from typing import Any

import httpx
import openai
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

import llm_factory
from agents.sub_agents_nodes import ToolBudgetExceededError
from llm_factory import _ProviderMonitor, _with_fallbacks


class _FakeChat(BaseChatModel):
    """Answers ``reply``, or raises ``error`` when one is set. Counts calls."""

    reply: str = "ok"
    error: Any = None
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-fallback-test"

    # The return annotation matters: RunnableWithFallbacks forwards a method to
    # the backups as well only when it is annotated as returning a Runnable.
    def bind_tools(self, tools, **kwargs) -> Runnable:
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])


def _request() -> httpx.Request:
    return httpx.Request("POST", "http://primary.invalid/v1/chat/completions")


def _status_error(status: int) -> openai.APIStatusError:
    response = httpx.Response(status, request=_request())
    return openai.APIStatusError(f"HTTP {status}", response=response, body=None)


@pytest.mark.parametrize(
    "error",
    [
        openai.APIConnectionError(request=_request()),
        openai.APITimeoutError(request=_request()),
        _status_error(402),  # DeepSeek's "Insufficient Balance"
        _status_error(429),
        _status_error(503),
        httpx.RemoteProtocolError("connection dropped mid-stream"),
    ],
    ids=["connection", "timeout", "402", "429", "503", "mid-stream-drop"],
)
def test_provider_errors_hand_the_call_to_the_backup(error):
    primary = _FakeChat(error=error)
    backup = _FakeChat(reply="from backup")

    result = _with_fallbacks(primary, [backup]).invoke("hi")

    assert result.content == "from backup"
    assert (primary.calls, backup.calls) == (1, 1)


def test_backups_are_tried_in_order_until_one_answers():
    down = openai.APIConnectionError(request=_request())
    primary, first, second = _FakeChat(error=down), _FakeChat(error=down), _FakeChat(reply="third")

    result = _with_fallbacks(primary, [first, second]).invoke("hi")

    assert result.content == "third"
    assert (primary.calls, first.calls, second.calls) == (1, 1, 1)


@pytest.mark.parametrize(
    "error",
    [RuntimeError("a bug, not an outage"), ToolBudgetExceededError("budget spent")],
    ids=["bug", "tool-budget"],
)
def test_non_provider_errors_propagate_without_touching_the_backup(error):
    primary = _FakeChat(error=error)
    backup = _FakeChat(reply="must not be used")

    with pytest.raises(type(error)):
        _with_fallbacks(primary, [backup]).invoke("hi")
    assert backup.calls == 0


def test_async_invoke_fails_over():
    # Workers, the verifier and the writer all call the model through ainvoke.
    primary = _FakeChat(error=openai.APIConnectionError(request=_request()))
    backup = _FakeChat(reply="async backup")

    result = asyncio.run(_with_fallbacks(primary, [backup]).ainvoke("hi"))

    assert result.content == "async backup"


def test_react_agent_with_tools_fails_over_to_the_backup():
    # The real consumer: create_react_agent binds tools onto the chain (only
    # forwarded to the backups because of RunnableWithFallbacks.__getattr__).
    @tool
    def echo(text: str) -> str:
        """Return the text unchanged."""
        return text

    primary = _FakeChat(error=openai.APIConnectionError(request=_request()))
    backup = _FakeChat(reply="answered by backup")
    agent = create_react_agent(model=_with_fallbacks(primary, [backup]), tools=[echo])

    result = agent.invoke({"messages": [("user", "hi")]})

    assert result["messages"][-1].content == "answered by backup"
    assert (primary.calls, backup.calls) == (1, 1)


def test_failure_and_handover_are_logged(monkeypatch):
    events = []
    monkeypatch.setattr(
        llm_factory, "log_event", lambda event, **fields: events.append((event, fields))
    )
    primary = _FakeChat(
        error=openai.APIConnectionError(request=_request()),
        callbacks=[_ProviderMonitor("primary", "p-model", "http://p.invalid/v1")],
    )
    backup = _FakeChat(
        reply="ok", callbacks=[_ProviderMonitor("fallback_1", "b-model", "http://b.invalid/v1")]
    )

    _with_fallbacks(primary, [backup]).invoke("hi")

    assert [event for event, _ in events] == ["llm_provider_error", "llm_fallback_used"]
    failure, handover = events[0][1], events[1][1]
    assert (failure["provider"], failure["model"]) == ("primary", "p-model")
    assert failure["error_type"] == "APIConnectionError"
    assert (handover["provider"], handover["model"]) == ("fallback_1", "b-model")


def test_non_provider_errors_are_not_logged_as_provider_failures(monkeypatch):
    events = []
    monkeypatch.setattr(
        llm_factory, "log_event", lambda event, **fields: events.append((event, fields))
    )
    primary = _FakeChat(
        error=RuntimeError("a bug"),
        callbacks=[_ProviderMonitor("primary", "p-model", "http://p.invalid/v1")],
    )

    with pytest.raises(RuntimeError):
        _with_fallbacks(primary, [_FakeChat()]).invoke("hi")
    assert events == []


# --- a provider that answers 200 with something that is not a completion ---

_HTML = "<!DOCTYPE html><html><head><title>OpenRouter</title></head><body></body></html>"


def _completion(text: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
    }


@pytest.mark.parametrize(
    "body, message",
    [
        (_HTML, "non-JSON body"),
        ({"error": {"message": "upstream overloaded", "code": 502}}, "upstream overloaded"),
        ({"id": "x", "object": "chat.completion", "choices": None}, "without any choices"),
    ],
    ids=["web-page", "error-in-200", "no-choices"],
)
def test_unusable_200_is_a_provider_error(fresh_llm_cache, body, message):
    from llm_factory import ProviderResponseError, create_llm

    with pytest.raises(ProviderResponseError, match=message):
        create_llm()._create_chat_result(body)


def test_usable_200_still_parses(fresh_llm_cache):
    from llm_factory import create_llm

    result = create_llm()._create_chat_result(_completion("hello"))

    assert result.generations[0].message.content == "hello"


def test_empty_stream_is_a_provider_error(fresh_llm_cache, monkeypatch):
    from langchain_openai import ChatOpenAI
    from llm_factory import ProviderResponseError, create_llm

    monkeypatch.setattr(ChatOpenAI, "_stream", lambda self, *args, **kwargs: iter(()))

    with pytest.raises(ProviderResponseError, match="streamed no chat-completion chunks"):
        list(create_llm()._stream([]))


def test_empty_async_stream_is_a_provider_error(fresh_llm_cache, monkeypatch):
    from langchain_openai import ChatOpenAI
    from llm_factory import ProviderResponseError, create_llm

    async def _no_chunks(self, *args, **kwargs):
        for chunk in ():
            yield chunk

    monkeypatch.setattr(ChatOpenAI, "_astream", _no_chunks)

    async def _drain():
        return [chunk async for chunk in create_llm()._astream([])]

    with pytest.raises(ProviderResponseError, match="streamed no chat-completion chunks"):
        asyncio.run(_drain())


def test_chain_moves_past_a_provider_that_answers_with_a_web_page(fresh_llm_cache, monkeypatch):
    # Regression: the orchestrator's llm.invoke died with "'str' object has no
    # attribute 'model_dump'" when one provider in the chain returned HTML,
    # instead of moving on to the next provider.
    from langchain_openai import ChatOpenAI
    from llm_factory import create_llm

    def _fake_generate(self, messages, stop=None, run_manager=None, **kwargs):
        body = _HTML if self.model_name == "test-model" else _completion("from backup")
        return self._create_chat_result(body)

    monkeypatch.setattr(ChatOpenAI, "_generate", _fake_generate)
    monkeypatch.setenv("LLM_FALLBACK_1_URL", "http://backup.invalid/v1")
    monkeypatch.setenv("LLM_FALLBACK_1_MODEL", "backup-model")

    assert create_llm().invoke("hi").content == "from backup"


# --- process-wide provider cooldown ------------------------------------------


def _down() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=_request())


def _monitored(label: str, cooldown: float = 60.0, **fields) -> _FakeChat:
    """A fake provider with the factory's monitor attached, keyed by its label."""
    monitor = _ProviderMonitor(label, f"{label}-model", f"http://{label}.invalid/v1", cooldown)
    return _FakeChat(callbacks=[monitor], **fields)


def test_failed_primary_is_skipped_on_the_next_call():
    primary, backup = _monitored("primary", error=_down()), _monitored("fallback_1", reply="b")
    chain = _with_fallbacks(primary, [backup])

    chain.invoke("first")
    chain.invoke("second")

    assert (primary.calls, backup.calls) == (1, 2)


def test_cooldown_is_shared_by_every_chain_in_the_process():
    # Clients are cached per create_llm argument tuple, so agents with
    # different settings hold different chains for the same provider; the
    # cooldown is keyed by (url, model) and so covers all of them.
    first_primary = _monitored("primary", error=_down())
    other_primary = _monitored("primary", error=_down())
    backup = _monitored("fallback_1", reply="b")

    _with_fallbacks(first_primary, [backup]).invoke("trips the cooldown")
    _with_fallbacks(other_primary, [backup]).invoke("skips the primary")

    assert other_primary.calls == 0


def test_primary_is_tried_again_once_the_cooldown_ends(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(llm_factory, "_clock", lambda: now[0])
    primary, backup = _monitored("primary", error=_down()), _monitored("fallback_1", reply="b")
    chain = _with_fallbacks(primary, [backup])

    chain.invoke("trips the cooldown")
    now[0] += 59
    chain.invoke("still cooling down")
    assert primary.calls == 1

    now[0] += 2
    primary.error = None  # DeepSeek is back
    assert chain.invoke("cooldown over").content == "ok"
    assert primary.calls == 2


def test_async_calls_skip_a_cooling_primary():
    primary, backup = _monitored("primary", error=_down()), _monitored("fallback_1", reply="b")
    chain = _with_fallbacks(primary, [backup])

    async def _two_calls():
        await chain.ainvoke("first")
        return await chain.ainvoke("second")

    assert asyncio.run(_two_calls()).content == "b"
    assert (primary.calls, backup.calls) == (1, 2)


def test_bad_request_fails_over_but_starts_no_cooldown():
    # A 400 (e.g. context too long) is about the request, not the provider.
    request = _request()
    bad_request = openai.BadRequestError(
        "context too long", response=httpx.Response(400, request=request), body=None
    )
    primary = _monitored("primary", error=bad_request)
    backup = _monitored("fallback_1", reply="b")
    chain = _with_fallbacks(primary, [backup])

    chain.invoke("first")
    chain.invoke("second")

    assert (primary.calls, backup.calls) == (2, 2)


def test_zero_cooldown_tries_the_primary_every_call():
    primary = _monitored("primary", cooldown=0, error=_down())
    backup = _monitored("fallback_1", cooldown=0, reply="b")
    chain = _with_fallbacks(primary, [backup])

    chain.invoke("first")
    chain.invoke("second")

    assert primary.calls == 2


def test_last_provider_is_never_skipped():
    primary = _monitored("primary", error=_down())
    backup = _monitored("fallback_1", error=_down())
    chain = _with_fallbacks(primary, [backup])

    with pytest.raises(openai.APIConnectionError):
        chain.invoke("both down: both enter cooldown")
    with pytest.raises(openai.APIConnectionError):
        chain.invoke("primary skipped, backup still tried")

    assert (primary.calls, backup.calls) == (1, 2)


def test_success_ends_a_cooldown_early():
    # A provider that is in cooldown but still gets a call (here: as the last
    # provider of another chain) and answers is healthy again everywhere.
    failing = _monitored("shared", error=_down())
    backup = _monitored("fallback_1", reply="b")
    _with_fallbacks(failing, [backup]).invoke("trips the cooldown on 'shared'")

    healthy = _monitored("shared", reply="recovered")
    _with_fallbacks(_monitored("other", error=_down()), [healthy]).invoke("served by 'shared'")

    retry = _monitored("shared", reply="primary again")
    assert _with_fallbacks(retry, [backup]).invoke("not skipped").content == "primary again"


def test_cooldown_start_is_logged(monkeypatch):
    events = []
    monkeypatch.setattr(
        llm_factory, "log_event", lambda event, **fields: events.append((event, fields))
    )
    chain = _with_fallbacks(
        _monitored("primary", cooldown=30, error=_down()), [_monitored("fallback_1")]
    )

    chain.invoke("hi")

    cooldowns = [fields for event, fields in events if event == "llm_provider_cooldown"]
    assert cooldowns == [
        {
            "provider": "primary",
            "model": "primary-model",
            "url": "http://primary.invalid/v1",
            "seconds": 30,
        }
    ]


def test_cooldown_reaches_real_clients_through_create_llm(fresh_llm_cache, monkeypatch):
    # End to end through the factory, with a tools-bound copy (as
    # create_react_agent makes) sharing the cooldown with the plain one.
    from langchain_openai import ChatOpenAI
    from llm_factory import FailoverChain, create_llm

    calls = []

    def _fake_generate(self, messages, stop=None, run_manager=None, **kwargs):
        calls.append(self.model_name)
        if self.model_name == "test-model":
            raise _down()
        return self._create_chat_result(_completion("from backup"))

    monkeypatch.setattr(ChatOpenAI, "_generate", _fake_generate)
    monkeypatch.setenv("LLM_FALLBACK_1_URL", "http://backup.invalid/v1")
    monkeypatch.setenv("LLM_FALLBACK_1_MODEL", "backup-model")

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        return query

    orchestrator = create_llm(temperature=0.1)
    worker = create_llm(temperature=0.9).bind_tools([lookup])
    assert isinstance(worker, FailoverChain)

    orchestrator.invoke("plan")
    worker.invoke("step")

    assert calls == ["test-model", "backup-model", "backup-model"]
