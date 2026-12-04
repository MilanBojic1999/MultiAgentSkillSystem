"""Failover behaviour of the backup-provider chain built by ``llm_factory``.

In-process fake chat models stand in for the providers (no network): the
primary raises, the backup answers. The chain must hand a call over only on
provider/API errors, work under ``create_react_agent`` with tools bound, and
log which provider failed and which one took over.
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
from llm_factory import _ProviderLogger, _with_fallbacks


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
        callbacks=[_ProviderLogger("primary", "p-model", "http://p.invalid/v1")],
    )
    backup = _FakeChat(
        reply="ok", callbacks=[_ProviderLogger("fallback_1", "b-model", "http://b.invalid/v1")]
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
        callbacks=[_ProviderLogger("primary", "p-model", "http://p.invalid/v1")],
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
