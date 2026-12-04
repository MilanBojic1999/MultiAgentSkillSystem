"""The single place LLM clients are built (``create_llm``).

The primary endpoint comes from ``LLM_URL`` / ``LLM_MODEL`` / ``LLM_KEY``, or
from an agent's ``llm`` block. Optional backup providers are declared as
numbered env vars and tried in order when the primary fails with an API error:

    LLM_FALLBACK_1_URL=https://openrouter.ai/api/v1
    LLM_FALLBACK_1_MODEL=deepseek/deepseek-chat
    LLM_FALLBACK_1_KEY=sk-or-...          # optional (vLLM / Ollama need none)

Every backup must be OpenAI-compatible. With no ``LLM_FALLBACK_*`` vars set,
``create_llm`` returns a single client, with no fallback chain around it.
"""

import os
import re
import time
from functools import lru_cache
from typing import Any, AsyncIterator, Callable, Iterator, NamedTuple, Optional, Sequence

import httpx
import openai
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.runnables.fallbacks import RunnableWithFallbacks
from langchain_openai import ChatOpenAI

from utils.logger import log_event

load_dotenv()

DEFAULT_TEMPERATURE = 0.9
DEFAULT_MAX_TOKENS = 4096
DEFAULT_API_KEY_ENV = "LLM_KEY"
DEFAULT_FAILOVER_COOLDOWN = 60.0

_URL_HINT = (
    "Check that the URL is the provider's OpenAI-compatible base URL "
    "(usually ending in /v1, e.g. https://openrouter.ai/api/v1)."
)


class ProviderResponseError(RuntimeError):
    """A provider answered, but not with a usable chat completion."""


# Errors from one provider that hand the call to the next one. openai.APIError
# covers connection failures, timeouts and every HTTP error status (429, 5xx,
# 402 out-of-balance, 401, 400...). httpx.TransportError covers a connection
# that drops mid-stream, which the openai SDK lets through unwrapped.
# ProviderResponseError covers a 200 that is not a chat completion. Anything
# else (ToolBudgetExceededError, cancellation, bugs) propagates immediately.
FAILOVER_ERRORS: tuple[type[BaseException], ...] = (
    openai.APIError,
    httpx.TransportError,
    ProviderResponseError,
)

_FALLBACK_VAR = re.compile(r"^LLM_FALLBACK_(\d+)_(URL|MODEL|KEY)$")


class _CheckedChatOpenAI(ChatOpenAI):
    """``ChatOpenAI`` that reports an unusable 200 answer as ``ProviderResponseError``.

    An endpoint that answers 200 with something other than a chat completion
    would otherwise fail with an error the fallback chain does not hand over
    on, so the run would die instead of trying the next provider:
    - a non-JSON body, typically a web page because the base URL is wrong. The
      openai SDK returns it as raw text, and langchain then raises
      ``AttributeError: 'str' object has no attribute 'model_dump'``;
    - an empty stream, the streaming form of the same mistake (``ValueError``);
    - a JSON body carrying ``error`` or no ``choices`` (``ValueError``/``TypeError``).
    """

    # Keep the run name in traces and astream_events identical to plain ChatOpenAI.
    name: Optional[str] = "ChatOpenAI"

    def _create_chat_result(self, response: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(response, str):
            raise ProviderResponseError(
                f"{self.openai_api_base} answered with a non-JSON body "
                f"({response[:120]!r}), not a chat completion. {_URL_HINT}"
            )
        body = response if isinstance(response, dict) else response.model_dump()
        if body.get("error"):
            raise ProviderResponseError(
                f"{self.openai_api_base} answered 200 with an error: {str(body['error'])[:200]}"
            )
        if body.get("choices") is None:
            raise ProviderResponseError(
                f"{self.openai_api_base} answered 200 without any choices. {_URL_HINT}"
            )
        return super()._create_chat_result(response, *args, **kwargs)

    def _empty_stream(self) -> ProviderResponseError:
        return ProviderResponseError(
            f"{self.openai_api_base} streamed no chat-completion chunks. {_URL_HINT}"
        )

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        empty = True
        for chunk in super()._stream(*args, **kwargs):
            empty = False
            yield chunk
        if empty:
            raise self._empty_stream()

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        empty = True
        async for chunk in super()._astream(*args, **kwargs):
            empty = False
            yield chunk
        if empty:
            raise self._empty_stream()


class FallbackSpec(NamedTuple):
    index: int
    url: str
    model: str
    api_key: str


# Process-wide provider cooldowns: (url, model) -> clock time the cooldown ends.
# Shared by every client and every run in this Python process (all API-server
# requests; one CLI run), in memory only, so a restart clears it.
_cooldown_until: dict[tuple[str, str], float] = {}
_clock = time.monotonic


def reset_provider_cooldowns() -> None:
    """Forget every provider cooldown (tests; or to retry the primary at once)."""
    _cooldown_until.clear()


class _ProviderMonitor(BaseCallbackHandler):
    """Logs provider failures and backup usage for one client, and starts the
    provider's cooldown when it fails.

    ``RunnableWithFallbacks`` re-raises the *primary's* error once every
    provider has failed, and says nothing when a backup succeeds, so this is
    the only record of which provider served or failed a call. Never logs keys.

    A failure that hands the call over puts the provider in cooldown for
    ``cooldown_seconds`` (0 = never), during which ``FailoverChain`` skips it.
    A 400 does not: it is usually about the request, not the provider. A
    success ends the cooldown early.
    """

    run_inline = True  # cheap and synchronous; skip the executor hop in async runs

    def __init__(self, label: str, model: str, url: str, cooldown_seconds: float = 0.0) -> None:
        self.label = label
        self.model = model
        self.url = url
        self.cooldown_seconds = cooldown_seconds
        self.key = (url, model)

    def cooling_down(self) -> bool:
        return _cooldown_until.get(self.key, 0.0) > _clock()

    def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
        if self.label != "primary":
            log_event("llm_fallback_used", provider=self.label, model=self.model, url=self.url)

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        _cooldown_until.pop(self.key, None)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        if not isinstance(error, FAILOVER_ERRORS):
            return
        log_event(
            "llm_provider_error",
            provider=self.label,
            model=self.model,
            url=self.url,
            error_type=type(error).__name__,
            error=str(error)[:300],
        )
        if self.cooldown_seconds > 0 and not isinstance(error, openai.BadRequestError):
            _cooldown_until[self.key] = _clock() + self.cooldown_seconds
            log_event(
                "llm_provider_cooldown",
                provider=self.label,
                model=self.model,
                url=self.url,
                seconds=self.cooldown_seconds,
            )


def _monitor_of(runnable: Runnable) -> Optional[_ProviderMonitor]:
    """The ``_ProviderMonitor`` attached to a provider client, looking through
    the ``RunnableBinding`` that ``bind_tools`` wraps it in."""
    client = getattr(runnable, "bound", runnable)
    callbacks = getattr(client, "callbacks", None)
    handlers = getattr(callbacks, "handlers", callbacks) or ()
    return next((h for h in handlers if isinstance(h, _ProviderMonitor)), None)


class FailoverChain(RunnableWithFallbacks):
    """``RunnableWithFallbacks`` that skips providers in cooldown.

    Every call still walks the chain in order, but a provider whose cooldown is
    running is passed over without a request. The last provider is never
    skipped, so there is always one to try. Overriding ``runnables`` covers
    invoke, ainvoke, stream and astream, and ``bind_tools`` keeps this class
    (``RunnableWithFallbacks.__getattr__`` rebuilds via ``self.__class__``).
    """

    @property
    def runnables(self) -> Iterator[Runnable]:
        *skippable, last = (self.runnable, *self.fallbacks)
        for runnable in skippable:
            monitor = _monitor_of(runnable)
            if monitor is None or not monitor.cooling_down():
                yield runnable
        yield last


def _env_number(name: str, cast: Callable[[str], Any]) -> Any:
    """Parse an optional numeric env var; ``None`` when unset or blank."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return cast(raw)
    except ValueError:
        raise EnvironmentError(f"{name} must be a number, got {raw!r}.") from None


def _client_kwargs() -> dict[str, Any]:
    """``LLM_TIMEOUT`` (seconds) / ``LLM_MAX_RETRIES``, applied to every client.

    Passed only when set, so the SDK defaults are untouched otherwise. With
    backups configured, a hung primary costs timeout x (retries + 1) on every
    call before the backup is tried, so it is worth lowering both.
    """
    kwargs: dict[str, Any] = {}
    timeout = _env_number("LLM_TIMEOUT", float)
    if timeout is not None:
        kwargs["timeout"] = timeout
    max_retries = _env_number("LLM_MAX_RETRIES", int)
    if max_retries is not None:
        kwargs["max_retries"] = max_retries
    return kwargs


def _fallback_specs() -> list[FallbackSpec]:
    """Read the ``LLM_FALLBACK_<n>_*`` backup providers, ordered by ``n``.

    Gaps in the numbering are fine. An index with only a KEY (URL and MODEL
    blank or unset) is ignored, so commenting those two out disables a
    backup; an index with one of URL/MODEL but not the other is an error.
    """
    found: dict[int, dict[str, str]] = {}
    for name, value in os.environ.items():
        match = _FALLBACK_VAR.match(name)
        if match:
            found.setdefault(int(match.group(1)), {})[match.group(2)] = value.strip()

    specs = []
    for index in sorted(found):
        fields = found[index]
        url, model = fields.get("URL", ""), fields.get("MODEL", "")
        if not url and not model:
            continue
        missing = [
            f"LLM_FALLBACK_{index}_{key}"
            for key, value in (("URL", url), ("MODEL", model))
            if not value
        ]
        if missing:
            raise EnvironmentError(
                f"Backup LLM provider {index} is incomplete: missing {', '.join(missing)}. "
                f"Set both LLM_FALLBACK_{index}_URL and LLM_FALLBACK_{index}_MODEL "
                f"(LLM_FALLBACK_{index}_KEY is optional)."
            )
        specs.append(FallbackSpec(index, url, model, fields.get("KEY", "")))
    return specs


def _build_client(
    model: str,
    url: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    streaming: bool,
    label: str,
    cooldown_seconds: float = 0.0,
) -> ChatOpenAI:
    return _CheckedChatOpenAI(
        model=model,
        openai_api_key=api_key,
        openai_api_base=url,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=streaming,
        callbacks=[_ProviderMonitor(label, model, url, cooldown_seconds)],
        **_client_kwargs(),
    )


def _with_fallbacks(primary: BaseChatModel, backups: Sequence[BaseChatModel]) -> FailoverChain:
    """Chain ``backups`` behind ``primary``, failing over only on ``FAILOVER_ERRORS``.

    The result forwards plain attributes (``.model_name``, ``.temperature``) to
    the primary, and methods returning a Runnable (``.bind_tools``, as called
    by ``create_react_agent``) to the primary *and* every backup.
    """
    return FailoverChain(
        runnable=primary, fallbacks=list(backups), exceptions_to_handle=FAILOVER_ERRORS
    )


def _failover_cooldown() -> float:
    """``LLM_FAILOVER_COOLDOWN`` seconds (default 60; 0 or less disables)."""
    seconds = _env_number("LLM_FAILOVER_COOLDOWN", float)
    if seconds is None:
        return DEFAULT_FAILOVER_COOLDOWN
    return max(seconds, 0.0)


@lru_cache(maxsize=None)
def create_llm(
    model: Optional[str] = None,
    url: Optional[str] = None,
    api_key_env: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    streaming: Optional[bool] = False
) -> BaseChatModel | FailoverChain:
    """Build (and cache) the chat client for an OpenAI-compatible endpoint.

    model/url fall back to LLM_MODEL/LLM_URL from the environment. api_key_env
    names the environment variable holding the API key (defaults to LLM_KEY),
    so per-agent configs (Phase 4.3) can point at a different key without
    ever storing the key itself in agent_config.json. Instances are cached by
    the exact parameter tuple, so repeated calls with the same config reuse
    one client.

    With ``LLM_FALLBACK_<n>_*`` backups configured, the primary is wrapped in
    a ``FailoverChain``. Each backup reuses this call's temperature,
    max_tokens and streaming; the per-call model/url/api_key_env only change
    the primary. A provider that fails is skipped process-wide for
    ``LLM_FAILOVER_COOLDOWN`` seconds.
    """
    model = model or os.getenv("LLM_MODEL")
    url = url or os.getenv("LLM_URL")
    api_key_env = api_key_env or DEFAULT_API_KEY_ENV
    api_key = os.getenv(api_key_env, "")

    missing = [name for name, value in (("LLM_MODEL", model), ("LLM_URL", url)) if not value]
    if missing:
        raise EnvironmentError(
            f"Missing required LLM configuration: {', '.join(missing)}. "
            f"Set them in .env, or pass model=/url= explicitly."
        )

    temperature = DEFAULT_TEMPERATURE if temperature is None else temperature
    max_tokens = DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens

    specs = _fallback_specs()
    # A lone client has nothing to skip to, so it never goes into cooldown.
    cooldown = _failover_cooldown() if specs else 0.0

    primary = _build_client(
        model, url, api_key, temperature, max_tokens, streaming, "primary", cooldown
    )
    if not specs:
        return primary

    backups = [
        _build_client(spec.model, spec.url, spec.api_key, temperature, max_tokens, streaming,
                      f"fallback_{spec.index}", cooldown)
        for spec in specs
    ]
    log_event(
        "llm_client_built",
        primary=model,
        fallbacks=[spec.model for spec in specs],
        cooldown_seconds=cooldown,
    )
    return _with_fallbacks(primary, backups)
