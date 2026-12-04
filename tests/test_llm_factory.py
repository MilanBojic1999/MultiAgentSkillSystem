"""llm_factory.create_llm — env fallbacks, caching, defaults, missing-var errors,
and the LLM_FALLBACK_<n>_* backup-provider chain.

Constructing ChatOpenAI is offline-safe (no connection is opened), so these run
without a network. ``fresh_llm_cache`` clears the lru_cache around each test.
"""

import pytest


def test_env_fallback_uses_conftest_dummies(fresh_llm_cache):
    from llm_factory import create_llm

    assert create_llm().model_name == "test-model"


def test_missing_model_and_url_raise_naming_them(fresh_llm_cache, monkeypatch):
    from llm_factory import create_llm

    # load_dotenv already ran at import, so delete from the live environment.
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_URL", raising=False)
    with pytest.raises(EnvironmentError, match="LLM_MODEL, LLM_URL"):
        create_llm(model=None, url=None)


def test_same_args_are_cached_identical(fresh_llm_cache):
    from llm_factory import create_llm

    assert create_llm() is create_llm()


def test_different_temperature_is_a_different_object(fresh_llm_cache):
    from llm_factory import create_llm

    assert create_llm(temperature=0.1) is not create_llm(temperature=0.2)


def test_defaults_are_applied(fresh_llm_cache):
    from llm_factory import create_llm

    client = create_llm()
    assert client.temperature == 0.9
    assert client.max_tokens == 4096


def test_explicit_zero_temperature_is_respected(fresh_llm_cache):
    # Guards against an `or`-style falsy bug that would coerce 0.0 to the default.
    from llm_factory import create_llm

    assert create_llm(temperature=0.0).temperature == 0.0


# --- backup providers (LLM_FALLBACK_<n>_*) --------------------------------


def _set_backup(monkeypatch, index, url, model, key=None):
    monkeypatch.setenv(f"LLM_FALLBACK_{index}_URL", url)
    monkeypatch.setenv(f"LLM_FALLBACK_{index}_MODEL", model)
    if key is not None:
        monkeypatch.setenv(f"LLM_FALLBACK_{index}_KEY", key)


def test_no_backups_returns_a_single_client(fresh_llm_cache):
    # The zero-config path stays one ChatOpenAI client, with no chain around it,
    # and keeps ChatOpenAI's run name in traces and astream_events.
    from langchain_core.runnables.fallbacks import RunnableWithFallbacks
    from langchain_openai import ChatOpenAI
    from llm_factory import create_llm

    client = create_llm()

    assert isinstance(client, ChatOpenAI)
    assert not isinstance(client, RunnableWithFallbacks)
    assert client.get_name() == "ChatOpenAI"


def test_backup_wraps_primary_and_inherits_call_settings(fresh_llm_cache, monkeypatch):
    from langchain_core.runnables.fallbacks import RunnableWithFallbacks
    from llm_factory import FAILOVER_ERRORS, create_llm

    _set_backup(monkeypatch, 1, "http://backup.invalid/v1", "backup-model", "backup-key")
    kwargs = dict(model="agent-model", temperature=0.2, max_tokens=512, streaming=True)

    client = create_llm(**kwargs)

    assert isinstance(client, RunnableWithFallbacks)
    assert client.exceptions_to_handle == FAILOVER_ERRORS
    # Plain attributes are forwarded to the primary.
    assert client.model_name == "agent-model"
    assert client.temperature == 0.2
    (backup,) = client.fallbacks
    assert backup.model_name == "backup-model"
    assert backup.openai_api_base == "http://backup.invalid/v1"
    assert (backup.temperature, backup.max_tokens, backup.streaming) == (0.2, 512, True)
    assert create_llm(**kwargs) is client


def test_backups_are_ordered_by_number_not_by_name(fresh_llm_cache, monkeypatch):
    from llm_factory import create_llm

    _set_backup(monkeypatch, 10, "http://ten.invalid/v1", "model-10")
    _set_backup(monkeypatch, 2, "http://two.invalid/v1", "model-2")

    assert [b.model_name for b in create_llm().fallbacks] == ["model-2", "model-10"]


def test_incomplete_backup_raises_naming_the_missing_var(fresh_llm_cache, monkeypatch):
    from llm_factory import create_llm

    monkeypatch.setenv("LLM_FALLBACK_1_URL", "http://backup.invalid/v1")
    with pytest.raises(EnvironmentError, match="LLM_FALLBACK_1_MODEL"):
        create_llm()


def test_backup_with_only_a_key_is_ignored(fresh_llm_cache, monkeypatch):
    # Commenting out URL and MODEL is how a backup is parked without deleting its key.
    from langchain_core.runnables.fallbacks import RunnableWithFallbacks
    from llm_factory import create_llm

    monkeypatch.setenv("LLM_FALLBACK_1_KEY", "parked-key")
    assert not isinstance(create_llm(), RunnableWithFallbacks)


def test_timeout_and_retries_reach_every_client(fresh_llm_cache, monkeypatch):
    from llm_factory import create_llm

    monkeypatch.setenv("LLM_TIMEOUT", "45")
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    _set_backup(monkeypatch, 1, "http://backup.invalid/v1", "backup-model")

    client = create_llm()

    for provider in (client.runnable, *client.fallbacks):
        assert provider.request_timeout == 45.0
        assert provider.max_retries == 1


def test_unset_timeout_and_retries_keep_the_sdk_defaults(fresh_llm_cache):
    from langchain_openai import ChatOpenAI
    from llm_factory import create_llm

    reference = ChatOpenAI(model="m", api_key="k", base_url="http://127.0.0.1:9/v1")
    client = create_llm()

    assert client.request_timeout == reference.request_timeout
    assert client.max_retries == reference.max_retries


def test_non_numeric_timeout_raises_naming_it(fresh_llm_cache, monkeypatch):
    from llm_factory import create_llm

    monkeypatch.setenv("LLM_TIMEOUT", "soon")
    with pytest.raises(EnvironmentError, match="LLM_TIMEOUT"):
        create_llm()


def test_bind_tools_reaches_every_provider(fresh_llm_cache, monkeypatch):
    # create_react_agent calls .bind_tools() on whatever create_llm returns; the
    # backups must get the tools too, and the failover filter must survive.
    from langchain_core.runnables.fallbacks import RunnableWithFallbacks
    from langchain_core.tools import tool
    from llm_factory import FAILOVER_ERRORS, create_llm

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        return query

    _set_backup(monkeypatch, 1, "http://backup.invalid/v1", "backup-model")

    bound = create_llm().bind_tools([lookup])

    assert isinstance(bound, RunnableWithFallbacks)
    assert bound.exceptions_to_handle == FAILOVER_ERRORS
    assert len(bound.fallbacks) == 1
    for provider in (bound.runnable, *bound.fallbacks):
        assert provider.kwargs["tools"][0]["function"]["name"] == "lookup"


def _monitors(client):
    from llm_factory import _monitor_of

    return [_monitor_of(provider) for provider in (client.runnable, *client.fallbacks)]


def test_backups_get_the_default_cooldown(fresh_llm_cache, monkeypatch):
    from llm_factory import DEFAULT_FAILOVER_COOLDOWN, create_llm

    _set_backup(monkeypatch, 1, "http://backup.invalid/v1", "backup-model")

    assert [m.cooldown_seconds for m in _monitors(create_llm())] == [DEFAULT_FAILOVER_COOLDOWN] * 2


@pytest.mark.parametrize("raw, expected", [("15", 15.0), ("0", 0.0), ("-5", 0.0)])
def test_cooldown_comes_from_the_env(fresh_llm_cache, monkeypatch, raw, expected):
    from llm_factory import create_llm

    monkeypatch.setenv("LLM_FAILOVER_COOLDOWN", raw)
    _set_backup(monkeypatch, 1, "http://backup.invalid/v1", "backup-model")

    assert [m.cooldown_seconds for m in _monitors(create_llm())] == [expected] * 2


def test_non_numeric_cooldown_raises_naming_it(fresh_llm_cache, monkeypatch):
    from llm_factory import create_llm

    monkeypatch.setenv("LLM_FAILOVER_COOLDOWN", "a minute")
    _set_backup(monkeypatch, 1, "http://backup.invalid/v1", "backup-model")

    with pytest.raises(EnvironmentError, match="LLM_FAILOVER_COOLDOWN"):
        create_llm()


def test_lone_client_never_enters_cooldown(fresh_llm_cache):
    # Without backups there is nothing to skip to.
    from llm_factory import _monitor_of, create_llm

    assert _monitor_of(create_llm()).cooldown_seconds == 0.0
