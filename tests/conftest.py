"""Shared test infrastructure.

The env vars must be set *before* the first pipeline import, and the CWD must
be the repo root *before* any module calls ``load_skills()``. Both are
import-time concerns (see ``docs/history/TESTING_GUIDE.md`` → "The import-time side-effect
problem"), so both happen here at module top level, not inside fixtures.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Must precede every pipeline import. Port 9 (discard) makes any accidental
# live LLM call fail instantly instead of silently hitting a real server.
# ``load_dotenv`` (called at import in several modules) never overrides an
# already-set variable, so these beat a developer's real ``.env``.
os.environ.setdefault("LLM_MODEL", "test-model")
os.environ.setdefault("LLM_URL", "http://127.0.0.1:9/v1")
os.environ.setdefault("LLM_KEY", "test-key")
os.environ.setdefault("CONFIG_PATH", str(REPO_ROOT / "agents" / "agent_config.json"))

# skill_loader.root_dir is CWD-relative; agents/ modules call load_skills() at
# import, which can happen during collection — so pin CWD here.
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT))  # redundant after `pip install -e .`, harmless

import pytest  # noqa: E402

_CLIENT_TUNING_VARS = frozenset({"LLM_TIMEOUT", "LLM_MAX_RETRIES", "LLM_FAILOVER_COOLDOWN"})


@pytest.fixture(autouse=True)
def _no_backup_llm_env(monkeypatch):
    """Keep a developer's real backup-provider settings out of every test.

    ``load_dotenv`` runs when ``llm_factory`` is imported, so ``LLM_FALLBACK_*``
    from a real ``.env`` would otherwise reach ``create_llm`` and an accidental
    call to the port-9 dummy above would fail over to a real, paid provider.
    Tests that need backups set them with ``monkeypatch.setenv``.

    Provider cooldowns are process-wide state, so they are reset around every
    test too: a primary failed by one test must not be skipped in the next.
    """
    from llm_factory import reset_provider_cooldowns

    for name in list(os.environ):
        if name.startswith("LLM_FALLBACK_") or name in _CLIENT_TUNING_VARS:
            monkeypatch.delenv(name)
    reset_provider_cooldowns()
    yield
    reset_provider_cooldowns()


@pytest.fixture()
def fresh_llm_cache():
    """Clear the ``create_llm`` lru_cache around a test that varies env vars."""
    from llm_factory import create_llm

    create_llm.cache_clear()
    yield
    create_llm.cache_clear()
