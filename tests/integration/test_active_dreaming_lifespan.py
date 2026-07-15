"""Active Dreaming — bridge lifespan integration tests (the identity-hash invariant).

The project conventions hard rule says every change touching ``bridge/app/main.py``
lifespan must include a regression test asserting ``identity_hash``
byte-equality across the affected lifecycle. The active-dreaming feature added
its wiring in lifespan; this file is that regression.

Two complementary tests:

1. **identity_hash byte-equality**: boot the bridge with
   ``AEROS_ACTIVE_DREAM=1``, snapshot ``identity_hash``, force a
   handful of cycles by calling the dreamer directly (so we don't
   wait 24h for the interval), snapshot again, assert byte-equal.
2. **shutdown abort**: boot with the dreamer wired, snapshot
   reflection_summary count, exit the lifespan, verify a
   ``dream_cycle_aborted`` cursor row landed.

We keep the bridge boot lightweight via the same env-var disable
toggles other lifespan tests already use (mock robot, no SQLite
sidecars for executions). The dreamer itself uses the in-memory
``EpisodicStore`` the PersistentAgent creates by default.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from bridge.app.main import app


def _isolate_lifespan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    active_dream: str = "1",
) -> None:
    """Set the env vars the bridge lifespan reads so each test is hermetic.

    Without this, env state leaks between tests in the wider suite —
    the bridge ``app`` is a module-level singleton, so its lifespan
    reads ``os.environ`` fresh on every enter. Each test that touches
    lifespan-driven state has to set its own env in the test scope,
    not at module import time.
    """
    monkeypatch.setenv("AEROS_ACTIVE_DREAM", active_dream)
    monkeypatch.setenv("AEROS_DREAM_PROVIDER", "noop")
    monkeypatch.setenv("AEROS_DREAM_INTERVAL_SECONDS", "3600")
    monkeypatch.setenv("AEROS_EXECUTION_STORE_DB", "")
    monkeypatch.setenv("AEROS_EVOLUTION_AUDIT_DB", "")
    # Dreamer requires both a wired persona_emitter AND a SQLite-backed
    # episodic store. Force both ON regardless of prior test pollution.
    monkeypatch.setenv("AEROS_PERSONA_EMIT", "1")
    monkeypatch.setenv("AEROS_EPISODIC_DB", str(tmp_path / "lifespan_test_episodic.db"))
    keys_dir = tmp_path / "trusted_keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    key_path = tmp_path / "resident_signing.key"
    monkeypatch.setenv("AEROS_AUDIT_KEY_PATH", str(key_path))
    monkeypatch.setenv("AEROS_TRUSTED_KEYS_DIR", str(keys_dir))


@pytest.mark.asyncio
async def test_bridge_lifespan_identity_hash_byte_equal_with_active_dreaming(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """the identity-hash invariant — Active Dreaming wiring must not flip identity_hash.

    Boots the bridge in-process via its lifespan context, snapshots
    identity_hash, forces 10 dream cycles via the noop provider, then
    re-snapshots. The two hashes must be byte-equal.
    """
    _isolate_lifespan(monkeypatch, tmp_path)

    async with app.router.lifespan_context(app):
        agent = app.state.persistent_agent
        dreamer = app.state.active_dreamer
        # The dreamer should have been wired (env flag is on + emitter
        # is wired + episodic.store exists in the SQLite-backed path).
        assert dreamer is not None, "active_dreamer should be wired"
        before = agent.identity_hash

        identity_hash = agent.identity_hash
        for _ in range(10):
            await dreamer.run_cycle(identity_hash)

        after = agent.identity_hash
        assert before == after, f"identity_hash flipped under Active Dreaming: {before} -> {after}"


@pytest.mark.asyncio
async def test_bridge_lifespan_shutdown_writes_dream_cycle_aborted_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan exit must write a shutdown-abort ``dream_cycle_aborted`` cursor row.

    The background loop's CancelledError handler routes through
    ``run_cycle_with_abort`` so even a shutdown mid-cycle leaves a
    cursor row on the audit chain.
    """
    _isolate_lifespan(monkeypatch, tmp_path)

    identity_hash: str | None = None
    store_path: str | None = None

    async with app.router.lifespan_context(app):
        agent = app.state.persistent_agent
        identity_hash = agent.identity_hash
        # Capture the store path so we can reopen it after lifespan
        # close and check the abort row landed.
        assert agent.episodic.store is not None
        store_path = agent.episodic.store.path
        # Give the background task one tick to start, then we exit
        # the context which triggers the cancel + abort.
        await asyncio.sleep(0.05)

    # After lifespan close: reopen the store and verify the abort row.
    from aeros.runtime.episodic_db import EpisodicStore

    assert store_path is not None
    assert identity_hash is not None
    store = EpisodicStore(store_path)
    try:
        aborted = store.by_kind(identity_hash, "dream_cycle_aborted")
        assert len(aborted) >= 1, (
            "lifespan exit should have written at least one dream_cycle_aborted row"
        )
    finally:
        store.close()


@pytest.mark.asyncio
async def test_bridge_lifespan_with_active_dream_disabled_doesnt_wire_dreamer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default-disabled toggle must yield app.state.active_dreamer == None.

    Operators who haven't opted in to Active Dreaming see zero impact;
    the lifespan still completes successfully.
    """
    _isolate_lifespan(monkeypatch, tmp_path, active_dream="0")

    async with app.router.lifespan_context(app):
        assert app.state.active_dreamer is None
        assert app.state.active_dreamer_task is None
