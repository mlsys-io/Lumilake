"""Retry timing controls for the runtime manager's backoff tests."""

import pytest

import lumilake_server.runtime.runtime_manager as fm_mod


def record_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replace the retry loop's sleep and return the delays it was asked to wait."""
    delays: list[float] = []

    async def _noop_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(fm_mod.asyncio, "sleep", _noop_sleep)
    return delays
