"""A remote optimizer runs in-process; other optimizers share the warm process."""

import asyncio
from typing import Any

import pytest

from lumilake_server.runtime import server as server_module
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.optimizer.remote import RemoteOptimizer
from lumilake_server.runtime.protocol import RequestCancelledError
from tests.runtime.server.conftest import schedule
from tests.support.runtime_server import RecordingRuntimeManager

_SCHEDULE = Schedule(worker_assignment={"w1": ["n1"]})


@pytest.fixture()
def remote(monkeypatch: pytest.MonkeyPatch) -> RemoteOptimizer:
    optimizer = RemoteOptimizer(
        base_url="http://127.0.0.1:9", optimizer_type="halo-greedy"
    )
    monkeypatch.setattr(server_module, "create_optimizer", lambda **kwargs: optimizer)
    return optimizer


@pytest.mark.asyncio
async def test_remote_optimizer_runs_in_process(
    server_factory, remote: RemoteOptimizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _answer(*args: Any) -> Schedule:
        return _SCHEDULE

    monkeypatch.setattr(remote, "generate_schedule_async", _answer)
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()
    monkeypatch.setattr(
        server_module,
        "schedule_in_process",
        lambda *args, **kwargs: pytest.fail(
            "a remote optimizer must not use the warm process"
        ),
    )

    assert await schedule(server, "remote-halo") == _SCHEDULE


@pytest.mark.asyncio
async def test_cancelling_the_request_stops_the_remote_call(
    server_factory, remote: RemoteOptimizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def _hang(*args: Any) -> Schedule:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        raise AssertionError("unreachable")

    monkeypatch.setattr(remote, "generate_schedule_async", _hang)
    server = server_factory()
    runtime_manager = RecordingRuntimeManager()
    server.runtime_manager = runtime_manager

    call = asyncio.create_task(schedule(server, "remote-halo"))
    await started.wait()
    await runtime_manager.cancel_request("req-1")

    with pytest.raises(RequestCancelledError):
        await call
    assert cancelled.is_set()
