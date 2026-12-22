"""A remote optimizer runs in-process; other optimizers share the warm process."""

import asyncio
from typing import Any

import httpx
import pytest

from lumilake import envs
from lumilake_hook import WorkerProfile
from lumilake_server.runtime import server as server_module
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.optimizer.remote import RemoteOptimizer
from lumilake_server.runtime.protocol import RequestCancelledError
from tests.runtime.server.conftest import graph, schedule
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
    calls: list[str] = []

    async def _answer(*args: Any) -> Schedule:
        calls.append("generate_schedule_async")
        return _SCHEDULE

    monkeypatch.setattr(remote, "generate_schedule_async", _answer)
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()

    assert await schedule(server, "remote-halo") == _SCHEDULE
    assert calls == ["generate_schedule_async"]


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


@pytest.mark.asyncio
async def test_remote_optimizer_times_out_with_a_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optimizer = RemoteOptimizer(
        base_url="http://127.0.0.1:9", optimizer_type="halo-greedy"
    )
    monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 0.1)

    async def _hang(self: Any, *args: Any, **kwargs: Any) -> Any:
        await asyncio.Event().wait()

    monkeypatch.setattr(httpx.AsyncClient, "post", _hang)

    with pytest.raises(RuntimeError, match="timed out after 0.1s"):
        await optimizer.generate_schedule_async(
            graph(), ["w1"], {"w1": WorkerProfile()}, {}
        )


@pytest.mark.asyncio
async def test_remote_timeout_names_the_request_and_batch_in_the_server(
    server_factory, remote: RemoteOptimizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 0.1)

    async def _hang(self: Any, *args: Any, **kwargs: Any) -> Any:
        await asyncio.Event().wait()

    monkeypatch.setattr(httpx.AsyncClient, "post", _hang)
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()

    with pytest.raises(RuntimeError) as exc_info:
        await schedule(server, "remote-halo", request_id="req-timeout")
    message = str(exc_info.value)
    assert "request=req-timeout" in message
    assert "batch=batch-1" in message
    assert "timed out after 0.1s" in message
