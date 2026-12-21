"""A remote optimizer runs in-process; other optimizers keep their subprocess."""

import asyncio
from typing import Any

import pytest

from lumilake_hook import WorkerProfile
from lumilake_server.runtime import server as server_module
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.optimizer.remote import RemoteOptimizer
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support.runtime_server import RecordingRuntimeManager

_SCHEDULE = Schedule(worker_assignment={"w1": ["n1"]})


def _graph() -> RuntimeGraph:
    return RuntimeGraph(nodes={}, node_order=[], output_node_map={}, dsl_to_runtime={})


async def _schedule(server: Any, optimizer_type: str) -> Schedule:
    schedule: Schedule = await server._generate_schedule(
        request_id="req-1",
        batch_id="batch-1",
        optimizer_type=optimizer_type,
        runtime_graph=_graph(),
        selected_workers=["w1"],
        worker_profiles={"w1": WorkerProfile()},
        data_profile_results={},
    )
    return schedule


@pytest.fixture()
def remote(monkeypatch: pytest.MonkeyPatch) -> RemoteOptimizer:
    optimizer = RemoteOptimizer(
        base_url="http://127.0.0.1:9", optimizer_type="halo-greedy"
    )
    monkeypatch.setattr(server_module, "create_optimizer", lambda **kwargs: optimizer)
    return optimizer


async def _no_subprocess(**kwargs: Any) -> Schedule:
    raise AssertionError("a remote optimizer must not start a subprocess")


@pytest.mark.asyncio
async def test_remote_optimizer_runs_in_process(
    server_factory, remote: RemoteOptimizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _answer(*args: Any) -> Schedule:
        return _SCHEDULE

    monkeypatch.setattr(remote, "generate_schedule_async", _answer)
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()
    monkeypatch.setattr(server, "_generate_schedule_in_subprocess", _no_subprocess)

    assert await _schedule(server, "remote-halo") == _SCHEDULE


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

    call = asyncio.create_task(_schedule(server, "remote-halo"))
    await started.wait()
    await runtime_manager.cancel_request("req-1")

    with pytest.raises(RequestCancelledError):
        await call
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_a_built_in_optimizer_still_runs_in_a_subprocess(
    server_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _subprocess(**kwargs: Any) -> Schedule:
        return _SCHEDULE

    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()
    monkeypatch.setattr(server, "_generate_schedule_in_subprocess", _subprocess)

    assert await _schedule(server, "halo") == _SCHEDULE
