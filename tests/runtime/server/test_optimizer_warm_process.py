"""Local optimizers share one warm optimizer process across schedule calls."""

import asyncio
import os
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from typing import Any

import pytest

from lumilake import envs
from lumilake_hook import Schedule, WorkerProfile
from lumilake_server.runtime.optimizer import OPTIMIZER_PROVIDERS
from lumilake_server.runtime.optimizer.process import (
    OptimizerProcessUnavailable,
    get_optimizer_process,
)
from lumilake_server.runtime.protocol import RequestCancelledError
from tests.runtime.server.conftest import graph, schedule
from tests.support import optimizer_bulk_schedule_plugin
from tests.support.runtime_server import RecordingRuntimeManager

_WARM_PLUGIN = "tests.support.optimizer_bulk_schedule_plugin"


@pytest.fixture()
def warm_plugin(
    monkeypatch: pytest.MonkeyPatch, clean_providers: None
) -> Generator[None, None, None]:
    monkeypatch.setenv("LUMILAKE_PLUGINS", _WARM_PLUGIN)
    monkeypatch.setattr(envs, "LUMILAKE_PLUGINS", [_WARM_PLUGIN])
    OPTIMIZER_PROVIDERS.extend(
        optimizer_bulk_schedule_plugin.install().optimizer_providers
    )
    yield None


@pytest.mark.asyncio
async def test_two_local_calls_reuse_one_warm_pid(
    server_factory, warm_plugin: None
) -> None:
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()

    first = await schedule(server, "warm-pid", request_id="req-1")
    second = await schedule(server, "warm-pid", request_id="req-2")

    first_pid = first.worker_assignment["w1"][0]
    second_pid = second.worker_assignment["w1"][0]
    assert first_pid == second_pid
    assert first_pid != f"pid-{os.getpid()}"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["cancel", "timeout"])
async def test_abandoned_call_stops_the_process_and_next_call_uses_a_new_pid(
    server_factory,
    warm_plugin: None,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    server = server_factory()
    runtime_manager = RecordingRuntimeManager()
    server.runtime_manager = runtime_manager

    before = await schedule(server, "warm-pid", request_id="req-0")
    if mode == "cancel":
        call = asyncio.create_task(schedule(server, "warm-slow", request_id="req-slow"))
        await asyncio.sleep(0.5)
        await runtime_manager.cancel_request("req-slow")
        with pytest.raises(RequestCancelledError):
            await call
    else:
        monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 0.5)
        with pytest.raises(RuntimeError, match="timed out"):
            await schedule(server, "warm-slow", request_id="req-slow")
        monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 60)
    after = await schedule(server, "warm-pid", request_id="req-2")
    assert after.worker_assignment["w1"][0] != before.worker_assignment["w1"][0]


@pytest.mark.asyncio
async def test_queued_call_gets_its_full_timeout_after_the_lock(
    server_factory, warm_plugin: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()
    await schedule(server, "warm-pid", request_id="req-warm")
    monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 0.85)

    first = asyncio.create_task(schedule(server, "warm-delay", request_id="req-1"))
    await asyncio.sleep(0.1)
    second = asyncio.create_task(schedule(server, "warm-delay", request_id="req-2"))

    first_result = await first
    second_result = await second
    assert first_result.worker_assignment["w1"] == second_result.worker_assignment["w1"]


@pytest.mark.asyncio
async def test_token_is_reset_between_calls(server_factory, warm_plugin: None) -> None:
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()

    first = await schedule(server, "warm-token", request_id="req-1", bearer_token="A")
    second = await schedule(server, "warm-token", request_id="req-2", bearer_token=None)

    assert first.worker_assignment["w1"] == ["token-A"]
    assert second.worker_assignment["w1"] == ["token-None"]


@pytest.mark.asyncio
@pytest.mark.parametrize("optimizer_type", ["warm-pid", "warm-handle"])
async def test_provider_only_type_can_be_the_default_optimizer(
    server_factory,
    warm_plugin: None,
    monkeypatch: pytest.MonkeyPatch,
    optimizer_type: str,
) -> None:
    monkeypatch.setattr(envs, "LUMILAKE_DEFAULT_OPTIMIZER", optimizer_type)
    server = server_factory()

    result = await server.optimizer.generate_schedule_async(
        graph(), ["w1"], {"w1": WorkerProfile()}
    )

    worker_pid = result.worker_assignment["w1"][0]
    assert "pid-" in worker_pid
    assert not worker_pid.endswith(f"pid-{os.getpid()}")


@pytest.mark.asyncio
async def test_duck_typed_provider_handle_schedules_in_the_warm_process(
    server_factory, warm_plugin: None
) -> None:
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()

    first = await schedule(server, "warm-handle", request_id="req-1")
    second = await schedule(server, "warm-handle", request_id="req-2")

    first_pid = first.worker_assignment["w1"][0]
    assert first_pid.startswith("handle-pid-")
    assert first_pid == second.worker_assignment["w1"][0]
    assert first_pid != f"handle-pid-{os.getpid()}"


@pytest.mark.asyncio
async def test_dead_child_fails_the_call_and_next_call_starts_a_new_process(
    server_factory, warm_plugin: None
) -> None:
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()

    before = await schedule(server, "warm-pid", request_id="req-0")
    with pytest.raises(RuntimeError, match="died"):
        await schedule(server, "warm-dead", request_id="req-dead")
    after = await schedule(server, "warm-pid", request_id="req-2")
    assert after.worker_assignment["w1"][0] != before.worker_assignment["w1"][0]


def test_calls_from_two_event_loops_share_the_process(warm_plugin: None) -> None:
    process = get_optimizer_process()

    async def calls() -> list[Schedule]:
        return await asyncio.gather(
            *(
                process.generate_schedule(
                    optimizer_type="warm-pid",
                    runtime_graph=graph(),
                    worker_names=["w1"],
                    worker_profiles={"w1": WorkerProfile()},
                    timeout_s=20,
                )
                for _ in range(4)
            )
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(asyncio.run, calls()) for _ in range(2)]
        schedules = [item for future in futures for item in future.result(timeout=40)]

    assert len({item.worker_assignment["w1"][0] for item in schedules}) == 1


@pytest.mark.asyncio
async def test_stop_during_a_start_leaves_no_child(
    warm_plugin: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    process = get_optimizer_process()
    spawned: list[SpawnProcess] = []
    stopped = threading.Event()
    start = SpawnProcess.start

    def start_then_wait(child: SpawnProcess) -> None:
        start(child)
        spawned.append(child)
        stopped.wait(timeout=10)

    monkeypatch.setattr(SpawnProcess, "start", start_then_wait)
    call = asyncio.create_task(
        process.generate_schedule(
            optimizer_type="warm-pid",
            runtime_graph=graph(),
            worker_names=["w1"],
            worker_profiles={"w1": WorkerProfile()},
        )
    )
    while not spawned:
        await asyncio.sleep(0.01)
    process.stop()
    monkeypatch.setattr(Connection, "recv", _never_ready)
    stopped.set()
    with pytest.raises(OptimizerProcessUnavailable, match="stopped while starting"):
        await call
    assert not spawned[0].is_alive()


def _never_ready(_conn: Connection) -> Any:
    raise AssertionError("a stopped start must not wait for the child")
