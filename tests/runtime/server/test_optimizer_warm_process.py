"""Local optimizers share one warm optimizer process across schedule calls."""

import asyncio
import os
from collections.abc import Generator
from typing import Any

import pytest

from lumilake import envs
from lumilake_hook import WorkerProfile
from lumilake_server.hooks.security import runtime_token_var
from lumilake_server.runtime.optimizer import OPTIMIZER_PROVIDERS
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support import optimizer_warm_process_plugin
from tests.support.runtime_server import RecordingRuntimeManager

_WARM_PLUGIN = "tests.support.optimizer_warm_process_plugin"


def _graph() -> RuntimeGraph:
    return RuntimeGraph(nodes={}, node_order=[], output_node_map={}, dsl_to_runtime={})


@pytest.fixture()
def warm_plugin(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    monkeypatch.setenv("LUMILAKE_PLUGINS", _WARM_PLUGIN)
    monkeypatch.setattr(envs, "LUMILAKE_PLUGINS", [_WARM_PLUGIN])
    snapshot = list(OPTIMIZER_PROVIDERS)
    OPTIMIZER_PROVIDERS.extend(
        optimizer_warm_process_plugin.install().optimizer_providers
    )
    yield None
    OPTIMIZER_PROVIDERS[:] = snapshot


async def _schedule(
    server: Any,
    optimizer_type: str,
    *,
    request_id: str = "req-1",
    bearer_token: str | None = None,
) -> Schedule:
    token = runtime_token_var.set(bearer_token)
    try:
        schedule: Schedule = await server._generate_schedule(
            request_id=request_id,
            batch_id="batch-1",
            optimizer_type=optimizer_type,
            runtime_graph=_graph(),
            selected_workers=["w1"],
            worker_profiles={"w1": WorkerProfile()},
            data_profile_results={},
            bearer_token=bearer_token,
        )
    finally:
        runtime_token_var.reset(token)
    return schedule


@pytest.mark.asyncio
async def test_two_local_calls_reuse_one_warm_pid(
    server_factory, warm_plugin: None
) -> None:
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()

    first = await _schedule(server, "warm-pid", request_id="req-1")
    second = await _schedule(server, "warm-pid", request_id="req-2")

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

    before = await _schedule(server, "warm-pid", request_id="req-0")
    if mode == "cancel":
        call = asyncio.create_task(
            _schedule(server, "warm-slow", request_id="req-slow")
        )
        await asyncio.sleep(0.5)
        await runtime_manager.cancel_request("req-slow")
        with pytest.raises(RequestCancelledError):
            await call
    else:
        monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 0.5)
        with pytest.raises(RuntimeError, match="timed out"):
            await _schedule(server, "warm-slow", request_id="req-slow")
        monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 60)
    after = await _schedule(server, "warm-pid", request_id="req-2")
    assert after.worker_assignment["w1"][0] != before.worker_assignment["w1"][0]


@pytest.mark.asyncio
async def test_queued_call_gets_its_full_timeout_after_the_lock(
    server_factory, warm_plugin: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()
    await _schedule(server, "warm-pid", request_id="req-warm")
    monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 0.85)

    first = asyncio.create_task(_schedule(server, "warm-delay", request_id="req-1"))
    await asyncio.sleep(0.1)
    second = asyncio.create_task(_schedule(server, "warm-delay", request_id="req-2"))

    first_result = await first
    second_result = await second
    assert first_result.worker_assignment["w1"] == second_result.worker_assignment["w1"]


@pytest.mark.asyncio
async def test_token_is_reset_between_calls(server_factory, warm_plugin: None) -> None:
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()

    first = await _schedule(server, "warm-token", request_id="req-1", bearer_token="A")
    second = await _schedule(
        server, "warm-token", request_id="req-2", bearer_token=None
    )

    assert first.worker_assignment["w1"] == ["token-A"]
    assert second.worker_assignment["w1"] == ["token-None"]


@pytest.mark.asyncio
async def test_dead_child_fails_the_call_and_next_call_starts_a_new_process(
    server_factory, warm_plugin: None
) -> None:
    server = server_factory()
    server.runtime_manager = RecordingRuntimeManager()

    before = await _schedule(server, "warm-pid", request_id="req-0")
    with pytest.raises(RuntimeError, match="died"):
        await _schedule(server, "warm-dead", request_id="req-dead")
    after = await _schedule(server, "warm-pid", request_id="req-2")
    assert after.worker_assignment["w1"][0] != before.worker_assignment["w1"][0]
