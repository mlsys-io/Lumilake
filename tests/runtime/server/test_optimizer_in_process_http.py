"""In-process asynchronous HTTP scheduling for the built-in remote optimizer."""

import asyncio
import os
import threading
import time
from typing import Any, cast

import pytest

from lumilake import envs
from lumilake_hook import WorkerProfile
from lumilake_server.hooks import OPTIMIZER_PROVIDERS, register
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support.data_specs import runtime_op
from tests.support.fake_optimizer_server import FakeOptimizerServer
from tests.support.optimizer_remote_plugin import (
    PLUGIN_OPTIMIZER_TYPE,
    REMOTE_OPTIMIZER_TYPE,
)
from tests.support.optimizer_remote_plugin import install as install_plugin
from tests.support.runtime_server import RecordingRuntimeManager

_PLUGIN = "tests.support.optimizer_remote_plugin"

pytestmark = pytest.mark.usefixtures("clean_providers")


def _graph() -> RuntimeGraph:
    op = runtime_op(
        node_id="n1",
        task_type="inference",
        backend="vllm",
        model="gpt2",
        data_spec={},
        model_spec={},
        inference_spec={},
        dependencies=(),
    )
    return RuntimeGraph(
        nodes={"n1": op},
        node_order=["n1"],
        output_node_map={"n1": "out"},
        dsl_to_runtime={},
    )


@pytest.fixture()
def optimizer_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LUMILAKE_PLUGINS", _PLUGIN)
    monkeypatch.setattr(envs, "LUMILAKE_PLUGINS", [_PLUGIN])
    OPTIMIZER_PROVIDERS.clear()
    register(install_plugin())


@pytest.mark.asyncio
async def test_remote_optimizer_uses_in_process_http(
    server_factory, optimizer_plugin: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _answer(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, Any]:
        return 200, {"worker_assignment": {body["worker_names"][0]: ["n1"]}}

    fake = FakeOptimizerServer(_answer)
    monkeypatch.setenv("FAKE_REMOTE_OPTIMIZER_URL", fake.base_url)
    monkeypatch.setattr(envs, "LUMILAKE_DISABLE_DATA_PROFILE", True)
    server = server_factory()
    runtime_manager = RecordingRuntimeManager()
    server.runtime_manager = cast(Any, runtime_manager)
    try:
        schedule = await server._generate_schedule(
            request_id="req-ok",
            batch_id="batch-ok",
            optimizer_type=REMOTE_OPTIMIZER_TYPE,
            runtime_graph=_graph(),
            selected_workers=["w1"],
            worker_profiles={"w1": WorkerProfile()},
            data_profile_results={},
            bearer_token="tok-ok",
        )
    finally:
        fake.close()

    assert schedule == Schedule(worker_assignment={"w1": ["n1"]})
    assert fake.requests[0]["headers"]["authorization"] == "Bearer tok-ok"
    assert fake.requests[0]["body"]["optimizer_type"] == "halo-greedy"


@pytest.mark.asyncio
async def test_remote_optimizer_invalid_answer_raises(
    server_factory, optimizer_plugin: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOptimizerServer(lambda body, headers: (200, {"wrong": []}))
    monkeypatch.setenv("FAKE_REMOTE_OPTIMIZER_URL", fake.base_url)
    server = server_factory()
    server.runtime_manager = cast(Any, RecordingRuntimeManager())
    try:
        with pytest.raises(RuntimeError, match="Remote optimizer failed"):
            await server._generate_schedule(
                request_id="req-bad",
                batch_id="batch-bad",
                optimizer_type=REMOTE_OPTIMIZER_TYPE,
                runtime_graph=_graph(),
                selected_workers=["w1"],
                worker_profiles={"w1": WorkerProfile()},
                data_profile_results={},
            )
    finally:
        fake.close()


@pytest.mark.asyncio
async def test_remote_optimizer_timeout_cancels_request(
    server_factory, optimizer_plugin: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()

    def _slow(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, Any]:
        started.set()
        time.sleep(2.0)
        return 200, {"worker_assignment": {"w1": ["n1"]}}

    fake = FakeOptimizerServer(_slow)
    monkeypatch.setenv("FAKE_REMOTE_OPTIMIZER_URL", fake.base_url)
    monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 0.1)
    server = server_factory()
    server.runtime_manager = cast(Any, RecordingRuntimeManager())
    try:
        with pytest.raises(RuntimeError, match="timed out"):
            await server._generate_schedule(
                request_id="req-timeout",
                batch_id="batch-timeout",
                optimizer_type=REMOTE_OPTIMIZER_TYPE,
                runtime_graph=_graph(),
                selected_workers=["w1"],
                worker_profiles={"w1": WorkerProfile()},
                data_profile_results={},
            )
        assert started.is_set()
    finally:
        fake.close()


@pytest.mark.asyncio
async def test_remote_optimizer_request_cancellation_stops_wait(
    server_factory, optimizer_plugin: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()

    def _slow(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, Any]:
        started.set()
        time.sleep(2.0)
        return 200, {"worker_assignment": {"w1": ["n1"]}}

    fake = FakeOptimizerServer(_slow)
    monkeypatch.setenv("FAKE_REMOTE_OPTIMIZER_URL", fake.base_url)
    server = server_factory()
    runtime_manager = RecordingRuntimeManager()
    server.runtime_manager = cast(Any, runtime_manager)
    try:
        task = asyncio.create_task(
            server._generate_schedule(
                request_id="req-cancel",
                batch_id="batch-cancel",
                optimizer_type=REMOTE_OPTIMIZER_TYPE,
                runtime_graph=_graph(),
                selected_workers=["w1"],
                worker_profiles={"w1": WorkerProfile()},
                data_profile_results={},
            )
        )
        await asyncio.to_thread(started.wait, 2.0)
        await runtime_manager.cancel_request("req-cancel")
        with pytest.raises(RequestCancelledError):
            await task
    finally:
        fake.close()


@pytest.mark.asyncio
async def test_two_remote_requests_with_different_credentials_run_at_once(
    server_factory, optimizer_plugin: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    barrier = threading.Barrier(2)
    seen: dict[str, str] = {}
    lock = threading.Lock()

    def _wait_for_both(
        body: dict[str, Any], headers: dict[str, str]
    ) -> tuple[int, Any]:
        barrier.wait(timeout=2.0)
        auth = headers.get("authorization", "")
        with lock:
            seen[body["worker_names"][0]] = auth
        return 200, {"worker_assignment": {body["worker_names"][0]: ["n1"]}}

    fake = FakeOptimizerServer(_wait_for_both)
    monkeypatch.setenv("FAKE_REMOTE_OPTIMIZER_URL", fake.base_url)
    server = server_factory()
    server.runtime_manager = cast(Any, RecordingRuntimeManager())
    try:
        first = asyncio.create_task(
            server._generate_schedule(
                request_id="req-a",
                batch_id="batch-a",
                optimizer_type=REMOTE_OPTIMIZER_TYPE,
                runtime_graph=_graph(),
                selected_workers=["wa"],
                worker_profiles={"wa": WorkerProfile()},
                data_profile_results={},
                bearer_token="token-a",
            )
        )
        second = asyncio.create_task(
            server._generate_schedule(
                request_id="req-b",
                batch_id="batch-b",
                optimizer_type=REMOTE_OPTIMIZER_TYPE,
                runtime_graph=_graph(),
                selected_workers=["wb"],
                worker_profiles={"wb": WorkerProfile()},
                data_profile_results={},
                bearer_token="token-b",
            )
        )
        results = await asyncio.gather(first, second)
    finally:
        fake.close()

    assert [r.worker_assignment for r in results] == [
        {"wa": ["n1"]},
        {"wb": ["n1"]},
    ]
    assert seen == {"wa": "Bearer token-a", "wb": "Bearer token-b"}


@pytest.mark.asyncio
async def test_plugin_optimizer_still_runs_in_subprocess(
    server_factory, optimizer_plugin: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(envs, "LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS", 30)

    async def _unexpected_in_process(*args: Any, **kwargs: Any) -> Schedule:
        raise AssertionError("plugin optimizer must not use the in-process path")

    server = server_factory()
    server.runtime_manager = cast(Any, RecordingRuntimeManager())
    monkeypatch.setattr(server, "_generate_schedule_remote", _unexpected_in_process)

    schedule = await server._generate_schedule(
        request_id="req-plugin",
        batch_id="batch-plugin",
        optimizer_type=PLUGIN_OPTIMIZER_TYPE,
        runtime_graph=_graph(),
        selected_workers=["w1"],
        worker_profiles={"w1": WorkerProfile()},
        data_profile_results={},
    )

    child_pid = int(schedule.worker_assignment["w1"][0].removeprefix("pid-"))
    assert child_pid != os.getpid()
