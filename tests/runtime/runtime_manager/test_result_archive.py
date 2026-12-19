"""Saving a poll's finished task responses with bounded concurrency."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from lumilake_server.common import ApiConfig, GenerationConfig
from lumilake_server.graphs import Graph
from lumilake_server.ops import OpMessage, as_output, input_placeholder, llm_chat
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
from lumilake_server.runtime.runtime_manager import (
    _RESULT_ARCHIVE_CONCURRENCY,
    FlowmeshRuntimeManager,
)
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.runtime.runtime_manager.conftest import API_URL, api_result, serve
from tests.support.lumid_envs import set_runtime_token


def _reply_result(text: str) -> Any:
    return api_result(
        items=[
            {
                "index": 0,
                "url": API_URL,
                "status_code": 200,
                "json": {"choices": [{"message": {"content": text}}]},
                "text": text,
                "prompt": "p",
            }
        ]
    )


def _request_info(request_id: str) -> RequestInfo:
    runtime_graph = RuntimeGraph(nodes={}, node_order=[], output_node_map={})
    request_info = RequestInfo(
        request_id=request_id,
        runtime_graphs={"g": runtime_graph},
        data_profile_graphs={},
    )
    request_info.batch_id = "batch-1"
    request_info.runtime_graph = runtime_graph
    request_info.data_profile_graph = runtime_graph
    return request_info


def _install_fm(
    monkeypatch: pytest.MonkeyPatch,
    retrieve: Any,
    task_ids: list[str],
) -> None:
    class _FakeWorkflows:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id=tid) for tid in task_ids],
                workflow_id="wf-1",
            )

        async def cancel(self, workflow_id: str) -> None:
            return None

    class _FakeResults:
        async def retrieve(self, task_id: str) -> Any:
            return await retrieve(task_id)

    class _FakeFm:
        def __init__(self) -> None:
            self.workflows = _FakeWorkflows()
            self.results = _FakeResults()

    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: _FakeFm()))


def _archived(storage: InMemoryJobStorage, request_id: str, tid: str) -> Any:
    data, _ = storage.get_artifact(
        request_id, f"runtime/batch-1/per-task-response/{tid}.json"
    )
    return json.loads(data)


@pytest.mark.asyncio
async def test_a_poll_archives_finished_results_with_a_bounded_number_of_workers(
    monkeypatch: pytest.MonkeyPatch,
    flowmesh_manager: FlowmeshRuntimeManager,
    job_storage: InMemoryJobStorage,
) -> None:
    node_ids = [f"node-{i}" for i in range(10)]
    pending = [(f"task-{i}", node_ids[i]) for i in range(10)]
    in_flight = 0
    peak = 0

    async def retrieve(tid: str) -> Any:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return _reply_result(f"reply-{tid}")

    _install_fm(monkeypatch, retrieve, [tid for tid, _ in pending])
    downloaded: set[str] = set()

    await flowmesh_manager._archive_task_responses(
        _request_info("req-bound"), pending, downloaded
    )

    assert peak == _RESULT_ARCHIVE_CONCURRENCY
    assert downloaded == {tid for tid, _ in pending}
    for tid, _ in pending:
        assert _archived(job_storage, "req-bound", tid)["items"][0]["text"] == (
            f"reply-{tid}"
        )


@pytest.mark.asyncio
async def test_first_failure_in_task_order_is_raised_and_the_rest_stop(
    monkeypatch: pytest.MonkeyPatch,
    flowmesh_manager: FlowmeshRuntimeManager,
    job_storage: InMemoryJobStorage,
) -> None:
    node_ids = [f"node-{i}" for i in range(8)]
    pending = [(f"task-{i}", node_ids[i]) for i in range(8)]
    failure_seen = asyncio.Event()
    cancelled: list[str] = []
    started: list[str] = []

    async def retrieve(tid: str) -> Any:
        started.append(tid)
        if tid == "task-0":
            await failure_seen.wait()
            await asyncio.sleep(0.05)
            raise RuntimeError("task-0 failed")
        if tid == "task-1":
            failure_seen.set()
            await asyncio.sleep(0.01)
            raise RuntimeError("task-1 failed")
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(tid)
            raise
        return _reply_result(tid)

    _install_fm(monkeypatch, retrieve, [tid for tid, _ in pending])
    downloaded: set[str] = set()

    with pytest.raises(RuntimeError, match="task-0 failed"):
        await flowmesh_manager._archive_task_responses(
            _request_info("req-fail"), pending, downloaded
        )

    assert {"task-2", "task-3"} <= set(cancelled)
    for tid, _ in pending[2:]:
        assert tid not in started or tid in cancelled
    for tid in ("task-0", "task-1", "task-2", "task-7"):
        with pytest.raises(KeyError):
            _archived(job_storage, "req-fail", tid)


@pytest.mark.asyncio
async def test_a_wrong_result_fails_the_batch(
    monkeypatch: pytest.MonkeyPatch,
    flowmesh_manager: FlowmeshRuntimeManager,
    job_storage: InMemoryJobStorage,
) -> None:
    node_ids = ["node-0", "node-1"]
    pending = [("task-0", node_ids[0]), ("task-1", node_ids[1])]

    async def retrieve(tid: str) -> Any:
        return _reply_result(tid)

    _install_fm(monkeypatch, retrieve, [tid for tid, _ in pending])

    def reject_rows_one(
        self: FlowmeshRuntimeManager,
        runtime_graph: RuntimeGraph,
        node_id: str,
        result: Any,
    ) -> None:
        if node_id == "node-1":
            raise RuntimeError("rows: one violation")

    monkeypatch.setattr(FlowmeshRuntimeManager, "_assert_rows_one", reject_rows_one)
    downloaded: set[str] = set()

    with pytest.raises(RuntimeError, match="rows: one violation"):
        await flowmesh_manager._archive_task_responses(
            _request_info("req-check"), pending, downloaded
        )

    assert _archived(job_storage, "req-check", "task-0")["items"][0]["text"] == "task-0"


def _multi_output_request(count: int) -> tuple[RequestInfo, list[str]]:
    stock = input_placeholder("Stock")
    outputs = []
    for i in range(count):
        llm = llm_chat(
            [OpMessage(role="user", content=stock)],
            config=GenerationConfig(
                model="meta-llama/Llama-3.1-8B-Instruct", api=ApiConfig()
            ),
        )
        outputs.append(as_output(f"reply{i}", llm))
    compiled = Graph.from_ops(outputs).compile(Stock=["NVDA"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    node_ids = list(runtime_graph.node_order)
    request_info = RequestInfo(
        request_id="req-order",
        runtime_graphs={"g": runtime_graph},
        data_profile_graphs={},
    )
    request_info.batch_id = "batch-1"
    request_info.runtime_graph = runtime_graph
    request_info.data_profile_graph = RuntimeGraph(
        nodes={}, node_order=[], output_node_map={}
    )
    return request_info, node_ids


@pytest.mark.asyncio
async def test_outputs_keep_graph_order_when_archives_finish_out_of_order(
    monkeypatch: pytest.MonkeyPatch,
    flowmesh_manager: FlowmeshRuntimeManager,
) -> None:
    set_runtime_token(monkeypatch)
    request_info, node_ids = _multi_output_request(5)
    task_ids = [f"task-{i}" for i in range(len(node_ids))]
    node_by_task = dict(zip(task_ids, node_ids))

    async def retrieve(tid: str) -> Any:
        index = int(tid.split("-")[1])
        await asyncio.sleep(0.05 * (len(task_ids) - index))
        return _reply_result(f"reply-{node_by_task[tid]}")

    _install_fm(monkeypatch, retrieve, task_ids)
    serve(monkeypatch, dict.fromkeys(task_ids, "DONE"), node_by_task)

    result = await flowmesh_manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": node_ids}),
        worker_ids=["worker-1"],
    )

    assert list(result["flat_outputs"]) == node_ids
    for node_id in node_ids:
        assert result["flat_outputs"][node_id] == [f"reply-{node_id}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_at", [_RESULT_ARCHIVE_CONCURRENCY, 8])
async def test_process_request_raises_cancelled_when_cancelled_during_archive(
    monkeypatch: pytest.MonkeyPatch,
    flowmesh_manager: FlowmeshRuntimeManager,
    job_storage: InMemoryJobStorage,
    cancel_at: int,
) -> None:
    set_runtime_token(monkeypatch)
    request_info, node_ids = _multi_output_request(8)
    task_ids = [f"task-{i}" for i in range(len(node_ids))]
    node_by_task = dict(zip(task_ids, node_ids))
    gate = asyncio.Event()
    started: list[str] = []

    async def retrieve(tid: str) -> Any:
        started.append(tid)
        if cancel_at == _RESULT_ARCHIVE_CONCURRENCY:
            if len(started) == cancel_at:
                flowmesh_manager._cancelled_requests.add("req-order")
                gate.set()
            await gate.wait()
        elif len(started) == cancel_at:
            flowmesh_manager._cancelled_requests.add("req-order")
        return _reply_result(f"reply-{node_by_task[tid]}")

    _install_fm(monkeypatch, retrieve, task_ids)
    serve(monkeypatch, dict.fromkeys(task_ids, "DONE"), node_by_task)

    with pytest.raises(RequestCancelledError):
        await flowmesh_manager.process_request(
            request_info,
            Schedule(worker_assignment={"worker-1": node_ids}),
            worker_ids=["worker-1"],
        )

    assert started == task_ids[:cancel_at]
    for tid in started:
        _archived(job_storage, "req-order", tid)
    for tid in task_ids[cancel_at:]:
        with pytest.raises(KeyError):
            _archived(job_storage, "req-order", tid)
