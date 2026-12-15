"""Fused python chains through process_request: progress, attribution, chain map."""

import json
from types import SimpleNamespace
from typing import Any

import pytest

from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.runtime.runtime_manager.conftest import python_result, serve
from tests.support.data_specs import runtime_op


def _step(node_id: str, *, reads: str | None = None) -> Any:
    data = {
        "code": "def f(x):\n    return x\n",
        "fn_name": "f",
        "plan": [] if reads is None else [{"kind": "stage", "node": reads}],
        "timeout_s": 600,
        "timeout_omitted": True,
    }
    return runtime_op(
        node_id,
        "python",
        "python",
        "",
        data,
        {},
        {},
        dependencies=() if reads is None else (reads,),
    )


def _request_info(*, fuse: bool = True) -> tuple[RequestInfo, list[str]]:
    nodes = {
        "A": _step("A"),
        "B": _step("B", reads="A"),
        "C": _step("C"),
    }
    graph = RuntimeGraph(
        nodes=nodes,
        node_order=["A", "B", "C"],
        output_node_map={"B": "chain_out", "C": "plain_out"},
        dsl_to_runtime={},
    )
    info = RequestInfo(
        request_id="req-fuse",
        runtime_graphs={"g": graph},
        data_profile_graphs={},
        member_request_ids={"req-1", "req-2"},
        task_owner_members={
            "A": {"req-1"},
            "B": {"req-2"},
            "C": {"req-2"},
        },
        fuse_python_steps=fuse,
    )
    info.batch_id = "batch-1"
    info.runtime_graph = graph
    info.data_profile_graph = RuntimeGraph(
        nodes={}, node_order=[], output_node_map={}, dsl_to_runtime={}
    )
    return info, ["A", "B", "C"]


def _install_fm(
    monkeypatch: pytest.MonkeyPatch,
    statuses: dict[str, str],
    nodes: dict[str, str],
    errors: dict[str, str | None] | None = None,
    cancelled_on_poll: bool = False,
) -> tuple[FlowmeshRuntimeManager, SimpleNamespace]:
    manager = FlowmeshRuntimeManager()
    state = SimpleNamespace(submitted=[])

    class _Workflows:
        async def submit(self, task_yaml: str) -> Any:
            state.submitted.append(task_yaml)
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id=tid) for tid in statuses],
                workflow_id="wf-1",
            )

        async def cancel(self, workflow_id: str) -> None:
            state.cancelled = workflow_id

    class _Results:
        async def retrieve(self, task_id: str) -> Any:
            return python_result({"items": [{"output": task_id}]})

    class _Fm:
        def __init__(self) -> None:
            self.workflows = _Workflows()
            self.results = _Results()

    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: _Fm()))
    serve(monkeypatch, statuses, nodes, errors)
    if cancelled_on_poll:
        original = FlowmeshRuntimeManager.fetch_workflow_task_statuses

        async def _poll(
            self: FlowmeshRuntimeManager,
            workflow_id: str,
            fields: list[str] | None = None,
            cursor: str | None = None,
        ) -> Any:
            if fields is None:
                self._cancelled_requests.add("req-fuse")
            return await original(self, workflow_id, fields=fields, cursor=cursor)

        monkeypatch.setattr(
            FlowmeshRuntimeManager, "fetch_workflow_task_statuses", _poll
        )
    return manager, state


def _schedule() -> Schedule:
    return Schedule(worker_assignment={"worker-1": ["A", "B", "C"]})


@pytest.mark.asyncio
async def test_fused_dispatch_reports_physical_progress_owners_and_chain_map(
    monkeypatch: pytest.MonkeyPatch, job_storage: Any
) -> None:
    info, _ = _request_info()
    manager, _ = _install_fm(
        monkeypatch,
        {"t-chain": "DONE", "t-c": "DONE"},
        {"t-chain": "B", "t-c": "C"},
    )

    await manager.process_request(info, _schedule(), ["worker-1"])

    chain_map = json.loads(
        job_storage.get_artifact("req-fuse", "runtime/batch-1/python-chain-map.json")[0]
    )
    assert chain_map == {"A": "B"}
    assert manager._request_task_ids[("req-1", "wf-1")] == ["t-chain"]
    assert sorted(manager._request_task_ids[("req-2", "wf-1")]) == ["t-c", "t-chain"]

    status = await manager.get_request_status("req-fuse")
    assert status is not None and status.batch_progress is not None
    overall = status.batch_progress.overall_progress
    assert overall.physical_total_nodes == 2
    assert overall.physical_completed_nodes == 2
    (chain,) = status.batch_progress.chains
    assert chain.members == ["A", "B"]
    assert chain.status == "DONE"
    assert chain.member_reached == "B"


@pytest.mark.asyncio
async def test_failed_chain_names_the_member_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info, _ = _request_info()
    manager, _ = _install_fm(
        monkeypatch,
        {"t-chain": "FAILED", "t-c": "DONE"},
        {"t-chain": "B", "t-c": "C"},
        {"t-chain": "python task failed: chain member A failed: ValueError: boom"},
    )

    with pytest.raises(RuntimeError, match="chain member A failed"):
        await manager.process_request(info, _schedule(), ["worker-1"])

    status = await manager.get_request_status("req-fuse")
    assert status is not None and status.batch_progress is not None
    (chain,) = status.batch_progress.chains
    assert chain.status == "FAILED"
    assert chain.member_reached == "A"
    assert chain.members == ["A", "B"]


@pytest.mark.asyncio
async def test_cancelled_fused_chain_stays_pending_in_grouped_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info, _ = _request_info()
    manager, _ = _install_fm(
        monkeypatch,
        {"t-chain": "PENDING", "t-c": "PENDING"},
        {"t-chain": "B", "t-c": "C"},
        cancelled_on_poll=True,
    )

    with pytest.raises(RequestCancelledError):
        await manager.process_request(info, _schedule(), ["worker-1"])

    status = await manager.get_request_status("req-fuse")
    assert status is not None and status.batch_progress is not None
    overall = status.batch_progress.overall_progress
    assert overall.physical_total_nodes == 2
    assert overall.physical_completed_nodes == 0
    (chain,) = status.batch_progress.chains
    assert chain.status == "PENDING"
    assert chain.member_reached is None


@pytest.mark.asyncio
async def test_unfused_dispatch_keeps_one_task_per_node(
    monkeypatch: pytest.MonkeyPatch, job_storage: Any
) -> None:
    info, _ = _request_info(fuse=False)
    manager, state = _install_fm(
        monkeypatch,
        {"t-a": "DONE", "t-b": "DONE", "t-c": "DONE"},
        {"t-a": "A", "t-b": "B", "t-c": "C"},
    )

    await manager.process_request(info, _schedule(), ["worker-1"])

    spec = state.submitted[0]
    assert spec.count("taskType: python") == 3
    assert manager._chain_map[("req-fuse", "batch-1")] == {}
    status = await manager.get_request_status("req-fuse")
    assert status is not None and status.batch_progress is not None
    assert status.batch_progress.chains == []
    assert status.batch_progress.overall_progress.physical_total_nodes == 3
