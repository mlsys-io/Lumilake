import json
from types import SimpleNamespace as NS

import pytest

import lumilake_server.runtime.runtime_manager as rm
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.runtime.runtime_manager.conftest import python_result, serve
from tests.support.data_specs import python_op

SCHEDULE = Schedule(worker_assignment={"worker-1": ["A", "B", "C"]})
EMPTY = RuntimeGraph(nodes={}, node_order=[], output_node_map={}, dsl_to_runtime={})


def _info(fuse=True):
    graph = RuntimeGraph(
        nodes={"A": python_op("A"), "B": python_op("B", "A"), "C": python_op("C")},
        node_order=["A", "B", "C"],
        output_node_map={"B": "b", "C": "c"},
        dsl_to_runtime={},
    )
    info = RequestInfo(
        request_id="req-fuse",
        runtime_graphs={"g": graph},
        data_profile_graphs={},
        member_request_ids={"req-1", "req-2"},
        task_owner_members={"A": {"req-1"}, "B": {"req-2"}, "C": {"req-2"}},
        fuse_python_steps=fuse,
    )
    info.batch_id, info.runtime_graph, info.data_profile_graph = "batch-1", graph, EMPTY
    return info


def _install(monkeypatch, statuses, nodes, errors=None, cancel=False):
    manager, submitted, cancelled = FlowmeshRuntimeManager(), [], []
    tasks = [NS(task_id=t) for t in statuses]

    async def submit(yaml):
        submitted.append(yaml)
        return NS(tasks=tasks, workflow_id="wf-1")

    async def retrieve(tid):
        return python_result({"items": [{"output": tid}]})

    async def cancel_wf(wf):
        cancelled.append(wf)

    fm = NS(
        workflows=NS(submit=submit, cancel=cancel_wf), results=NS(retrieve=retrieve)
    )
    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: fm))
    monkeypatch.setattr(rm, "flowmesh_for_server", lambda: fm)
    serve(monkeypatch, statuses, nodes, errors)
    if cancel:
        orig = FlowmeshRuntimeManager.fetch_workflow_task_statuses

        async def _poll(self, wf, fields=None, cursor=None):
            if fields is not None and not manager._cancelled_requests:
                await manager.cancel_request("req-fuse")
            return await orig(self, wf, fields=fields, cursor=cursor)

        monkeypatch.setattr(
            FlowmeshRuntimeManager, "fetch_workflow_task_statuses", _poll
        )
    manager.cancel_calls = cancelled
    return manager, submitted


def _chains(s):
    return [(c.members, c.status, c.member_reached) for c in s.batch_progress.chains]


def _physical(status):
    o = status.batch_progress.overall_progress
    return (o.physical_total_nodes, o.physical_completed_nodes)


@pytest.mark.asyncio
async def test_fused_dispatch_progress_owners_status_and_chain_map(
    monkeypatch: pytest.MonkeyPatch, job_storage
) -> None:
    manager, submitted = _install(
        monkeypatch, {"t-chain": "DONE", "t-c": "DONE"}, {"t-chain": "B", "t-c": "C"}
    )
    await manager.process_request(_info(), SCHEDULE, ["worker-1"])
    assert "timeoutSeconds: 1200" in submitted[0]
    uri = "runtime/batch-1/python-chain-map.json"
    assert json.loads(job_storage.get_artifact("req-fuse", uri)[0]) == {"A": "B"}
    assert manager._request_task_ids[("req-1", "wf-1")] == ["t-chain"]
    assert sorted(manager._request_task_ids[("req-2", "wf-1")]) == ["t-c", "t-chain"]
    status = await manager.get_request_status("req-fuse")
    assert _physical(status) == (2, 2)
    assert _chains(status) == [(["A", "B"], "DONE", "B")]


@pytest.mark.asyncio
async def test_failed_and_cancelled_chains_report_grouped_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, _ = _install(
        monkeypatch,
        {"t-chain": "FAILED", "t-c": "DONE"},
        {"t-chain": "B", "t-c": "C"},
        {"t-chain": "python task failed: chain member A failed: ValueError: boom"},
    )
    with pytest.raises(RuntimeError, match="chain member A failed"):
        await manager.process_request(_info(), SCHEDULE, ["worker-1"])
    assert _chains(await manager.get_request_status("req-fuse")) == [
        (["A", "B"], "FAILED", "A")
    ]
    manager._execution_task_errors["t-chain"] = (
        "python task failed: RuntimeError: chain member A failed"
    )
    assert manager._chain_failed_member("t-chain", ["B"]) is None
    for cancel in (True, False):
        for chain_output in (True, False):
            manager, _ = _install(
                monkeypatch,
                {"t-chain": "CANCELLED", "t-c": "PENDING"},
                {"t-chain": "B", "t-c": "C"},
                cancel=cancel,
            )
            info = _info()
            if not chain_output:
                g = info.runtime_graph.model_copy(
                    update={"output_node_map": {"C": "c"}}
                )
                info.runtime_graph, info.runtime_graphs = g, {"g": g}
            with pytest.raises(RequestCancelledError):
                await manager.process_request(info, SCHEDULE, ["worker-1"])
            assert bool(manager._cancelled_requests) == cancel


@pytest.mark.asyncio
async def test_unfused_dispatch_keeps_one_task_per_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, submitted = _install(
        monkeypatch,
        {"t-a": "DONE", "t-b": "DONE", "t-c": "DONE"},
        {"t-a": "A", "t-b": "B", "t-c": "C"},
    )
    info = _info(fuse=False)
    info.task_owner_members = {"A": {"req-1"}, "B": {"req-1"}, "C": {"req-2"}}
    await manager.process_request(info, SCHEDULE, ["worker-1"])
    assert submitted[0].count("taskType: python") == 3
    assert manager._chain_map[("req-fuse", "batch-1")] == {}
    assert _chains(await manager.get_request_status("req-fuse")) == []
    assert sorted(manager._task_node_map[("req-fuse", "batch-1")].values()) == [
        "A",
        "B",
        "C",
    ]
