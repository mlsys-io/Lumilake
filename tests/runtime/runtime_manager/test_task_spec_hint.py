import pytest

from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_ops import RuntimeOp
from tests.support.data_specs import python_op, runtime_op


def _op(node_id: str, task_type: str = "api") -> RuntimeOp:
    return runtime_op(node_id, task_type, task_type, "", {}, {}, {})


@pytest.mark.asyncio
async def test_build_task_spec_pins_planned_gpu_nodes_and_offers_cpu_pool(
    flowmesh_manager,
) -> None:
    nodes = {name: _op(name) for name in ("c0", "c1", "c2")}
    nodes["n1"] = _op("n1", "inference")
    nodes["omni"] = _op("omni", "omni_text2image")
    graph = RuntimeGraph(
        nodes=nodes, node_order=list(nodes), output_node_map={}, dsl_to_runtime={}
    )
    schedule = Schedule(
        worker_assignment={
            "cpu-0": ["c0", "c2"],
            "cpu-1": ["c1"],
            "gpu-0": ["n1", "omni"],
            "gpu-1": [],
        }
    )
    request_info = RequestInfo("r", {}, {}, gpu_worker_ids={"gpu-0", "gpu-1"})

    spec, _, _ = await flowmesh_manager._build_task_spec(
        request_info=request_info,
        runtime_graph=graph,
        schedule=schedule,
    )
    annotations = (spec.get("metadata") or {}).get("annotations") or {}
    assert isinstance(annotations, dict)
    assert "source" not in annotations
    assert "request_id" not in annotations
    assert "trace_id" not in annotations
    assert "user_id" not in annotations
    schedule_hint = annotations.get("schedule_hint")
    assert isinstance(schedule_hint, dict)
    assert "node_schedule_in_epoch_order" not in schedule_hint
    assert schedule_hint["node_execution_order"] == ["c0", "c1", "n1", "c2", "omni"]
    assert schedule_hint["selected_worker"]["selected"] == {
        **dict.fromkeys(("c0", "c1", "c2"), ["cpu-0", "cpu-1"]),
        "n1": ["gpu-0"],
        "omni": ["gpu-0"],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("g, f", [({"a", "b"}, False), (set(), True), ({"b"}, False)])
async def test_build_task_spec_keeps_separate_placements_unfused(
    flowmesh_manager, g, f
) -> None:
    nodes = {"A": python_op("A"), "B": python_op("B", "A")}
    graph = RuntimeGraph(nodes=nodes, node_order=["A", "B"])
    info = RequestInfo("r", {"g": graph}, {}, gpu_worker_ids=g, fuse_python_steps=True)
    spec, _, _ = await flowmesh_manager._build_task_spec(
        info, graph, Schedule(worker_assignment={"a": ["A"], "b": ["B"]})
    )
    exp = (["B"], {"B": ["a", "b"]}) if f else (["A", "B"], {"A": ["a"], "B": ["b"]})
    hint = spec["metadata"]["annotations"]["schedule_hint"]
    assert [n["name"] for n in spec["spec"]["graph"]["nodes"]] == exp[0]
    assert info.python_chain_map == ({"A": "B"} if f else {})
    assert (hint["node_execution_order"], hint["selected_worker"]["selected"]) == exp


@pytest.mark.asyncio
async def test_build_task_spec_plans_batches_with_fused_chains(
    flowmesh_manager,
) -> None:
    nodes = {
        "a0": python_op("a0"),
        "b0": python_op("b0", "a0"),
        "a1": python_op("a1"),
        "b1": python_op("b1", "a1"),
    }
    graph = RuntimeGraph(nodes=nodes, node_order=list(nodes))
    info = RequestInfo(
        "r",
        {"g": graph},
        {},
        fuse_python_steps=True,
        batch_python_steps=True,
        structural_groups=[("b0", "b1")],
    )
    schedule = Schedule(
        worker_assignment={"w0": ["a0", "b0", "a1", "b1"]},
    )
    spec, _, _ = await flowmesh_manager._build_task_spec(info, graph, schedule)
    assert info.python_chain_map == {"a0": "b0", "a1": "b1"}
    assert info.python_batch_plan is not None
    assert [b.units for b in info.python_batch_plan.batches] == [
        (("a0", "b0"), ("a1", "b1"))
    ]
    assert {n["name"] for n in spec["spec"]["graph"]["nodes"]} == {"b0", "b1"}
