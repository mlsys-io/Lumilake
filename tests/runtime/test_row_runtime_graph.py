"""RuntimeGraph carries row-repeat plans across serialization, prefix and merge."""

import pytest

from lumilake_server.data_specs import ColumnPlanEntry, PlanKind, PythonData, PythonMode
from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.row_execution import (
    RowRepeatGuardError,
    require_row_execution,
    row_repeat_plans,
)
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan, plan_from_repeat
from lumilake_server.runtime.runtime_graph import RuntimeGraph, merge_runtime_graphs
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.runtime.runtime_ops import RuntimeOp

_FUNCTIONS = {
    "decide": "def decide(items):\n    return items[0]",
}


def _plan(plan_id: str = "repeat_t_Updated_1") -> RowRepeatPlan:
    document = {
        "name": "t",
        "inputs": {"Touched": [], "Topics": []},
        "functions": _FUNCTIONS,
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 16,
                "attempt_seconds": [40, 80],
                "output": "Decide",
                "body": [
                    {
                        "id": "Decide",
                        "op": "LambdaOp",
                        "inputs": ["$in", "Topics"],
                        "mode": "list",
                        "fn_name": "decide",
                        "uses": ["decide"],
                    }
                ],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Updated"}],
    }
    workflow = read_workflow(document)
    repeat = next(op for op in workflow.ops if isinstance(op, RowRepeatOp))
    return plan_from_repeat(
        repeat,
        plan_id=plan_id,
        input_id="input_t_Touched_2",
        gather_id=f"gather_{plan_id}",
        invariant_nodes={"Topics": "input_t_Topics_3"},
    )


def _list_node(node_id: str, deps: tuple[str, ...] = ()) -> RuntimeOp:
    return RuntimeOp(
        node_id=node_id,
        task_type="python",
        backend="python",
        model="",
        data_spec=PythonData(
            mode=PythonMode.LIST,
            fn_name="g",
            code="def g(items):\n    return items",
            plan=[ColumnPlanEntry(kind=PlanKind.LITERAL, values=[1])],
        ),
        dependencies=deps,
    )


def _graph(plan: RowRepeatPlan, nodes: dict[str, RuntimeOp]) -> RuntimeGraph:
    return RuntimeGraph(
        nodes=nodes,
        node_order=list(nodes),
        output_node_map={plan.gather_id: "rows"},
        row_repeats={plan.plan_id: plan},
    )


def test_runtime_graph_serializes_and_restores_row_repeats() -> None:
    plan = _plan()
    graph = _graph(
        plan,
        {
            plan.input_id: _list_node(plan.input_id),
            plan.gather_id: _list_node(plan.gather_id, (plan.input_id,)),
        },
    )
    payload = graph.serialize()
    restored = RuntimeGraph.model_validate(payload)
    assert restored.row_repeats == {plan.plan_id: plan}
    assert restored == graph


def test_with_node_prefix_remaps_row_repeat_node_refs() -> None:
    plan = _plan()
    graph = _graph(
        plan,
        {
            plan.input_id: _list_node(plan.input_id),
            "input_t_Topics_3": _list_node("input_t_Topics_3"),
            plan.gather_id: _list_node(plan.gather_id, (plan.input_id,)),
        },
    )
    prefixed = graph.with_node_prefix("grp")
    remapped = prefixed.row_repeats[plan.plan_id]
    assert remapped.input_id == f"grp__{plan.input_id}"
    assert remapped.gather_id == f"grp__{plan.gather_id}"
    assert remapped.invariants[0].node == "grp__input_t_Topics_3"
    assert remapped.plan_id == plan.plan_id


def test_merge_runtime_graphs_keys_row_repeats_by_graph_name() -> None:
    left_plan = _plan("repeat_t_Updated_1")
    right_plan = _plan("repeat_t_Updated_9")
    left = _graph(
        left_plan,
        {
            "left_input": _list_node("left_input"),
            "left_gather": _list_node("left_gather", ("left_input",)),
        },
    )
    right = _graph(
        right_plan,
        {
            "right_input": _list_node("right_input"),
            "right_gather": _list_node("right_gather", ("right_input",)),
        },
    )
    merged, _ = merge_runtime_graphs({"g1": left, "g2": right})
    assert set(merged.row_repeats) == {
        f"g1::{left_plan.plan_id}",
        f"g2::{right_plan.plan_id}",
    }
    assert merged.row_repeats[f"g1::{left_plan.plan_id}"].plan_id == (
        f"g1::{left_plan.plan_id}"
    )
    assert merged.row_repeats[f"g2::{right_plan.plan_id}"].gather_id == (
        right_plan.gather_id
    )


def test_optimizer_never_merges_a_gather_node() -> None:
    node_a = _list_node("gather_a")
    node_b = _list_node("gather_b")
    plans = {
        "p1": _plan("p1").model_copy(update={"gather_id": "gather_a"}),
        "p2": _plan("p2").model_copy(update={"gather_id": "gather_b"}),
    }
    graph = RuntimeGraph(
        nodes={node_a.node_id: node_a, node_b.node_id: node_b},
        node_order=["gather_a", "gather_b"],
        output_node_map={"gather_a": "a", "gather_b": "b"},
        row_repeats=plans,
    )
    merged, _, dedup = HaloOptimizer().optimize_graphs({"g": graph})
    assert dedup == {"gather_a": "gather_a", "gather_b": "gather_b"}
    assert set(merged.nodes) == {"gather_a", "gather_b"}
    assert set(merged.row_repeats) == {"g::p1", "g::p2"}
    assert merged.row_repeats["g::p1"].gather_id == "gather_a"
    assert merged.row_repeats["g::p2"].gather_id == "gather_b"


def test_require_row_execution_refuses_a_graph_with_row_repeats() -> None:
    plan = _plan()
    graph = _graph(plan, {plan.gather_id: _list_node(plan.gather_id)})
    assert row_repeat_plans(graph) == {plan.plan_id: plan}
    try:
        require_row_execution(graph, "FlowmeshRuntimeManager.process_request")
    except RowRepeatGuardError as exc:
        assert plan.authored_id in str(exc)
        assert "FlowmeshRuntimeManager.process_request" in str(exc)
    else:
        raise AssertionError("row repeat graph passed the guard")


def test_require_row_execution_allows_a_plain_graph() -> None:
    plain = RuntimeGraph(
        nodes={"n": _list_node("n")},
        node_order=["n"],
        output_node_map={"n": "out"},
    )
    assert row_repeat_plans(plain) == {}
    require_row_execution(plain, "anywhere")


@pytest.mark.asyncio
async def test_runtime_manager_process_request_refuses_a_row_repeat_graph() -> None:
    plan = _plan()
    graph = _graph(plan, {plan.gather_id: _list_node(plan.gather_id)})
    info = RequestInfo(
        request_id="exec-guard",
        runtime_graphs={"g": graph},
        data_profile_graphs={},
    )
    info.batch_id = "batch-1"
    info.runtime_graph = graph
    info.data_profile_graph = RuntimeGraph(nodes={}, node_order=[], output_node_map={})
    manager = FlowmeshRuntimeManager()
    with pytest.raises(RowRepeatGuardError, match="outside RowExecution"):
        await manager.process_request(
            info,
            Schedule(worker_assignment={"w": [plan.gather_id]}),
            ["w"],
        )
