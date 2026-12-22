"""RowExecution: ordered cuts, crossings injection and gather publication."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from pydantic import JsonValue

from lumilake_server.data_specs import (
    ColumnPlanEntry,
    DataFrame,
    DataType,
    PlanKind,
    PythonData,
    PythonMode,
)
from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.row_execution import (
    CutKind,
    RowExecution,
    RowExecutionError,
    boundary_literals,
    require_row_execution,
)
from lumilake_server.runtime.row_gather import GatherOutcome
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan, plan_from_repeat
from lumilake_server.runtime.row_steps import StepUsage
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_ops import RuntimeOp

_FUNCTIONS = {"decide": "def decide(items):\n    return items[0]"}


def _plan(
    plan_id: str, input_id: str, gather_id: str, invariant_node: str = "inv"
) -> RowRepeatPlan:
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
        input_id=input_id,
        gather_id=gather_id,
        invariant_nodes={"Topics": invariant_node},
    )


def _python_list(node_id: str, deps: tuple[str, ...] = ()) -> RuntimeOp:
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


def _python_reader(node_id: str, stage: str) -> RuntimeOp:
    return RuntimeOp(
        node_id=node_id,
        task_type="python",
        backend="python",
        model="",
        data_spec=PythonData(
            mode=PythonMode.LIST,
            fn_name="read",
            code="def read(items):\n    return items[0]",
            plan=[ColumnPlanEntry(kind=PlanKind.STAGE, node=stage)],
        ),
        dependencies=(stage,),
    )


def _request(graph: RuntimeGraph) -> RequestInfo:
    info = RequestInfo(
        request_id="exec-1",
        runtime_graphs={"g": graph},
        data_profile_graphs={},
    )
    info.batch_id = "batch-1"
    info.runtime_graph = graph
    info.data_profile_graph = RuntimeGraph(nodes={}, node_order=[], output_node_map={})
    info.output_node_map = {}
    return info


class _FakeManager:
    """Records each cut's graph and schedule; returns canned flat outputs."""

    def __init__(self, outputs: list[dict[str, Any]]) -> None:
        self.outputs = outputs
        self.calls: list[dict[str, Any]] = []

    async def process_request(
        self, request_info: RequestInfo, schedule: Schedule, worker_ids: list[str]
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "batch_id": request_info.batch_id,
                "nodes": list(request_info.runtime_graph.node_order),
                "schedule": schedule,
                "workers": worker_ids,
                "graph": request_info.runtime_graph,
            }
        )
        return {
            "flat_outputs": self.outputs[len(self.calls) - 1],
            "chat_histories": {},
            "task_node_map": {},
        }


class _FakeGather:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.before_cut_calls: list[frozenset[str]] = []

    async def before_cut(self, worker_ids: frozenset[str]) -> None:
        self.before_cut_calls.append(worker_ids)

    async def run_gather(
        self,
        plan: RowRepeatPlan,
        rows: Sequence[JsonValue],
        invariants: Mapping[str, list[JsonValue]],
        request_info: RequestInfo,
    ) -> GatherOutcome:
        self.calls.append(
            {
                "plan_id": plan.plan_id,
                "rows": list(rows),
                "invariants": dict(invariants),
            }
        )
        committed: list[JsonValue] = []
        for row in rows:
            if isinstance(row, dict):
                committed.append(
                    {
                        "node_id": row["node_id"],
                        "accepted": True,
                        "seen": len(invariants["Topics"]),
                    }
                )
            else:
                committed.append(
                    {
                        "node_id": row,
                        "accepted": True,
                        "seen": len(invariants["Topics"]),
                    }
                )
        return GatherOutcome(
            rows=committed,
            usage=StepUsage(prompt_tokens=len(rows), completion_tokens=1),
            issued_steps=len(rows),
            settled_steps=len(rows),
        )


def _input_rows(value: list[Any]) -> list[str]:
    return [json.dumps(value)]


@pytest.mark.asyncio
async def test_row_execution_runs_cuts_gather_and_injects_crossings() -> None:
    plan = _plan("p1", "input_node", "gather_node", "inv_node")
    graph = RuntimeGraph(
        nodes={
            "input_node": _python_list("input_node"),
            "inv_node": _python_list("inv_node"),
            "gather_node": _python_list("gather_node", ("input_node", "inv_node")),
            "deliver": _python_reader("deliver", "gather_node"),
        },
        node_order=["input_node", "inv_node", "gather_node", "deliver"],
        output_node_map={"deliver": "rows"},
        row_repeats={plan.plan_id: plan},
    )
    management = _FakeManager(
        outputs=[
            {
                "input_node": _input_rows([{"node_id": "a"}, {"node_id": "b"}]),
                "inv_node": _input_rows(["topic"]),
            },
            {"deliver": ["[0, 1]"]},
        ]
    )
    gather = _FakeGather()
    execution = RowExecution(management, gather)
    schedule = Schedule(
        worker_assignment={
            "cpu-1": ["input_node", "inv_node", "gather_node", "deliver"],
        }
    )
    result = await execution.run(_request(graph), schedule, ["cpu-1"])
    assert len(management.calls) == 2
    first, second = management.calls
    assert first["nodes"] == ["input_node", "inv_node"]
    assert first["batch_id"] == "batch-1:rowcut0"
    assert first["schedule"].worker_assignment == {"cpu-1": ["input_node", "inv_node"]}
    assert second["nodes"] == ["deliver"]
    assert second["batch_id"] == "batch-1:rowcut1"
    assert second["schedule"].worker_assignment == {"cpu-1": ["deliver"]}
    assert first["graph"].output_node_map == {
        "input_node": "input_node",
        "inv_node": "inv_node",
    }
    assert second["graph"].output_node_map == {"deliver": "rows"}
    delivered = second["graph"].nodes["deliver"]
    assert isinstance(delivered.data_spec, PythonData)
    entry = delivered.data_spec.plan[0]
    assert entry.kind is PlanKind.LITERAL
    assert entry.values == [
        {"node_id": "a", "accepted": True, "seen": 1},
        {"node_id": "b", "accepted": True, "seen": 1},
    ]
    assert gather.calls == [
        {
            "plan_id": "p1",
            "rows": [{"node_id": "a"}, {"node_id": "b"}],
            "invariants": {"Topics": ["topic"]},
        }
    ]
    assert gather.before_cut_calls == [frozenset({"cpu-1"}), frozenset({"cpu-1"})]
    assert result["flat_outputs"]["gather_node"] == [
        json.dumps(
            [
                {"node_id": "a", "accepted": True, "seen": 1},
                {"node_id": "b", "accepted": True, "seen": 1},
            ]
        )
    ]
    assert result["flat_outputs"]["deliver"] == ["[0, 1]"]


def test_plan_cuts_orders_ancestors_then_delivery_and_skips_gathers() -> None:
    plan = _plan("p1", "input_node", "gather_node", "inv_node")
    graph = RuntimeGraph(
        nodes={
            "input_node": _python_list("input_node"),
            "inv_node": _python_list("inv_node"),
            "gather_node": _python_list("gather_node", ("input_node", "inv_node")),
            "deliver": _python_reader("deliver", "gather_node"),
        },
        node_order=["input_node", "inv_node", "gather_node", "deliver"],
        output_node_map={"deliver": "rows"},
        row_repeats={plan.plan_id: plan},
    )
    execution = RowExecution(_FakeManager([]))
    steps = execution.plan_cuts(graph)
    assert [(step.before.kind, step.before.nodes) for step in steps] == [
        (CutKind.ANCESTOR, ("input_node", "inv_node")),
        (CutKind.DELIVERY, ("deliver",)),
    ]


@pytest.mark.asyncio
async def test_row_execution_rejects_a_non_python_crossing() -> None:
    plan = _plan("p1", "input_node", "gather_node", "inv_node")
    graph = RuntimeGraph(
        nodes={
            "input_node": _python_list("input_node"),
            "inv_node": _python_list("inv_node"),
            "gather_node": _python_list("gather_node", ("input_node", "inv_node")),
            "deliver": RuntimeOp(
                node_id="deliver",
                task_type="api",
                backend="api",
                model="",
                data_spec=DataFrame(
                    type=DataType.DATAFRAME,
                    columns=[],
                ),
                dependencies=("gather_node",),
            ),
        },
        node_order=["input_node", "inv_node", "gather_node", "deliver"],
        output_node_map={"deliver": "rows"},
        row_repeats={plan.plan_id: plan},
    )
    management = _FakeManager(
        outputs=[
            {
                "input_node": _input_rows([{"node_id": "a"}]),
                "inv_node": _input_rows(["topic"]),
            }
        ]
    )
    execution = RowExecution(management, _FakeGather())
    schedule = Schedule(
        worker_assignment={
            "cpu-1": ["input_node", "inv_node", "gather_node", "deliver"],
        }
    )
    with pytest.raises(RowExecutionError, match="not supported"):
        await execution.run(_request(graph), schedule, ["cpu-1"])


def test_require_row_execution_refuses_and_allows() -> None:
    plan = _plan("p1", "input_node", "gather_node", "inv_node")
    graph = RuntimeGraph(
        nodes={
            "input_node": _python_list("input_node"),
            "inv_node": _python_list("inv_node"),
            "gather_node": _python_list("gather_node"),
        },
        node_order=["input_node", "inv_node", "gather_node"],
        row_repeats={plan.plan_id: plan},
    )
    with pytest.raises(Exception, match="outside RowExecution"):
        require_row_execution(graph, "process_request")
    plain = RuntimeGraph(
        nodes={"n": _python_list("n")},
        node_order=["n"],
        output_node_map={"n": "out"},
    )
    require_row_execution(plain, "process_request")


@pytest.mark.asyncio
async def test_chained_gathers_order_through_an_ordinary_node() -> None:
    later = _plan("z", "mid", "gA", "inv_node")
    earlier = _plan("a", "input_node", "gZ", "inv_node")
    graph = RuntimeGraph(
        nodes={
            "input_node": _python_list("input_node"),
            "inv_node": _python_list("inv_node"),
            "gZ": _python_list("gZ", ("input_node", "inv_node")),
            "mid": _python_reader("mid", "gZ"),
            "gA": _python_list("gA", ("mid", "inv_node")),
        },
        node_order=["input_node", "inv_node", "gZ", "mid", "gA"],
        output_node_map={"gA": "rows"},
        row_repeats={later.plan_id: later, earlier.plan_id: earlier},
    )
    management = _FakeManager(
        outputs=[
            {
                "input_node": _input_rows([{"node_id": "a"}]),
                "inv_node": _input_rows(["topic"]),
            },
            {"mid": _input_rows([{"node_id": "z"}])},
        ]
    )
    gather = _FakeGather()
    execution = RowExecution(management, gather)
    assert [plan.plan_id for plan in execution.ordered_plans(graph)] == [
        "a",
        "z",
    ]
    schedule = Schedule(
        worker_assignment={"cpu-1": ["input_node", "inv_node", "mid"]},
    )
    await execution.run(_request(graph), schedule, ["cpu-1"])
    assert [call["plan_id"] for call in gather.calls] == ["a", "z"]
    assert gather.calls[1]["rows"] == [{"node_id": "z"}]


@pytest.mark.asyncio
async def test_crossing_entry_with_stage_options_is_refused() -> None:
    plan = _plan("p1", "input_node", "gather_node", "inv_node")
    reader = RuntimeOp(
        node_id="deliver",
        task_type="python",
        backend="python",
        model="",
        data_spec=PythonData(
            mode=PythonMode.LIST,
            fn_name="read",
            code="def read(items):\n    return items",
            plan=[
                ColumnPlanEntry(
                    kind=PlanKind.STAGE,
                    node="gather_node",
                    path="accepted",
                    flatten=True,
                )
            ],
        ),
        dependencies=("gather_node",),
    )
    graph = RuntimeGraph(
        nodes={
            "input_node": _python_list("input_node"),
            "inv_node": _python_list("inv_node"),
            "gather_node": _python_list("gather_node", ("input_node", "inv_node")),
            "deliver": reader,
        },
        node_order=["input_node", "inv_node", "gather_node", "deliver"],
        output_node_map={"deliver": "rows"},
        row_repeats={plan.plan_id: plan},
    )
    management = _FakeManager(
        outputs=[
            {
                "input_node": _input_rows([{"node_id": "a"}]),
                "inv_node": _input_rows(["topic"]),
            }
        ]
    )
    execution = RowExecution(management, _FakeGather())
    schedule = Schedule(
        worker_assignment={"cpu-1": ["input_node", "inv_node", "deliver"]}
    )
    with pytest.raises(RowExecutionError, match="cannot carry"):
        await execution.run(_request(graph), schedule, ["cpu-1"])


def _literal_gather(node_id: str, deps: tuple[str, ...]) -> RuntimeOp:
    return RuntimeOp(
        node_id=node_id,
        task_type="python",
        backend="python",
        model="",
        data_spec=PythonData(
            mode=PythonMode.LIST,
            fn_name="gather_rows",
            code="def gather_rows(items):\n    return items[0]",
            plan=[
                ColumnPlanEntry(kind=PlanKind.LITERAL, values=["a", "b"]),
                ColumnPlanEntry(kind=PlanKind.LITERAL, values=["topic"]),
            ],
        ),
        dependencies=deps,
    )


def _input_bound_graph() -> tuple[RowRepeatPlan, RuntimeGraph]:
    plan = _plan("p1", "input_rows_Touched", "gather_node", "input_rows_Topics")
    graph = RuntimeGraph(
        nodes={
            "gather_node": _literal_gather("gather_node", ("deliver",)),
            "deliver": _python_reader("deliver", "gather_node"),
        },
        node_order=["gather_node", "deliver"],
        output_node_map={"deliver": "rows"},
        row_repeats={plan.plan_id: plan},
    )
    return plan, graph


def test_boundary_literals_read_plain_input_refs_in_boundary_order() -> None:
    plan, graph = _input_bound_graph()
    assert boundary_literals(graph, plan) == {
        "input_rows_Touched": ["a", "b"],
        "input_rows_Topics": ["topic"],
    }


def test_row_execution_accepts_an_input_bound_repeat() -> None:
    _, graph = _input_bound_graph()
    execution = RowExecution(_FakeManager([]), _FakeGather())
    execution.validate(_request(graph))


@pytest.mark.asyncio
async def test_row_execution_gathers_literal_boundary_inputs() -> None:
    _, graph = _input_bound_graph()
    management = _FakeManager(outputs=[{"deliver": ['["a", "b", "topic"]']}])
    gather = _FakeGather()
    execution = RowExecution(management, gather)
    schedule = Schedule(
        worker_assignment={"cpu-1": ["gather_node", "deliver"]},
    )
    result = await execution.run(_request(graph), schedule, ["cpu-1"])
    assert len(management.calls) == 1
    assert management.calls[0]["nodes"] == ["deliver"]
    assert gather.calls == [
        {
            "plan_id": "p1",
            "rows": ["a", "b"],
            "invariants": {"Topics": ["topic"]},
        }
    ]
    assert result["flat_outputs"]["gather_node"] == [
        json.dumps(
            [
                {"node_id": "a", "accepted": True, "seen": 1},
                {"node_id": "b", "accepted": True, "seen": 1},
            ]
        )
    ]
