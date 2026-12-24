"""``RowRepeatPlan``: deterministic private ids, slots, routes and round-trip."""

from typing import Any

import pytest

from lumilake_server.data_specs import PythonMode
from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.row_repeat_plan import (
    CARRY_PORT,
    RowBackend,
    RowRepeatPlan,
    RowTaskType,
    body_step_ids,
    plan_from_repeat,
    row_branch_step_id,
    row_step_id,
)

_FUNCTIONS = {
    "profile_prompt": "def profile_prompt(items):\n    return items[0]",
    "profile_confirm": "def profile_confirm(items):\n    return items[0]",
    "profile_decide": "def profile_decide(items):\n    return items[0]",
}

_BODY: list[dict[str, Any]] = [
    {
        "id": "ProfilePrompt",
        "op": "LambdaOp",
        "inputs": ["$in", "TopicStrings"],
        "mode": "list",
        "fn_name": "profile_prompt",
        "uses": ["profile_prompt"],
    },
    {
        "id": "Route",
        "op": "RouterOp",
        "inputs": ["ProfilePrompt"],
        "path": "label",
        "default_branch": "ok",
        "rules": [{"branch": "retry", "match": "equals", "value": "retry"}],
    },
    {
        "id": "ProfileConfirm",
        "op": "LambdaOp",
        "inputs": ["Route.retry"],
        "mode": "list",
        "fn_name": "profile_confirm",
        "uses": ["profile_confirm"],
    },
    {
        "id": "ProfileStep",
        "op": "LambdaOp",
        "inputs": [
            "$in",
            "ProfilePrompt",
            "Route.ok",
            "ProfileConfirm",
            "TopicStrings",
        ],
        "mode": "list",
        "fn_name": "profile_decide",
        "uses": ["profile_decide"],
    },
]


def _document() -> dict[str, Any]:
    return {
        "name": "t",
        "inputs": {"Touched": [], "TopicStrings": []},
        "functions": _FUNCTIONS,
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 1_000_000,
                "attempt_seconds": [40, 80],
                "output": "ProfileStep",
                "body": [dict(entry) for entry in _BODY],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Updated"}],
    }


def _repeat():
    workflow = read_workflow(_document())
    repeats = [op for op in workflow.ops if isinstance(op, RowRepeatOp)]
    assert len(repeats) == 1
    return repeats[0]


def _plan() -> RowRepeatPlan:
    repeat = _repeat()
    return plan_from_repeat(
        repeat,
        plan_id="llm_t_Updated_1",
        input_id="input_t_Touched_2",
        gather_id="gather_t_Updated_3",
        invariant_nodes={"TopicStrings": "input_t_TopicStrings_4"},
    )


def test_private_ids_are_deterministic_and_distinct() -> None:
    plan = _plan()
    ids = {step.authored_id: step.step_id for step in plan.steps}
    assert ids["ProfilePrompt"] == row_step_id("llm_t_Updated_1", "ProfilePrompt")
    assert ids["ProfileConfirm"] == row_step_id("llm_t_Updated_1", "ProfileConfirm")
    branch = row_branch_step_id("llm_t_Updated_1", "Route", "retry")
    assert ids["ProfileConfirm"] != branch
    again = _plan()
    assert again == plan
    other = plan_from_repeat(
        _repeat(),
        plan_id="llm_t_Updated_9",
        input_id="input_t_Touched_2",
        gather_id="gather_t_Updated_3",
        invariant_nodes={"TopicStrings": "input_t_TopicStrings_4"},
    )
    assert {s.step_id for s in other.steps}.isdisjoint({s.step_id for s in plan.steps})


def test_slots_routes_and_seed_ports() -> None:
    plan = _plan()
    ids = {step.authored_id: step.step_id for step in plan.steps}
    prompt = next(step for step in plan.steps if step.authored_id == "ProfilePrompt")
    assert [(s.kind, s.name) for s in prompt.inputs] == [
        ("port", CARRY_PORT),
        ("invariant", "TopicStrings"),
    ]
    decide = next(step for step in plan.steps if step.authored_id == "ProfileStep")
    assert [(s.kind, s.name) for s in decide.inputs] == [
        ("port", CARRY_PORT),
        ("port", ids["ProfilePrompt"]),
        ("port", row_branch_step_id("llm_t_Updated_1", "Route", "ok")),
        ("port", ids["ProfileConfirm"]),
        ("invariant", "TopicStrings"),
    ]
    assert decide.dependencies == tuple(
        dict.fromkeys(
            [
                ids["ProfilePrompt"],
                row_branch_step_id("llm_t_Updated_1", "Route", "ok"),
                ids["ProfileConfirm"],
            ]
        )
    )
    assert plan.output.port == ids["ProfileStep"]
    assert plan.invariants[0].name == "TopicStrings"
    assert plan.invariants[0].node == "input_t_TopicStrings_4"
    assert len(plan.routes) == 1
    route = plan.routes[0]
    assert route.source_port == ids["ProfilePrompt"]
    assert [b.branch for b in route.branches] == ["ok", "retry"]
    assert route.error_branch is False
    assert len(body_step_ids("llm_t_Updated_1", tuple())) == 0


def test_round_trip_is_unchanged() -> None:
    plan = _plan()
    payload = plan.model_dump_json()
    assert RowRepeatPlan.model_validate_json(payload) == plan


def test_plan_rejects_bad_ports() -> None:
    plan = _plan()
    step = plan.steps[0]
    broken = plan.model_copy(
        update={"output": plan.output.model_copy(update={"port": "missing"})}
    )
    with pytest.raises(ValueError, match="output port"):
        RowRepeatPlan.model_validate(broken.model_dump())
    bad_slot = step.model_copy(update={"inputs": step.inputs + (step.inputs[0],)})
    with pytest.raises(ValueError, match="slots"):
        RowRepeatPlan.model_validate(
            plan.model_copy(update={"steps": (bad_slot, *plan.steps[1:])}).model_dump()
        )


def test_requirement_carries_existing_resource_facts() -> None:
    plan = _plan()
    prompt = next(step for step in plan.steps if step.authored_id == "ProfilePrompt")
    assert prompt.requirement.task_type is RowTaskType.PYTHON
    assert prompt.requirement.backend is RowBackend.PYTHON
    assert prompt.requirement.mode is PythonMode.LIST
    assert prompt.requirement.gpu is None


def test_nested_repeat_body_is_refused() -> None:
    document = _document()
    nested_doc = {
        "id": "Inner",
        "op": "RepeatOp",
        "input": "Touched",
        "key": "node_id",
        "until": "accepted",
        "max_iter": 4,
        "attempt_seconds": [1, 2],
        "output": "InnerStep",
        "body": [
            {
                "id": "InnerStep",
                "op": "LambdaOp",
                "inputs": ["$in"],
                "mode": "list",
                "fn_name": "profile_prompt",
                "uses": ["profile_prompt"],
            }
        ],
    }
    document["ops"][0]["body"].append(nested_doc)
    with pytest.raises(ValueError, match="may not hold a 'RepeatOp'"):
        read_workflow(document)
    nested = RowRepeatOp.model_validate(
        {
            **document["ops"][0],
            "body": document["ops"][0]["body"][:-1],
        }
    )
    hand_built = nested.model_copy(update={"body": [*nested.body, nested]})
    with pytest.raises(ValueError, match="nested RepeatOp"):
        plan_from_repeat(
            hand_built,
            plan_id="llm_t_Updated_1",
            input_id="input_t_Touched_2",
            gather_id="gather_t_Updated_3",
            invariant_nodes={"TopicStrings": "input_t_TopicStrings_4"},
        )


def test_row_placement_maps_every_step_and_round_trips() -> None:
    from lumilake_server.runtime.row_repeat_plan import RowPlacement

    plan = _plan()
    placement = RowPlacement(
        plan_id=plan.plan_id,
        step_workers={step.step_id: "wkr-1" for step in plan.steps},
    )
    assert set(placement.step_workers) == {step.step_id for step in plan.steps}
    assert RowPlacement.model_validate_json(placement.model_dump_json()) == placement
    with pytest.raises(ValueError):
        RowPlacement.model_validate(
            {"plan_id": plan.plan_id, "step_workers": {}, "extra": 1}
        )
