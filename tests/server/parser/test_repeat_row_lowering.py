"""Keyed ``RepeatOp`` lowering: one statically bound body plan per repeat."""

from typing import Any

import pytest

from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime.row_repeat_plan import CARRY_PORT, RowRepeatPlan

_FUNCTIONS = {
    "row": "\n".join(
        f"def {name}(inputs):\n    return inputs"
        for name in (
            "profile_prompt",
            "profile_confirm",
            "profile_decide",
            "endpoints",
            "step",
        )
    ),
}


def _lambda(
    step_id: str, inputs: list[str], mode: str = "list", fn: str = "row"
) -> dict[str, Any]:
    op = "LambdaOp"
    if fn == "step":
        return {
            "id": step_id,
            "op": op,
            "inputs": inputs,
            "mode": mode,
            "fn_name": "step",
            "code": "def step(row):\n    return row",
        }
    return {
        "id": step_id,
        "op": op,
        "inputs": inputs,
        "mode": mode,
        "fn_name": fn,
        "uses": ["row"],
    }


def _chat(chat_id: str, source: str, **extra: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": chat_id,
        "op": "LLMChatOp",
        "inputs": [source],
        "rowwise_template": "prompt",
        "rowwise_columns": [{"label": "p", "node": source}],
        "messages": [{"role": "user", "content": "{p}"}],
        "config": {"model": "m"},
    }
    entry.update(extra)
    return entry


def _repeat(
    repeat_id: str,
    input_name: str,
    output: str,
    body: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "id": repeat_id,
        "op": "RepeatOp",
        "input": input_name,
        "key": "node_id",
        "until": "accepted",
        "max_iter": 10,
        "attempt_seconds": [40, 80],
        "output": output,
        "body": body,
    }


def _doc(
    ops: list[dict[str, Any]],
    inputs: dict[str, list[str]] | None = None,
    outputs: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "name": "rows",
        "inputs": inputs or {"Touched": [], "TopicStrings": []},
        "functions": _FUNCTIONS,
        "ops": ops,
        "outputs": outputs or [{"name": "result", "ref": "Endpoints"}],
    }


def _graph(doc: dict[str, Any]):
    return parse_yaml_payload(doc)["rows"]


def _step(plan: RowRepeatPlan, authored: str):
    return next(step for step in plan.steps if step.authored_id == authored)


def _input_id(graph, name: str) -> str:
    return next(
        op.id for op in graph.ops.values() if op.op == "InputOp" and op.name == name
    )


def _endpoints(graph) -> Any:
    return next(
        op
        for op in graph.ops.values()
        if op.op == "LambdaOp" and op.fn_name == "endpoints"
    )


def test_the_approved_example_lowers_as_one_gather_and_one_plan() -> None:
    body = [
        _lambda("ProfilePrompt", ["$in", "TopicStrings"], fn="profile_prompt"),
        _chat("ProfileChat", "ProfilePrompt"),
        _lambda("ProfileReplyRow", ["ProfileChat"], mode="row", fn="step"),
        _lambda(
            "ProfileStep",
            ["$in", "ProfileChat", "ProfileReplyRow", "TopicStrings"],
            fn="profile_decide",
        ),
    ]
    graph = _graph(
        _doc(
            [
                _repeat("Updated", "Touched", "ProfileStep", body),
                _lambda("Endpoints", ["Touched", "Updated"], fn="endpoints"),
            ]
        )
    )
    (plan,) = graph.row_repeats.values()
    assert plan.authored_id == "Updated"
    assert plan.input_id == _input_id(graph, "Touched")
    assert plan.gather_id == plan.plan_id.replace("repeat_", "gather_")
    gather = graph.ops[plan.gather_id]
    assert gather.op == "LambdaOp"
    assert gather.inputs == [plan.input_id, _input_id(graph, "TopicStrings")]
    assert gather.mode.value == "list"
    assert gather.fn_name == "gather_rows"
    endpoints = _endpoints(graph)
    assert endpoints.inputs == [_input_id(graph, "Touched"), plan.gather_id]
    assert [(item.name, item.node) for item in plan.invariants] == [
        ("TopicStrings", _input_id(graph, "TopicStrings"))
    ]
    prompt = _step(plan, "ProfilePrompt")
    assert [(s.kind, s.name) for s in prompt.inputs] == [
        ("port", CARRY_PORT),
        ("invariant", "TopicStrings"),
    ]
    decide = _step(plan, "ProfileStep")
    assert decide.inputs[0].name == CARRY_PORT
    assert plan.output.port == decide.step_id
    assert all(step.step_id not in graph.ops for step in plan.steps)


def test_a_forward_reference_in_the_body_is_ordered_before_planning() -> None:
    body = [
        _lambda("Step", ["$in", "Prompt"], fn="profile_decide"),
        _lambda("Prompt", ["$in", "TopicStrings"], fn="profile_prompt"),
    ]
    graph = _graph(
        _doc(
            [
                _repeat("Updated", "Touched", "Step", body),
                _lambda("Endpoints", ["Updated"], fn="endpoints"),
            ]
        )
    )
    (plan,) = graph.row_repeats.values()
    assert [step.authored_id for step in plan.steps] == ["Prompt", "Step"]
    prompt = _step(plan, "Prompt")
    assert _step(plan, "Step").dependencies == (prompt.step_id,)


def test_a_body_router_lowers_with_its_closure_and_empty_confirmation_branch() -> None:
    body = [
        _lambda("Prompt", ["$in", "TopicStrings"], fn="profile_prompt"),
        {
            "id": "Route",
            "op": "RouterOp",
            "inputs": ["Prompt"],
            "path": "label",
            "default_branch": "ok",
            "rules": [{"branch": "confirm", "match": "equals", "value": "confirm"}],
        },
        _lambda("Confirm", ["Route.confirm", "TopicStrings"], fn="profile_confirm"),
        _lambda(
            "Step",
            ["$in", "Prompt", "Route.ok", "Confirm", "TopicStrings"],
            fn="profile_decide",
        ),
    ]
    graph = _graph(
        _doc(
            [
                _repeat("Updated", "Touched", "Step", body),
                _lambda("Endpoints", ["Updated"], fn="endpoints"),
            ]
        )
    )
    (plan,) = graph.row_repeats.values()
    (route,) = plan.routes
    assert route.authored_id == "Route"
    assert route.source_port == _step(plan, "Prompt").step_id
    assert [b.branch for b in route.branches] == ["ok", "confirm"]
    confirm = _step(plan, "Confirm")
    assert confirm.inputs[0].name == route.branches[1].step_id
    assert route.branches[1].closure == (confirm.step_id,)
    assert route.branches[0].closure == (_step(plan, "Step").step_id,)


def test_a_fixed_repeat_sits_beside_two_successive_keyed_repeats() -> None:
    fixed = {
        "id": "Fixed",
        "op": "RepeatOp",
        "times": 2,
        "input": "Touched",
        "output": "B",
        "body": [
            _lambda("A", ["$in"], fn="step"),
            _lambda("B", ["A"], fn="step"),
        ],
    }
    first = _repeat(
        "First",
        "Fixed",
        "Step",
        [
            _lambda("Prompt", ["$in", "TopicStrings"], fn="profile_prompt"),
            _lambda("Step", ["$in", "Prompt"], fn="profile_decide"),
        ],
    )
    second = _repeat(
        "Second",
        "First",
        "Merge",
        [_lambda("Merge", ["$in", "TopicStrings"], fn="profile_decide")],
    )
    graph = _graph(
        _doc(
            [
                fixed,
                first,
                second,
                _lambda("Endpoints", ["Second"], fn="endpoints"),
            ]
        )
    )
    plans = {p.authored_id: p for p in graph.row_repeats.values()}
    assert set(plans) == {"First", "Second"}
    fixed_ops = [
        op for op in graph.ops.values() if op.op == "LambdaOp" and "Fixed" in op.id
    ]
    assert len(fixed_ops) == 4
    last_fixed = next(op for op in fixed_ops if "_Fixed_2_B_" in op.id)
    first_plan, second_plan = plans["First"], plans["Second"]
    assert first_plan.input_id == last_fixed.id
    assert second_plan.input_id == first_plan.gather_id
    assert graph.ops[second_plan.gather_id].inputs[0] == first_plan.gather_id


def test_ordered_multi_input_list_joins_carry_their_slot_order() -> None:
    body = [
        _lambda("Prompt", ["$in", "TopicStrings"], fn="profile_prompt"),
        _chat("Chat", "Prompt"),
        _lambda("Join", ["Chat", "$in", "Prompt"], fn="step"),
        _lambda("Echo", ["$in", "TopicStrings", "$in"], fn="step"),
        _lambda(
            "Step", ["Join", "Echo", "Prompt", "TopicStrings"], fn="profile_decide"
        ),
    ]
    graph = _graph(
        _doc(
            [
                _repeat("Updated", "Touched", "Step", body),
                _lambda("Endpoints", ["Updated"], fn="endpoints"),
            ]
        )
    )
    (plan,) = graph.row_repeats.values()
    join = _step(plan, "Join")
    assert [(s.kind, s.name) for s in join.inputs] == [
        ("port", _step(plan, "Chat").step_id),
        ("port", CARRY_PORT),
        ("port", _step(plan, "Prompt").step_id),
    ]
    assert join.dependencies == (
        _step(plan, "Chat").step_id,
        _step(plan, "Prompt").step_id,
    )
    echo = _step(plan, "Echo")
    assert [(s.kind, s.name) for s in echo.inputs] == [
        ("port", CARRY_PORT),
        ("invariant", "TopicStrings"),
        ("port", CARRY_PORT),
    ]
    step = _step(plan, "Step")
    assert [(s.kind, s.name) for s in step.inputs] == [
        ("port", join.step_id),
        ("port", echo.step_id),
        ("port", _step(plan, "Prompt").step_id),
        ("invariant", "TopicStrings"),
    ]


def test_a_body_side_input_shared_by_two_rows_is_one_invariant() -> None:
    topics = _lambda("Topics", ["TopicStrings"], fn="step")
    doc = _doc(
        [
            topics,
            _repeat(
                "Updated",
                "Touched",
                "Step",
                [
                    _lambda("Prompt", ["$in", "Topics"], fn="profile_prompt"),
                    _lambda("Step", ["$in", "Prompt", "Topics"], fn="profile_decide"),
                ],
            ),
            _lambda("Endpoints", ["Updated"], fn="endpoints"),
        ],
    )
    graph = _graph(doc)
    (plan,) = graph.row_repeats.values()
    topics_op = next(
        op for op in graph.ops.values() if op.op == "LambdaOp" and "Topics" in op.id
    )
    assert [(item.name, item.node) for item in plan.invariants] == [
        ("Topics", topics_op.id)
    ]
    assert graph.ops[plan.gather_id].inputs == [plan.input_id, topics_op.id]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            [_lambda("Step", ["$in", "Missing"], fn="profile_decide")],
            "RepeatOp 'Updated' body op 'Step' references unknown id 'Missing'",
        ),
        (
            [_lambda("Step", ["Step"], fn="profile_decide")],
            "RepeatOp 'Updated' body has a cycle among body ops: 'Step'",
        ),
        (
            [_lambda("Step", ["Touched"], fn="profile_decide")],
            "body op 'Step' is not connected to the carry row",
        ),
        (
            [_lambda("Step", ["$in", "Updated"], fn="profile_decide")],
            "body op 'Step' reads the repeat 'Updated'",
        ),
        (
            [
                _lambda("Prompt", ["$in", "TopicStrings"], fn="profile_prompt"),
                _lambda("Observer", ["Prompt"], fn="row"),
                _lambda("Step", ["$in", "Prompt"], fn="profile_decide"),
            ],
            "body op 'Observer' does not feed the output",
        ),
        (
            [
                _lambda("Step", ["$in"], fn="profile_decide"),
                _lambda("Extra", ["$in"], fn="step"),
            ],
            "body op 'Extra' does not feed the output",
        ),
    ],
)
def test_an_illegal_body_scope_is_refused_naming_repeat_and_body_op(
    body: list[dict[str, Any]], message: str
) -> None:
    doc = _doc(
        [
            _repeat("Updated", "Touched", "Step", body),
            _lambda("Endpoints", ["Updated"], fn="endpoints"),
        ]
    )
    with pytest.raises(ValueError, match=message):
        _graph(doc)


def test_a_keyed_repeat_cycle_is_refused() -> None:
    one = _repeat(
        "One",
        "Two",
        "StepOne",
        [_lambda("StepOne", ["$in"], fn="profile_decide")],
    )
    two = _repeat(
        "Two",
        "One",
        "StepTwo",
        [_lambda("StepTwo", ["$in"], fn="profile_decide")],
    )
    with pytest.raises(ValueError, match="cycle detected between repeats"):
        _graph(_doc([one, two, _lambda("Endpoints", ["One"], fn="endpoints")]))


@pytest.mark.parametrize(
    ("op_entry", "expects_invariant"),
    [
        (
            {
                "op": "LLMCompletionOp",
                "inputs": ["Prompt"],
                "prompt": "TopicStrings",
                "config": {"model": "m"},
            },
            True,
        ),
        (
            {
                "op": "EmbeddingOp",
                "inputs": ["Prompt"],
                "input": "TopicStrings",
                "config": {"model": "m"},
            },
            True,
        ),
        (
            {
                "op": "ImageGenerationOp",
                "inputs": ["Prompt"],
                "content": "TopicStrings",
                "config": {"model": "m"},
            },
            True,
        ),
        (
            {
                "op": "ClassificationOp",
                "inputs": ["Prompt"],
                "query": "$in",
                "candidates": "TopicStrings",
                "config": {"model": "m"},
            },
            True,
        ),
        (
            {
                "op": "HttpFetchOp",
                "inputs": ["Prompt"],
                "query": "$in",
                "url": "https://example.invalid/{query}",
                "method": "GET",
            },
            False,
        ),
    ],
)
def test_a_body_op_reference_outside_inputs_binds_as_an_invariant(
    op_entry: dict[str, Any], expects_invariant: bool
) -> None:
    body = [
        _lambda("Prompt", ["$in"], fn="profile_prompt"),
        {"id": "Finish", **op_entry},
        _lambda("Step", ["$in", "Finish"], fn="profile_decide"),
    ]
    graph = _graph(
        _doc(
            [
                _repeat("Updated", "Touched", "Step", body),
                _lambda("Endpoints", ["Updated"], fn="endpoints"),
            ]
        )
    )
    (plan,) = graph.row_repeats.values()
    if expects_invariant:
        assert [item.name for item in plan.invariants] == ["TopicStrings"]
        assert graph.ops[plan.gather_id].inputs[1] == plan.invariants[0].node
    else:
        assert plan.invariants == ()
        assert graph.ops[plan.gather_id].inputs == [plan.input_id]


def test_a_body_chat_messages_ref_must_name_a_message_op() -> None:
    body = [
        _lambda("Prompt", ["$in"], fn="profile_prompt"),
        _chat("Chat", "Prompt", messages=None, messages_ref="Prompt"),
        _lambda("Step", ["$in", "Chat"], fn="profile_decide"),
    ]
    with pytest.raises(
        ValueError,
        match="RepeatOp 'Updated' body op 'Chat': LLMChatOp 'Chat' messages_ref",
    ):
        _graph(
            _doc(
                [
                    _repeat("Updated", "Touched", "Step", body),
                    _lambda("Endpoints", ["Updated"], fn="endpoints"),
                ]
            )
        )
