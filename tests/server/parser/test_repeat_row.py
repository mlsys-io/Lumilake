"""``RepeatOp`` per-row form: the document reads key, until and attempt deadlines."""

import json
from typing import Any

import pytest
from pydantic import ValidationError

from lumilake_server.ops.entries import LambdaOpEntry
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.constructs import RepeatOp, RowRepeatOp
from lumilake_server.parser.yaml_workflow import YamlWorkflow, read_workflow

_FUNCTIONS = {
    "row": "\n".join(
        f"def {name}(inputs):\n    return inputs"
        for name in ("profile_prompt", "profile_confirm", "profile_decide")
    )
}

_BODY: list[dict[str, Any]] = [
    {
        "id": "ProfilePrompt",
        "op": "LambdaOp",
        "inputs": ["$in", "TopicStrings"],
        "mode": "list",
        "fn_name": "profile_prompt",
        "uses": ["row"],
    },
    {
        "id": "ProfileChat",
        "op": "LLMChatOp",
        "inputs": ["ProfilePrompt"],
        "rowwise_template": "prompt",
        "rowwise_columns": [{"label": "p", "node": "ProfilePrompt"}],
        "messages": [{"role": "user", "content": "{p}"}],
        "config": {"model": "m"},
    },
    {
        "id": "ProfileReplyRow",
        "op": "LambdaOp",
        "inputs": ["ProfileChat"],
        "mode": "row",
        "fn_name": "decide",
        "code": "def decide(row): return row",
    },
    {
        "id": "ProfileConfirmPrompt",
        "op": "LambdaOp",
        "inputs": ["ProfilePrompt", "TopicStrings"],
        "mode": "list",
        "fn_name": "profile_confirm",
        "uses": ["row"],
    },
    {
        "id": "ProfileConfirmChat",
        "op": "LLMChatOp",
        "inputs": ["ProfileConfirmPrompt"],
        "rowwise_template": "confirm_prompt",
        "rowwise_columns": [{"label": "p", "node": "ProfileConfirmPrompt"}],
        "messages": [{"role": "user", "content": "{p}"}],
        "config": {"model": "m"},
    },
    {
        "id": "ProfileConfirmRow",
        "op": "LambdaOp",
        "inputs": ["ProfileReplyRow", "ProfileConfirmChat"],
        "mode": "row",
        "fn_name": "decide",
        "code": "def decide(row): return row",
    },
    {
        "id": "ProfileStep",
        "op": "LambdaOp",
        "inputs": ["$in", "ProfileChat", "ProfileConfirmRow", "TopicStrings"],
        "mode": "list",
        "fn_name": "profile_decide",
        "uses": ["row"],
    },
]


def _approved() -> dict:
    return {
        "name": "polarization-row",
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
            },
            {
                "id": "Endpoints",
                "op": "LambdaOp",
                "inputs": ["Touched", "Updated"],
                "mode": "list",
                "fn_name": "endpoints",
                "code": "def endpoints(x): return x",
            },
        ],
        "outputs": [{"name": "profile_rows", "ref": "Endpoints"}],
    }


def _payload() -> dict:
    return _approved()


def _document(**updates: object) -> dict:
    doc = _payload()
    repeat = next(op for op in doc["ops"] if op["id"] == "Updated")
    repeat.update(updates)
    return doc


def test_the_approved_example_is_one_keyed_repeat() -> None:
    workflow = read_workflow(_payload())
    repeats = [op for op in workflow.ops if isinstance(op, RowRepeatOp)]
    assert len(repeats) == 1
    repeat = repeats[0]
    assert repeat.id == "Updated"
    assert repeat.key == "node_id"
    assert repeat.until == "accepted"
    assert repeat.max_iter == 1_000_000
    assert repeat.attempt_seconds == (40, 80)
    assert repeat.input == "Touched"
    assert repeat.output == "ProfileStep"
    assert repeat.body_ids == [
        "ProfilePrompt",
        "ProfileChat",
        "ProfileReplyRow",
        "ProfileConfirmPrompt",
        "ProfileConfirmChat",
        "ProfileConfirmRow",
        "ProfileStep",
    ]


@pytest.mark.parametrize("limit", [1_000_000, 5_000_000])
@pytest.mark.parametrize("seconds", [[40, 80], [30, 30], [1.5, 2.25], [40.0, 80.0]])
def test_a_keyed_repeat_accepts_posed_limits_and_deadlines(
    limit: int, seconds: list[int | float]
) -> None:
    workflow = read_workflow(_document(max_iter=limit, attempt_seconds=seconds))
    (repeat,) = [op for op in workflow.ops if isinstance(op, RowRepeatOp)]
    assert repeat.max_iter == limit
    assert repeat.attempt_seconds == tuple(seconds)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"attempt_seconds": None}, "attempt_seconds: Input should be a valid tuple"),
        ({"key": None}, "key: Input should be a valid string"),
        ({"until": None}, "until: Input should be a valid string"),
        ({"max_iter": None}, "max_iter: Input should be a valid integer"),
        ({"times": 2}, "times: Extra inputs are not permitted"),
        ({"max_iter": 0}, "max_iter: Input should be greater than or equal to 1"),
        ({"max_iter": True}, "max_iter: Input should be a valid integer"),
        ({"key": "  "}, "key: String should have at least 1 character"),
        ({"until": "node_id"}, "key and until must name different row fields"),
        ({"attempt_seconds": [40]}, r"attempt_seconds\[1\]: Field required"),
        ({"attempt_seconds": [40, 80, 120]}, "at most 2 items"),
        ({"attempt_seconds": ["40", 80]}, r"attempt_seconds\[0\]"),
        ({"attempt_seconds": [True, 80]}, r"attempt_seconds\[0\]"),
        ({"attempt_seconds": [0, 80]}, "greater than 0"),
        ({"attempt_seconds": [40, -1]}, "greater than 0"),
        ({"attempt_seconds": [float("inf"), 80]}, "finite number"),
        ({"attempt_seconds": [float("nan"), 80]}, r"attempt_seconds\[0\]"),
        ({"inputs": ["TopicStrings"]}, "inputs: Extra inputs are not permitted"),
    ],
)
def test_a_keyed_repeat_with_an_invalid_field_is_refused(
    updates: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        read_workflow(_document(**updates))


@pytest.mark.parametrize("field", ["key", "until", "attempt_seconds"])
def test_a_partial_keyed_form_is_refused(field: str) -> None:
    doc = _payload()
    repeat = next(op for op in doc["ops"] if op["id"] == "Updated")
    del repeat[field]
    with pytest.raises(ValueError, match=f"{field}: Field required"):
        read_workflow(doc)


def test_a_keyed_body_may_not_hold_a_repeat_or_dotted_id() -> None:
    doc = _payload()
    repeat = next(op for op in doc["ops"] if op["id"] == "Updated")
    repeat["body"].append({"id": "Inner", "op": "RepeatOp", "times": 1})
    with pytest.raises(ValueError, match="may not hold a 'RepeatOp'"):
        read_workflow(doc)
    doc = _payload()
    repeat = next(op for op in doc["ops"] if op["id"] == "Updated")
    repeat["body"][0]["id"] = "Bad.Id"
    with pytest.raises(ValueError, match="may not contain '\\.'"):
        read_workflow(doc)


def test_fixed_repeats_keep_their_fields_and_serialize_without_row_nulls() -> None:
    doc = {
        "name": "fixed",
        "inputs": {"Start": ["seed"]},
        "ops": [
            {
                "id": "R",
                "op": "RepeatOp",
                "times": 2,
                "input": "Start",
                "output": "Step",
                "body": [
                    {
                        "id": "Step",
                        "op": "LambdaOp",
                        "inputs": ["$in"],
                        "fn_name": "f",
                        "code": "def f(x): return x",
                    }
                ],
            }
        ],
        "outputs": [{"name": "result", "ref": "R"}],
    }
    (repeat,) = [op for op in read_workflow(doc).ops if isinstance(op, RepeatOp)]
    assert repeat.times == 2
    dumped = repeat.model_dump()
    assert set(dumped) == {
        "id",
        "op",
        "inputs",
        "max_iter",
        "times",
        "input",
        "output",
        "body",
    }
    graph = parse_yaml_payload(doc)["fixed"]
    lambdas = [op for op in graph.ops.values() if op.op == "LambdaOp"]
    assert len(lambdas) == 2


def test_a_fixed_repeat_accepts_max_iter_as_before() -> None:
    doc = {
        "ops": [
            {
                "id": "R",
                "op": "RepeatOp",
                "times": 1,
                "max_iter": 3,
                "input": "s",
                "output": "Step",
                "body": [
                    {
                        "id": "Step",
                        "op": "LambdaOp",
                        "inputs": ["$in"],
                        "fn_name": "f",
                        "code": "def f(x): return x",
                    }
                ],
            },
            {"id": "s", "op": "DataOp", "data": ["x"]},
        ],
    }
    (repeat,) = [op for op in read_workflow(doc).ops if isinstance(op, RepeatOp)]
    assert repeat.max_iter == 3


def test_a_keyed_submission_lowers_to_one_plan_and_a_gather_node() -> None:
    graph = parse_yaml_payload(_approved())["polarization-row"]
    (plan,) = graph.row_repeats.values()
    assert plan.authored_id == "Updated"
    gather = graph.ops[plan.gather_id]
    assert isinstance(gather, LambdaOpEntry)
    assert gather.fn_name == "gather_rows"
    assert gather.inputs[0] == plan.input_id
    endpoints = next(
        op
        for op in graph.ops.values()
        if isinstance(op, LambdaOpEntry) and op.fn_name == "endpoints"
    )
    assert endpoints.inputs[1] == plan.gather_id


_MISSING: Any = object()


def _legacy_repeat_doc(times: Any = _MISSING) -> dict[str, Any]:
    repeat: dict[str, Any] = {
        "id": "R",
        "op": "RepeatOp",
        "input": "s",
        "output": "Step",
        "body": [
            {
                "id": "Step",
                "op": "LambdaOp",
                "inputs": ["$in"],
                "fn_name": "f",
                "code": "def f(x): return x",
            }
        ],
    }
    if times is not _MISSING:
        repeat["times"] = times
    return {"ops": [{"id": "s", "op": "DataOp", "data": ["x"]}, repeat]}


def test_legacy_missing_times_keeps_main_location_and_type() -> None:
    doc = _legacy_repeat_doc()
    with pytest.raises(ValidationError) as info:
        YamlWorkflow.model_validate(doc)
    (error,) = [e for e in info.value.errors() if e["loc"][-1] == "times"]
    assert error["loc"] == ("ops", 1, "RepeatOp", "times")
    assert error["type"] == "missing"
    assert "Field required" in error["msg"]


def test_legacy_null_times_keeps_main_location_and_type() -> None:
    doc = _legacy_repeat_doc(None)
    with pytest.raises(ValidationError) as info:
        YamlWorkflow.model_validate(doc)
    (error,) = [e for e in info.value.errors() if e["loc"][-1] == "times"]
    assert error["loc"] == ("ops", 1, "RepeatOp", "times")
    assert error["type"] == "value_error"
    assert "must be a positive integer" in error["msg"]


def test_json_round_trip_keeps_the_row_fields() -> None:
    (repeat,) = [
        op for op in read_workflow(_payload()).ops if isinstance(op, RowRepeatOp)
    ]
    dumped = json.loads(repeat.model_dump_json())
    assert dumped["key"] == "node_id"
    assert dumped["until"] == "accepted"
    assert dumped["attempt_seconds"] == [40, 80]
    round_tripped = RowRepeatOp.model_validate(dumped)
    assert round_tripped.attempt_seconds == (40, 80)


def test_the_union_tags_cover_every_document_op_model() -> None:
    """A new op model added to the union must also be in the shape check's tags."""
    from typing import get_args

    from lumilake_server.parser import constructs

    models = get_args(constructs.DocumentOpKind.__value__)
    union_tags = {
        tag
        for model in models
        if model is not constructs.RowRepeatOp
        for tag in get_args(model.model_fields["op"].annotation)
    }
    assert union_tags == set(constructs._OP_TAGS)
