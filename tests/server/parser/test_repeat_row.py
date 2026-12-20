"""``RepeatOp`` per-row form: the document reads key, until and attempt deadlines."""

import json

import pytest

from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.constructs import RepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow

_FUNCTIONS = {
    "row": "\n".join(
        f"def {name}(inputs):\n    return inputs"
        for name in ("profile_prompt", "profile_confirm", "profile_decide")
    )
}

_BODY = [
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
    repeat = next(op for op in workflow.ops if isinstance(op, RepeatOp))
    assert repeat.id == "Updated"
    assert repeat.keyed
    assert repeat.key == "node_id"
    assert repeat.until == "accepted"
    assert repeat.max_iter == 1_000_000
    assert repeat.attempt_seconds == [40.0, 80.0]
    assert repeat.times is None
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
@pytest.mark.parametrize("seconds", [[40, 80], [30, 30], [1.5, 2.25]])
def test_a_keyed_repeat_accepts_posed_limits_and_deadlines(
    limit: int, seconds: list[float]
) -> None:
    workflow = read_workflow(_document(max_iter=limit, attempt_seconds=seconds))
    repeat = next(op for op in workflow.ops if isinstance(op, RepeatOp))
    assert repeat.max_iter == limit
    assert repeat.attempt_seconds == [float(s) for s in seconds]


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"attempt_seconds": None}, "attempt_seconds: must not be null"),
        ({"key": None}, "key: must not be null"),
        ({"until": None}, "until: must not be null"),
        ({"max_iter": None}, "max_iter: Field required"),
        ({"times": 2}, "may not set 'times' beside keyed row fields"),
        ({"max_iter": 0}, "max_iter: must be a positive integer"),
        ({"max_iter": True}, "max_iter: must be a positive integer"),
        ({"key": "  "}, "key: must be a non-empty string"),
        ({"until": "node_id"}, "key and until must name different row fields"),
        ({"attempt_seconds": [40]}, "list of two positive numbers"),
        ({"attempt_seconds": [40, 80, 120]}, "list of two positive numbers"),
        ({"attempt_seconds": ["40", 80]}, "each deadline must be a number"),
        ({"attempt_seconds": [True, 80]}, "each deadline must be a number"),
        ({"attempt_seconds": [0, 80]}, "finite and positive"),
        ({"attempt_seconds": [40, -1]}, "finite and positive"),
        ({"attempt_seconds": [float("inf"), 80]}, "finite and positive"),
        ({"attempt_seconds": [float("nan"), 80]}, "finite and positive"),
        ({"inputs": ["TopicStrings"]}, "inputs: not permitted"),
    ],
)
def test_a_keyed_repeat_with_an_invalid_field_is_refused(
    updates: dict, message: str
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
    repeat = read_workflow(doc).ops[0]
    assert isinstance(repeat, RepeatOp)
    assert not repeat.keyed
    assert repeat.times == 2
    dumped = repeat.model_dump()
    assert "key" not in dumped
    assert "until" not in dumped
    assert "attempt_seconds" not in dumped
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
    repeat = read_workflow(doc).ops[0]
    assert isinstance(repeat, RepeatOp)
    assert repeat.max_iter == 3


def test_a_keyed_submission_fails_explicitly_before_scheduling() -> None:
    with pytest.raises(
        ValueError,
        match="RepeatOp 'Updated' runs one loop per keyed row, which this server"
        " cannot execute yet",
    ):
        parse_yaml_payload(_approved())


def test_a_times_null_only_form_is_refused() -> None:
    doc = {
        "ops": [
            {
                "id": "R",
                "op": "RepeatOp",
                "times": None,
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
        ],
    }
    with pytest.raises(ValueError, match="times: Field required"):
        read_workflow(doc)


def test_json_round_trip_keeps_the_row_fields() -> None:
    repeat = read_workflow(_payload()).ops[0]
    assert isinstance(repeat, RepeatOp)
    dumped = json.loads(repeat.model_dump_json())
    assert dumped["key"] == "node_id"
    assert dumped["until"] == "accepted"
    assert dumped["attempt_seconds"] == [40.0, 80.0]
    assert RepeatOp.model_validate(dumped).keyed
