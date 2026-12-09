"""A key-form seed on a YAML op lowers to a generated row LambdaOp.

The generated function is the keyed-seed PRF the runtime computes; the reader
binds its whole output as the seed column, and a Lambda step tags the plan
entry that reads the key.
"""

import copy
import json
from typing import Any

import pytest

from lumilake_server.data_specs import KeySeed, NodeRead
from lumilake_server.dynamic.driver import build_round
from lumilake_server.dynamic.template import DriverTemplate, plan_for_round
from lumilake_server.graphs import Graph
from lumilake_server.ops.entries import (
    ChatOpEntry,
    DataOpEntry,
    LambdaOpEntry,
    OpType,
)
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.common import make_id
from lumilake_server.parser.keyed_seed import (
    NATIVE_SCOPE,
    SEED_FN_NAME,
    rewrite_native_keys,
    seed_entry,
    seed_op_id,
)
from lumilake_server.parser.native import native_payload, read_native_graph
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from lumilake_server.utils import lambda_runtime
from tests.support.seeds import documented_seed

_ROWS = [
    {"case_id": c, "question": q} for c, q in [("c1", "q1"), ("c2", "q2"), ("c1", "q3")]
]
_COLUMN = [json.dumps(row) for row in _ROWS]
_KEY = {"node": "Cases", "path": "items.output.case_id"}
_ANSWER: dict[str, Any] = {
    "id": "Answer",
    "op": "LLMChatOp",
    "inputs": ["Cases"],
    "config": {"model": "m"},
    "messages": [{"role": "user", "content": "placeholder"}],
    "rowwise_template": "{question}",
    "rowwise_columns": [{"label": "question", "node": "Cases"}],
    "rowwise_seed": {"key": _KEY, "pairing": "shared"},
}


def _payload() -> dict[str, Any]:
    cases = {"id": "Cases", "op": "DataOp", "inputs": [], "data": _COLUMN}
    return {"seed": 7, "ops": [cases, copy.deepcopy(_ANSWER)]}


def _graph(payload: dict[str, Any]) -> Graph:
    return Graph.from_entries(next(iter(parse_yaml_payload(payload).values())))


def _runtime_graph(payload: dict[str, Any]) -> Any:
    return RuntimeGraphBuilder().build(_graph(payload).compile())


def _seed_entry(payload: dict[str, Any]) -> LambdaOpEntry:
    parsed = next(iter(parse_yaml_payload(payload).values()))
    return next(
        entry
        for entry in parsed.ops.values()
        if isinstance(entry, LambdaOpEntry) and entry.fn_name == SEED_FN_NAME
    )


def _chat_entry(payload: dict[str, Any]) -> ChatOpEntry:
    parsed = next(iter(parse_yaml_payload(payload).values()))
    return next(
        entry for entry in parsed.ops.values() if isinstance(entry, ChatOpEntry)
    )


def _round_build(body: dict[str, Any], results: dict[str, Any]) -> Any:
    """Build one round over ``body``, with ``results`` as the run's node values."""
    template = DriverTemplate.model_validate(
        {"first": body, "next": body, "stop_when_empty": "x"}
    )
    plan = plan_for_round(template, 2)
    return build_round(
        plan.ops,
        node_registry={
            ref: DataOpEntry(id=ref, op=OpType.DATA, data=[]) for ref in results
        },
        round_index=2,
        goal="g",
        observations=[],
        topology=[],
        preview_width=50,
        model="m",
        max_tokens=10,
        temperature=0.1,
        results=results,
        job_seed=7,
        include_proposer=False,
        rows=3,
    )


def test_the_parsed_step_draws_the_documented_seed_by_key() -> None:
    """The generated row function draws the documented seed per key."""
    payload = _payload()
    generated_entry = _seed_entry(payload)
    fn = lambda_runtime.materialize(generated_entry.code, generated_entry.fn_name)
    keys = [row["case_id"] for row in _ROWS]
    assert [fn((row,)) for row in _COLUMN] == documented_seed(
        keys, seed=7, op_id="Answer", round_number=None
    )
    assert [fn((row,)) for row in reversed(_COLUMN)] == documented_seed(
        keys[::-1], seed=7, op_id="Answer", round_number=None
    )
    # A repeated key draws the same seed, because the chat's pairing is shared.
    assert fn((_COLUMN[0],)) == fn((_COLUMN[2],))
    # The seed step runs once per row rather than emitting a whole list.
    assert _runtime_graph(payload).list_lambda_cardinality_nodes() == set()
    # The chat reads the generated node's whole output.
    assert _chat_entry(payload).rowwise_seed == NodeRead(
        node=generated_entry.id, path="items.output"
    )
    # Text that is not JSON object or array text is the key as it stands.
    op = seed_entry(
        "Answer",
        "LLMChatOp",
        KeySeed.model_validate({"key": {"node": "Cases", "path": "items.output"}}),
        "Cases",
        7,
        None,
        "yaml_workflow",
    )
    fn = lambda_runtime.materialize(op.code, op.fn_name)
    text = documented_seed(["7"], seed=7, op_id="Answer", round_number=None)[0]
    number = documented_seed([7], seed=7, op_id="Answer", round_number=None)[0]
    assert fn(("7",)) == text != number
    # A round draws from its rendered op id and its round number.
    results = {"Cases": [{"output": json.dumps(row)} for row in _ROWS]}
    build = _round_build({"ops": [{**_ANSWER, "id": "Answer{{round}}"}]}, results)
    cells = build.graph.inputs["Cases"]
    generated = next(
        entry
        for entry in build.graph.ops.values()
        if isinstance(entry, LambdaOpEntry) and entry.fn_name == SEED_FN_NAME
    )
    fn = lambda_runtime.materialize(generated.code, generated.fn_name)
    assert [fn((cell,)) for cell in cells] == documented_seed(
        ["c1", "c2", "c1"], seed=7, op_id="Answer1", round_number=2
    )
    # A repeated key over the rows one task sees fails unless it is shared.
    unique = _round_build(
        {"ops": [{**_ANSWER, "rowwise_seed": {"key": _KEY}}]}, results
    )
    step = next(
        entry
        for entry in unique.graph.ops.values()
        if isinstance(entry, LambdaOpEntry) and entry.fn_name == SEED_FN_NAME
    )
    duplicate = lambda_runtime.materialize(step.code, step.fn_name)
    duplicate((_COLUMN[0],))
    with pytest.raises(ValueError, match="rows 0 and 1 of this task share a key"):
        duplicate((_COLUMN[2],))
    literal = _payload()
    literal["ops"][1]["rowwise_seed"] = {"key": _KEY, "pairing": "paired"}
    with pytest.raises(ValueError, match="pairing: Input should be 'unique'"):
        parse_yaml_payload(literal)


def test_the_key_form_is_refused() -> None:
    """A row with no key or a null key fails, as does a seed that fits no field."""
    bad, null = _payload(), _payload()
    bad["ops"][1]["id"] = "50%sale"
    for payload, cell, message in (
        (_payload(), {"question": "q"}, "has no row key in .*case_id"),
        (null, {"case_id": None}, "has a null row key in .*case_id"),
        (bad, {"question": "q"}, "50%sale' has no row key"),
    ):
        entry = _seed_entry(payload)
        fn = lambda_runtime.materialize(entry.code, entry.fn_name)
        with pytest.raises(ValueError, match=message):
            fn((json.dumps(cell),))
    missing, api = _payload(), _payload()
    missing["ops"][1].pop("rowwise_template")
    api["ops"][1]["config"]["api"] = {"url": "x"}
    for payload, match in ((missing, "rowwise"), (api, "API")):
        with pytest.raises(ValueError, match=match):
            _graph(payload)


def test_a_native_graph_builds_each_seed_form_through_its_model() -> None:
    """A native key form adds its row function ahead of the op reading it."""
    native = {
        op_id: native_payload(entry)
        for op_id, entry in next(
            iter(parse_yaml_payload(_payload()).values())
        ).ops.items()
    }
    chat_id = next(k for k, v in native.items() if v["_op"] == "LLMChatOp")
    cases_id = next(k for k, v in native.items() if v["_op"] == "DataOp")
    keyed = {
        **native[chat_id],
        "rowwise_seed": {"key": {**_KEY, "node": cases_id}, "pairing": "shared"},
    }
    out = rewrite_native_keys({**native, chat_id: keyed}, job_seed=7)
    # The native path names the generated op through the same id derivation
    # the lowering uses, so the graph key is not the generated id.
    seed_id = next(key for key in out if key not in native)
    assert out[seed_id]["mode"] == "row"
    assert out[seed_id]["_seed_step"] is True
    assert list(out).index(seed_id) < list(out).index(chat_id)
    assert out[chat_id]["rowwise_seed"] == {"node": seed_id, "path": "items.output"}
    # The rewritten graph passes the typed reader and builds.
    Graph.from_entries(
        read_native_graph({"graph": {k: v for k, v in out.items()}}, job_seed=7)
    )
    # The native graph's key form needs no ``config`` to reach its model, which
    # validates the written one; a bad config is the typed reader's to refuse.
    for entry, match in [
        ({**keyed, "config": {"model": "m", "nonsense": 1}}, "nonsense"),
        ({**keyed, "config": ""}, "config"),
    ]:
        with pytest.raises(ValueError):
            read_native_graph({"graph": {**native, chat_id: entry}}, job_seed=7)
    with pytest.raises(ValueError, match="already holds"):
        rewrite_native_keys(
            {**native, seed_op_id(chat_id, NATIVE_SCOPE): {}, chat_id: keyed},
            job_seed=7,
        )
    # An op that names no kind is the typed reader's to refuse, not this pass's.
    untyped = {"_inputs": [], "_max_iter": None, "data": ["{}"]}
    assert rewrite_native_keys({"op": untyped}, job_seed=7) == {"op": untyped}


def test_a_row_lambda_takes_a_seeded_key_form() -> None:
    """A row Lambda's ``seed`` form binds a generated seed node ahead of it."""
    draw: dict[str, Any] = {"id": "Draw", "op": "LambdaOp", "inputs": ["Cases"]}
    draw["fn_name"] = "draw"
    draw["code"] = "def draw(row, seed):\n    return '%d' % seed\n"
    draw["seed"] = {"key": _KEY}
    cases = {"id": "Cases", "op": "DataOp", "inputs": [], "data": _COLUMN}
    payload: dict[str, Any] = {"seed": 7, "ops": [cases, draw]}
    parsed = next(iter(parse_yaml_payload(payload).values()))
    seed_id = next(
        op_id
        for op_id, entry in parsed.ops.items()
        if isinstance(entry, LambdaOpEntry) and entry.fn_name == SEED_FN_NAME
    )
    draw_id = make_id("yaml_workflow", "lambda", "Draw")
    draw_entry = parsed.ops[draw_id]
    assert isinstance(draw_entry, LambdaOpEntry)
    assert draw_entry.seed == NodeRead(node=seed_id, path="items.output")
    with pytest.raises(ValueError, match="seed is available in modes"):
        parse_yaml_payload({"ops": [cases, {**draw, "mode": "list"}]})
    with pytest.raises(ValueError, match="seed: key: Field required"):
        parse_yaml_payload({"ops": [cases, {**draw, "seed": {"node": "Cases"}}]})
    for code in ("def draw(row):\n    return row[0]\n", "lambda row: row[0]"):
        with pytest.raises(ValueError, match="exactly 2 parameters"):
            _graph({"ops": [cases, {**draw, "code": code}]})
    node = _runtime_graph(payload).nodes[draw_id]
    assert [
        entry.get("role")
        for entry in node.data_spec.model_dump(exclude_none=True)["plan"]
    ] == [
        None,
        "seed",
    ]
    # No op type emits the ``seed`` prefix, so a user op named like it builds on.
    named = {"id": "Answer__seed", "op": "LambdaOp", "inputs": []}
    named.update({"fn_name": "p", "code": "def p(row):\n    return row\n"})
    payload = _payload()
    payload["ops"].append(named)
    built = next(iter(parse_yaml_payload(payload).values())).ops
    generated = built[make_id("yaml_workflow", "seed", "Answer")]
    named_entry = built[make_id("yaml_workflow", "lambda", "Answer__seed")]
    assert isinstance(generated, LambdaOpEntry)
    assert isinstance(named_entry, LambdaOpEntry)
    assert generated.fn_name == SEED_FN_NAME
    assert named_entry.fn_name == "p"
