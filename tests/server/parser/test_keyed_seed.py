"""A key-form seed on a YAML op lowers to a generated row LambdaOp.

The generated function is the keyed-seed PRF the runtime computes; the reader
binds its whole output as the seed column, and a Lambda step tags the plan
entry that reads the key.
"""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from lumilake_server import paths
from lumilake_server.data_specs import (
    ExpandOnEmpty,
    KeySeed,
    NodeRead,
    PythonMode,
    ReduceOnFail,
)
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
    SAMPLE_FN_NAME,
    SAMPLE_SEED_LABEL,
    SEED_FN_NAME,
    keyed_seed,
    rewrite_native_keys,
    seed_entry,
    seed_op_id,
)
from lumilake_server.parser.native import (
    native_payload,
    read_native_graph,
    read_native_payload,
)
from lumilake_server.runtime import python_step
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
    assert [fn((row,)) for row in _COLUMN] == documented_seed(keys)
    assert [fn((row,)) for row in reversed(_COLUMN)] == documented_seed(keys[::-1])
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
    text = documented_seed(["7"])[0]
    number = documented_seed([7])[0]
    assert fn(("7",)) == text != number
    # A repeated key over the rows one task sees fails unless it is shared.
    results = {"Cases": [{"output": json.dumps(row)} for row in _ROWS]}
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


def test_a_sample_refusal_keeps_a_percent_in_its_names() -> None:
    """A ``%`` in the op id or a column label reaches the message, not the format."""
    renamed = _sampled(3)
    renamed["ops"][1]["id"] = "Ask%d"
    column = _sampled(3)
    column["ops"][1]["rowwise_columns"][0] = {
        "label": "q%d",
        "node": "Cases",
        "path": "items.output.question",
    }
    for payload, cell, message in (
        (renamed, {"question": "q"}, r"Ask%d' has no row key at case_id"),
        (column, {"case_id": "c1"}, r"has no value for 'q%d'"),
        (renamed, {"case_id": None, "question": "q"}, r"Ask%d' has a null row key"),
    ):
        entry = _fan_out(payload)
        fn = lambda_runtime.materialize(entry.code, entry.fn_name)
        with pytest.raises(ValueError, match=message):
            fn((json.dumps(cell),))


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
    assert list(out).index(seed_id) < list(out).index(chat_id)
    assert out[chat_id]["rowwise_seed"] == {"node": seed_id, "path": "items.output"}
    # The rewritten graph passes the typed reader and builds.
    Graph.from_entries(
        read_native_graph(
            read_native_payload({"graph": {k: v for k, v in out.items()}}, "workflow")
        )
    )
    # The native graph's key form needs no ``config`` to reach its model, which
    # validates the written one; a bad config is the typed reader's to refuse.
    for entry, match in [
        ({**keyed, "config": {"model": "m", "nonsense": 1}}, "nonsense"),
        ({**keyed, "config": ""}, "config"),
    ]:
        with pytest.raises(ValueError):
            read_native_graph(
                read_native_payload({"graph": {**native, chat_id: entry}}, "workflow")
            )
    with pytest.raises(ValueError, match="already holds"):
        rewrite_native_keys(
            {**native, seed_op_id(chat_id, NATIVE_SCOPE): {}, chat_id: keyed},
            job_seed=7,
        )
    # An op that names no kind is the typed reader's to refuse, not this pass's.
    untyped = {"_inputs": [], "_max_iter": None, "data": ["{}"]}
    assert rewrite_native_keys({"op": untyped}, job_seed=7) == {"op": untyped}


def test_an_unseeded_native_chat_keeps_the_reader_s_config_error() -> None:
    """A plain native chat's bad config is the typed reader's to report, with its
    field path, not the seed rewrite's to trip over."""
    native = {
        "graph": {
            "Cases": {"_id": "Cases", "_op": "DataOp", "_inputs": [], "data": ["{}"]},
            "Answer": {
                "_id": "Answer",
                "_op": "LLMChatOp",
                "_inputs": ["Cases"],
                "config": {"model": "m", "foo": 1},
                "messages": "{}",
                "rowwise_template": "{q}",
                "rowwise_columns": [{"label": "q", "node": "Cases"}],
            },
        }
    }
    with pytest.raises(ValueError) as exc:
        read_native_graph(read_native_payload(native, "workflow"))
    assert "config.foo: Unexpected keyword argument" in str(exc.value)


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
        with pytest.raises(ValueError, match=r"exactly 2 parameter\(s\)"):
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


def _seeded_chat(**seed: Any) -> dict[str, Any]:
    """A chat whose key form is ``seed``, over a workflow input ``Cases``."""
    chat = copy.deepcopy(_ANSWER)
    chat["inputs"] = ["Cases"]
    chat["rowwise_columns"] = [{"label": "question", "node": "Cases"}]
    chat["rowwise_seed"] = seed
    return chat


def test_a_key_node_that_is_a_workflow_input_need_not_be_listed() -> None:
    """A key read from a workflow input builds without being in the op's inputs."""
    chat = _seeded_chat(key={"node": "Cases", "path": "items.output.case_id"})
    chat["inputs"] = []
    payload = {"seed": 7, "inputs": {"Cases": _COLUMN}, "ops": [chat]}
    parsed = next(iter(parse_yaml_payload(payload).values()))
    seed_entry = next(
        entry
        for entry in parsed.ops.values()
        if isinstance(entry, LambdaOpEntry) and entry.fn_name == SEED_FN_NAME
    )
    cases_id = next(
        op_id for op_id, entry in parsed.ops.items() if entry.op == "InputOp"
    )
    assert seed_entry.inputs == [cases_id]


def test_an_unknown_key_node_names_the_unknown_id() -> None:
    """A key that names no id is refused as unknown, not as unlisted."""
    chat = _seeded_chat(key={"node": "Nope", "path": "items.output.case_id"})
    payload = {"seed": 7, "ops": [_payload()["ops"][0], chat]}
    with pytest.raises(ValueError, match="seed references unknown id 'Nope'"):
        parse_yaml_payload(payload)


def test_a_plain_seed_producer_is_listed_among_the_chat_inputs() -> None:
    """A column-form seed's producer is declared on the chat entry too."""
    cases = {"id": "Cases", "op": "DataOp", "inputs": [], "data": _COLUMN}
    seeds = {
        "id": "Seeds",
        "op": "DataOp",
        "inputs": [],
        "data": [json.dumps(3), json.dumps(4)],
    }
    chat = copy.deepcopy(_ANSWER)
    chat["inputs"] = ["Cases", "Seeds"]
    chat["rowwise_columns"] = [{"label": "question", "node": "Cases"}]
    chat["rowwise_seed"] = {"node": "Seeds", "path": ""}
    parsed = next(iter(parse_yaml_payload({"ops": [cases, seeds, chat]}).values()))
    chat_entry = next(
        entry for entry in parsed.ops.values() if isinstance(entry, ChatOpEntry)
    )
    seeds_id = make_id("yaml_workflow", "data", "Seeds")
    assert seeds_id in chat_entry.inputs


def test_a_malformed_seed_names_its_stray_field() -> None:
    """A seed reports the form it named, at the field the user wrote."""
    cases = {"id": "Cases", "op": "DataOp", "inputs": [], "data": _COLUMN}
    chat = copy.deepcopy(_ANSWER)
    chat["rowwise_seed"] = {
        "key": {"node": "Cases", "path": "items.output.case_id"},
        "node": "X",
    }
    with pytest.raises(ValueError) as chat_exc:
        parse_yaml_payload({"ops": [cases, chat]})
    # The stray `node` sits beside `key`, not under it.
    assert "rowwise_seed.node: Extra inputs are not permitted" in str(chat_exc.value)
    assert "NodeRead" not in str(chat_exc.value)
    draw = {
        "id": "Draw",
        "op": "LambdaOp",
        "inputs": ["Cases"],
        "fn_name": "draw",
        "code": "def draw(row, seed):\n    return '%d' % seed\n",
        "seed": {"key": _KEY, "node": "X"},
    }
    with pytest.raises(ValueError) as lambda_exc:
        parse_yaml_payload({"ops": [cases, draw]})
    assert "seed.node: Extra inputs are not permitted" in str(lambda_exc.value)
    assert "NodeRead" not in str(lambda_exc.value)


def _sampled(samples: int, **config: Any) -> dict[str, Any]:
    answer = copy.deepcopy(_ANSWER)
    answer["config"] = {"model": "m", "n": samples, **config}
    answer["rowwise_columns"].append(
        {"label": "case_id", "node": "Cases", "path": "items.output.case_id"}
    )
    cases = {"id": "Cases", "op": "DataOp", "inputs": [], "data": _COLUMN}
    return {"seed": 7, "ops": [cases, answer]}


def _fan_out(payload: dict[str, Any]) -> LambdaOpEntry:
    parsed = next(iter(parse_yaml_payload(payload).values()))
    return next(
        entry
        for entry in parsed.ops.values()
        if isinstance(entry, LambdaOpEntry) and entry.fn_name == SAMPLE_FN_NAME
    )


def _sample_cells(payload: dict[str, Any]) -> list[dict[str, Any]]:
    entry = _fan_out(payload)
    fn = lambda_runtime.materialize(entry.code, entry.fn_name)
    return [item for cell in _COLUMN for item in fn((cell,))]


def test_a_sample_per_row_draws_the_documented_pair() -> None:
    """Two parses of one payload give sample j of every key the same seed."""
    cells = _sample_cells(_sampled(2))
    keys = [row["case_id"] for row in _ROWS]
    assert [item[SAMPLE_SEED_LABEL] for item in cells] == documented_seed(
        keys, samples=2
    )
    assert [item[SAMPLE_SEED_LABEL] for item in cells] == [
        item[SAMPLE_SEED_LABEL] for item in _sample_cells(_sampled(2))
    ]


def test_raising_the_sample_count_keeps_the_earlier_seeds() -> None:
    """Samples 0 and 1 of every key keep their seeds when n goes from 2 to 3."""
    keys = [row["case_id"] for row in _ROWS]
    two = [item[SAMPLE_SEED_LABEL] for item in _sample_cells(_sampled(2))]
    three = [item[SAMPLE_SEED_LABEL] for item in _sample_cells(_sampled(3))]
    assert three[::3] + three[1::3] == two[::2] + two[1::2]
    assert three == documented_seed(keys, samples=3)


def test_two_keys_never_share_a_sample_seed() -> None:
    """Two distinct keys draw disjoint seeds across all their samples."""
    cells = _sample_cells(_sampled(3))
    first_key = [item[SAMPLE_SEED_LABEL] for item in cells[0:3]]
    second_key = [item[SAMPLE_SEED_LABEL] for item in cells[3:6]]
    assert len(set(first_key + second_key)) == 6


def test_a_sample_chat_reads_every_column_from_the_fan_out() -> None:
    """n > 1 rewires the chat op's columns and seed to the fan-out node."""
    parsed = next(iter(parse_yaml_payload(_sampled(3)).values()))
    fan_out = next(
        entry.id
        for entry in parsed.ops.values()
        if isinstance(entry, LambdaOpEntry) and entry.fn_name == SAMPLE_FN_NAME
    )
    answer = next(
        entry for entry in parsed.ops.values() if isinstance(entry, ChatOpEntry)
    )
    assert answer.rowwise_seed == NodeRead(
        node=fan_out, path=(paths.WHOLE_OUTPUT + SAMPLE_SEED_LABEL).as_dotted()
    )
    assert {column.node for column in answer.rowwise_columns or []} == {fan_out}
    assert answer.config.n is None


def test_a_native_sample_count_keys_each_sample() -> None:
    """A native key form with n > 1 builds the fan-out and drops the request's n."""
    native = next(iter(parse_yaml_payload(_payload()).values())).ops
    chat_id = next(
        op_id for op_id, entry in native.items() if isinstance(entry, ChatOpEntry)
    )
    cases_id = next(op_id for op_id, entry in native.items() if entry.op == "DataOp")
    sampled = {
        **native_payload(native[chat_id]),
        "config": {"model": "m", "n": 3},
        "rowwise_columns": [
            {"label": "question", "node": cases_id, "path": "items.output.question"},
            {"label": "case_id", "node": cases_id, "path": "items.output.case_id"},
        ],
        "rowwise_seed": {"key": {**_KEY, "node": cases_id}, "pairing": "shared"},
    }
    graph = {op_id: native_payload(entry) for op_id, entry in native.items()}
    out = rewrite_native_keys({**graph, chat_id: sampled}, job_seed=7)
    fan_out = next(key for key in out if key not in graph)
    assert out[fan_out]["mode"] == "expand"
    assert out[chat_id]["config"] == {"model": "m"}
    assert out[chat_id]["rowwise_seed"] == {
        "node": fan_out,
        "path": (paths.WHOLE_OUTPUT + SAMPLE_SEED_LABEL).as_dotted(),
    }
    assert {column["node"] for column in out[chat_id]["rowwise_columns"]} == {fan_out}
    fn = lambda_runtime.materialize(out[fan_out]["_code"], out[fan_out]["fn_name"])
    keys = [row["case_id"] for row in _ROWS]
    cells = [item for cell in _COLUMN for item in fn((cell,))]
    assert [item[SAMPLE_SEED_LABEL] for item in cells] == documented_seed(
        keys, op_id=chat_id, samples=3
    )


def test_a_sample_count_needs_local_node_columns() -> None:
    """n > 1 with API mode or a literal column is refused, naming the op."""
    api = _sampled(2)
    api["ops"][1]["config"]["api"] = {"url": "https://x/v1"}
    literal = _sampled(2)
    literal["ops"][1]["rowwise_columns"].append(
        {"label": "tone", "data": {"type": "list", "items": ["a"]}}
    )
    for payload, match in (
        (api, "rowwise_seed is available only for local vLLM"),
        (literal, "Answer' config.n > 1 needs node columns"),
    ):
        with pytest.raises(ValueError, match=match):
            parse_yaml_payload(payload)


def test_a_sample_count_needs_a_column_binding_the_key() -> None:
    """A keyed chat whose columns read no node the key is on is refused, naming
    the id the user wrote rather than its internal one."""
    sampled = _sampled(2)
    sampled["ops"].insert(
        1, {"id": "Cases2", "op": "DataOp", "inputs": [], "data": _COLUMN}
    )
    sampled["ops"][2]["rowwise_columns"] = [
        {"label": "question", "node": "Cases2", "path": "items.output.question"},
        {"label": "case_id", "node": "Cases2", "path": "items.output.case_id"},
    ]
    with pytest.raises(ValueError, match="no rowwise column binds it") as exc:
        parse_yaml_payload(sampled)
    assert "reads 'Cases'" in str(exc.value)


def test_a_column_labelled_like_the_sample_seed_is_refused() -> None:
    """A user column under the fan-out's seed label is refused, naming the op."""
    sampled = _sampled(2)
    sampled["ops"][1]["rowwise_columns"].append(
        {"label": SAMPLE_SEED_LABEL, "node": "Cases", "path": "items.output.case_id"}
    )
    with pytest.raises(
        ValueError, match="Answer' config.n > 1 labels a rowwise column"
    ):
        parse_yaml_payload(sampled)


def test_a_whole_cell_column_hands_the_fan_out_the_raw_cell(
    tmp_path: Path,
) -> None:
    """The task's own read path hands the fan-out a whole-cell column as it
    stands, so the chat renders the cell's text, as n = 1 does."""
    sampled = _sampled(3)
    sampled["ops"][1]["rowwise_columns"][0] = {"label": "whole", "node": "Cases"}
    spec = _runtime_graph(sampled)
    fan_out = next(
        node
        for node in spec.nodes.values()
        if getattr(node.data_spec, "fn_name", None) == SAMPLE_FN_NAME
    )
    plan = fan_out.data_spec.plan
    assert [entry.whole for entry in plan] == [True]
    mount = tmp_path / "lumilake-runtime.py"
    mount.write_bytes(python_step.runtime_blob().body)
    namespace: dict[str, Any] = {}
    code = python_step.wrapper_source(
        "fan-out",
        SAMPLE_FN_NAME,
        fan_out.data_spec.code or "",
        plan,
        ReduceOnFail.FAIL_GROUP,
        ExpandOnEmpty.DROP,
        PythonMode.EXPAND,
    ).replace(python_step.TASK_RUNTIME_MOUNT, str(mount))
    exec(code, namespace)
    items = namespace["main"]({})["items"]
    # Each sample of every cell carries the cell's own JSON text, not a decoded copy.
    rendered = [item["output"]["whole"] for item in items]
    assert len(rendered) == len(_COLUMN) * 3
    assert rendered[::3] == _COLUMN


def test_a_sample_count_must_be_at_least_one() -> None:
    """A sub-1 n is refused, naming the op."""
    payload = _sampled(2)
    payload["ops"][1]["config"]["n"] = 0
    with pytest.raises(ValueError, match="n must be at least 1"):
        parse_yaml_payload(payload)


@pytest.mark.parametrize("samples", ["3", True])
def test_a_sample_count_must_be_an_integer(samples: Any) -> None:
    """A quoted or boolean n is refused rather than coerced or run once."""
    payload = _sampled(2)
    payload["ops"][1]["config"]["n"] = samples
    with pytest.raises(ValueError, match="config.n: Input should be a valid integer"):
        parse_yaml_payload(payload)


def test_a_sample_seed_is_the_runtime_prf_of_its_pair() -> None:
    """Each generated sample seed equals the runtime PRF over ``[key, j]``."""
    entry = _fan_out(_sampled(3))
    fn = lambda_runtime.materialize(entry.code, entry.fn_name)
    items = [item for cell in _COLUMN for item in fn((cell,))]
    keys = [row["case_id"] for row in _ROWS]
    drawn = [
        keyed_seed(7, "Answer", None, [key, sample])
        for key in keys
        for sample in range(3)
    ]
    assert [item[SAMPLE_SEED_LABEL] for item in items] == drawn


def test_a_generated_seed_is_pinned_for_yaml_and_native() -> None:
    """The draw is byte-identical to the documented formula for concrete rows."""
    payload = _payload()
    entry = _seed_entry(payload)
    fn = lambda_runtime.materialize(entry.code, entry.fn_name)
    drawn = [fn((row,)) for row in _COLUMN]
    assert drawn == [1484271873, 2141143122, 1484271873]
    assert drawn == documented_seed(["c1", "c2", "c1"])[: len(drawn)]
    native = {
        op_id: native_payload(entry)
        for op_id, entry in next(
            iter(parse_yaml_payload(_payload()).values())
        ).ops.items()
    }
    chat_id = next(op_id for op_id, e in native.items() if e["_op"] == "LLMChatOp")
    cases_id = next(op_id for op_id, e in native.items() if e["_op"] == "DataOp")
    keyed = {
        **native[chat_id],
        "rowwise_seed": {"key": {**_KEY, "node": cases_id}, "pairing": "shared"},
    }
    out = rewrite_native_keys({**native, chat_id: keyed}, job_seed=7)
    generated = next(v for v in out.values() if v.get("fn_name") == SEED_FN_NAME)
    native_fn = lambda_runtime.materialize(generated["_code"], generated["fn_name"])
    assert [native_fn((row,)) for row in _COLUMN] == drawn
