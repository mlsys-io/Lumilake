"""A condition gates every runtime task of the op that carries it."""

from typing import Any

import pytest

from lumilake_server.data_specs import Condition
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime import runtime_manager
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.support.shard_rewrite import rewrite_shard_intent
from tests.support.workflows import compile_spec

pytestmark = pytest.mark.usefixtures("lumid_envs")

FIELD = "items.0.output"
MODEL = {"model": "m"}
CHAT = {"messages": [{"role": "user", "content": "hi"}], "config": MODEL}

GATED_OPS: dict[str, dict[str, Any]] = {
    "LambdaOp": {"fn_name": "step", "code": "def step(row):\n    return row\n"},
    "JoinOp": {"inputs": ["Src", "Src"], "by": "id"},
    "LLMChatOp": CHAT,
    "LLMCompletionOp": {"prompt": "Src", "config": MODEL},
    "LLMVisionOp": {**CHAT, "image_source": "Start"},
    "EmbeddingOp": {"input": "Src", "config": MODEL},
    "ImageGenerationOp": {"content": "Src", "config": MODEL},
    "ClassificationOp": {"query": "Src", "candidates": ["a", "b"], "config": MODEL},
    "HttpFetchOp": {"query": "Src", "url": "https://example.com/{query}"},
    "DataRetrievalOp": {
        "data_spec": {
            "type": "lumid",
            "mode": "sql",
            "template": "SELECT id FROM t WHERE id = '{id}' ORDER BY id",
            "params": [{"label": "id", "node": "Src", "path": "items.output"}],
        }
    },
}


def _when(node: str) -> dict[str, str]:
    return {"node": node, "field": FIELD, "equals": "on"}


def _source(op_id: str = "Src", read: str = "Start") -> dict[str, Any]:
    return {
        "id": op_id,
        "op": "LambdaOp",
        "inputs": [read],
        "mode": "list",
        "fn_name": "gate",
        "code": "def gate(items):\n    return list(items[0])\n",
    }


def _build(ops: list[dict[str, Any]], output: str, rows: int = 1) -> RuntimeGraph:
    document = {
        "name": "cond",
        "inputs": {"Start": ["a"] * rows},
        "ops": ops,
        "outputs": [{"name": "out", "ref": output}],
    }
    return RuntimeGraphBuilder().build(
        compile_spec(parse_yaml_payload(document)["cond"])
    )


def _node_named(graph: RuntimeGraph, part: str) -> str:
    (node_id,) = [node_id for node_id in graph.nodes if part in node_id]
    return node_id


@pytest.mark.parametrize("op", GATED_OPS)
def test_condition_gates_every_task_of_the_op(op: str) -> None:
    entry = {"id": "Step", "op": op, "inputs": ["Src"], **GATED_OPS[op]}
    graph = _build(
        [_source(), _source("Gate"), {**entry, "condition": _when("Gate")}], "Step"
    )
    gate = _node_named(graph, "_Gate_")
    source = _node_named(graph, "_Src_")
    gated = set(graph.nodes) - {gate, source}

    assert gated
    for node_id in gated:
        node = graph.nodes[node_id]
        assert node.condition == Condition(node=gate, field=FIELD, equals="on")
        assert gate in node.dependencies
    assert graph.nodes[source].condition is None


def test_a_gate_nothing_reads_still_runs() -> None:
    query = {"type": "lumid", "mode": "sql", "template": "SELECT id FROM t ORDER BY id"}
    gate = {"id": "Gate", "op": "DataRetrievalOp", "inputs": [], "data_spec": query}
    entry = {"id": "Step", "op": "LLMChatOp", "inputs": [], **CHAT}
    graph = _build([gate, {**entry, "condition": _when("Gate")}], "Step")

    assert graph.node_order == [
        _node_named(graph, "_Gate_"),
        _node_named(graph, "_Step_"),
    ]


def test_the_exported_task_carries_the_flowmesh_condition() -> None:
    entry = {"id": "Step", "op": "LLMChatOp", "inputs": [], **CHAT}
    graph = _build([_source("Gate"), {**entry, "condition": _when("Gate")}], "Step")
    gate = _node_named(graph, "_Gate_")
    (task,) = [node for node in graph.to_flowmesh_nodes() if node["name"] != gate]

    assert task["spec"]["condition"] == _when(gate)
    assert gate in task["dependsOn"]


def test_a_prefixed_graph_renames_the_gate() -> None:
    entry = {"id": "Step", "op": "LLMChatOp", "inputs": [], **CHAT}
    graph = _build([_source("Gate"), {**entry, "condition": _when("Gate")}], "Step")
    prefixed = graph.with_node_prefix("wf")
    condition = prefixed.nodes[_node_named(prefixed, "_Step_")].condition

    assert condition is not None
    assert condition.node == _node_named(prefixed, "_Gate_")


@pytest.mark.parametrize("gate", ["Gate", "$in"])
def test_each_iteration_reads_its_own_gate(gate: str) -> None:
    body = [
        _source("Gate", "$in"),
        {"id": "Step", "op": "LLMChatOp", "inputs": ["$in"], **CHAT},
    ]
    body[1]["condition"] = _when(gate)
    repeat = {
        "id": "Loop",
        "op": "RepeatOp",
        "times": 2,
        "input": "Src",
        "output": "Step",
        "body": body,
    }
    graph = _build([_source(), repeat], "Loop")
    gates = {
        "Gate": ["_Loop_1_Gate_", "_Loop_2_Gate_"],
        "$in": ["_Src_", "_Loop_1_Step_"],
    }[gate]

    for step, expected in zip(["_Loop_1_Step_", "_Loop_2_Step_"], gates, strict=True):
        condition = graph.nodes[_node_named(graph, step)].condition
        assert condition is not None
        assert condition.node == _node_named(graph, expected)


@pytest.mark.parametrize(
    "entry",
    [
        {"op": "DataOp", "data": ["a"]},
        {"op": "MessageOp", "messages": [{"role": "user", "content": "hi"}]},
        {"op": "FormatOp", "inputs": ["Start"], "template": "{x}"}
        | {"format_kwargs": {"x": "Start"}},
    ],
    ids=lambda entry: entry["op"],
)
def test_an_op_without_a_task_refuses_a_condition(entry: dict[str, Any]) -> None:
    reader = {
        "id": "Read",
        "op": "LLMChatOp",
        "inputs": ["Step"],
        "messages": [{"role": "user", "content": "Step"}],
        "config": MODEL,
    }
    with pytest.raises(ValueError, match="runs no task of its own"):
        _build(
            [_source(), {"id": "Step", **entry, "condition": _when("Src")}, reader],
            "Read",
        )


def test_a_gated_row_function_is_not_folded_into_a_prompt() -> None:
    row = {"id": "Row", "op": "LambdaOp", "inputs": ["Src"], **GATED_OPS["LambdaOp"]}
    chat = {
        "id": "Ask",
        "op": "LLMChatOp",
        "inputs": ["Row"],
        "messages": [{"role": "user", "content": "Row"}],
        "config": MODEL,
    }
    with pytest.raises(ValueError, match="carries a condition, through its message"):
        _build([_source(), {**row, "condition": _when("Src")}, chat], "Ask")


@pytest.mark.parametrize(
    ("gate", "message"),
    [("Start", "runs no task whose result"), ("Nowhere", "references unknown id")],
)
def test_a_gate_without_a_result_is_refused(gate: str, message: str) -> None:
    entry = {"id": "Step", "op": "LLMChatOp", "inputs": [], **CHAT}
    with pytest.raises(ValueError, match=message):
        _build([_source(), {**entry, "condition": _when(gate)}], "Step")


def test_a_gate_with_many_rows_cannot_gate_many_rows() -> None:
    row = {"op": "LambdaOp", **GATED_OPS["LambdaOp"]}
    gate = {"id": "Gate", "inputs": ["Start"], **row}
    step = {"id": "Step", "inputs": ["Start"], **row, "condition": _when("Gate")}
    with pytest.raises(ValueError, match="can only gate a whole task"):
        _build([gate, step], "Step", rows=2)


def test_a_conversation_column_takes_a_condition() -> None:
    chat = {
        "id": "Step",
        "op": "LLMChatOp",
        "inputs": ["Src"],
        "rowwise_messages": {"node": "Src", "path": "items.output"},
        "config": MODEL,
        "condition": _when("Src"),
    }
    graph = _build([_source(), chat], "Step")

    condition = graph.nodes[_node_named(graph, "_Step_")].condition
    assert condition is not None
    assert condition.node == _node_named(graph, "_Src_")


def test_the_serialized_op_carries_its_condition() -> None:
    entry = {
        "id": "Step",
        "op": "LLMChatOp",
        "inputs": ["Src"],
        **CHAT,
        "condition": _when("Src"),
    }
    graph = _build([_source(), entry], "Step")
    step = graph.nodes[_node_named(graph, "_Step_")]
    assert step.condition is not None
    assert step.serialize()["condition"] == {
        "node": _node_named(graph, "_Src_"),
        "field": FIELD,
        "equals": "on",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("gate", "field"),
    [
        (_source("Gate"), "value.items.0.output"),
        ({"id": "Gate", "op": "LLMChatOp", "inputs": ["Start"], **CHAT}, FIELD),
    ],
)
async def test_the_submitted_gate_reads_where_flowmesh_holds_the_result(
    gate: dict[str, Any], field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = InMemoryJobStorage()
    monkeypatch.setattr(runtime_manager, "get_job_storage", lambda: storage)
    step = _source("Step", "Start") | {"condition": _when("Gate")}
    graph = _build([gate, step], "Step")
    request = RequestInfo(request_id="r", runtime_graphs={}, data_profile_graphs={})
    spec, _, _ = await FlowmeshRuntimeManager()._build_task_spec(request, graph)
    (condition,) = [
        node["spec"]["condition"]
        for node in spec["spec"]["graph"]["nodes"]
        if "condition" in node["spec"]
    ]
    assert condition == {
        "node": _node_named(graph, "Gate"),
        "field": field,
        "equals": "on",
    }


@pytest.mark.parametrize("split_gate", [False, True])
def test_a_schedule_never_splits_a_gated_op(split_gate: bool) -> None:
    whole: dict[str, Any] = {"op": "LambdaOp", **GATED_OPS["LambdaOp"], "mode": "list"}
    chat = {
        "op": "LLMChatOp",
        **CHAT,
        "rowwise_template": "{row}",
        "rowwise_columns": [{"label": "row", "node": "Start"}],
    }
    gate, step = (chat, whole) if split_gate else (whole, chat)
    ops = [
        {"id": "Gate", "inputs": ["Start"], **gate},
        {"id": "Step", "inputs": ["Start"], **step, "condition": _when("Gate")},
    ]
    graph = _build(ops, "Step", rows=4)
    gate_id, step_id = _node_named(graph, "_Gate_"), _node_named(graph, "_Step_")

    result = rewrite_shard_intent(
        FlowmeshRuntimeManager(),
        graph,
        {
            "w1": [gate_id, step_id],
            "w2": [gate_id, step_id] if split_gate else [step_id],
        },
    )

    tasks = {node["name"]: node for node in result.nodes}
    assert (f"{gate_id}__shard_0" in tasks) is split_gate
    assert tasks[step_id]["spec"]["condition"]["node"] in tasks
    assert step_id in result.worker_assignment["w1"]
    assert step_id not in result.worker_assignment["w2"]
