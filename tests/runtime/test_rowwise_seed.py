"""A rowwise chat op binds a per-row seed column into its data spec."""

from collections.abc import Callable
from typing import Any

import pytest
import yaml

from lumilake_server.data_specs import NodeRead
from lumilake_server.graphs import Graph
from lumilake_server.ops import LLMChatOp
from lumilake_server.ops.entries import ChatOpEntry
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.native import (
    native_payload,
    read_native_graph,
    read_native_payload,
)
from tests.support.workflows import build_runtime_graph_from_yaml

_WORKFLOW = yaml.safe_load("""
name: seeded-chat
inputs: {Q: [Q1, Q2]}
ops:
- {id: Seeds, op: LambdaOp, inputs: [Q], fn_name: seeds, mode: row,
   code: "def seeds(c):\\n    return len(c[0])\\n"}
- {id: Answer, op: LLMChatOp, inputs: [Seeds], config: {model: m},
   messages: [{role: user, content: placeholder}], rowwise_template: "{q}",
   rowwise_columns: [{label: q, node: Q}],
   rowwise_seed: {node: Seeds, path: items.output}}
outputs: [{name: answer, ref: Answer}]
""")


def _load_native(seed: dict[str, Any]) -> Graph:
    """The graph a workflow builds with the chat op's seed replaced."""
    payload = yaml.safe_load(yaml.safe_dump(_WORKFLOW))
    parsed = next(iter(parse_yaml_payload(payload).values()))
    payload_ops = {
        op_id: (
            {**native_payload(entry), "rowwise_seed": seed}
            if isinstance(entry, ChatOpEntry)
            else native_payload(entry)
        )
        for op_id, entry in parsed.ops.items()
    }
    return Graph.from_entries(
        read_native_graph(
            read_native_payload(
                {"graph": payload_ops, "inputs": parsed.inputs}, "workflow"
            )
        )
    )


def _build(mutate: Callable[[dict[str, Any]], None]) -> Any:
    payload = yaml.safe_load(yaml.safe_dump(_WORKFLOW))
    mutate(payload)
    nodes = build_runtime_graph_from_yaml(payload).nodes
    (node_id,) = [node_id for node_id in nodes if "Answer" in node_id]
    return nodes[node_id]


def _on_an_api_backend(payload: dict[str, Any]) -> None:
    payload["ops"][1]["config"].update(
        api={"url": "https://llm.example/v1", "authorization": "Bearer t"}
    )


@pytest.mark.parametrize(
    "mutate, task_type",
    [(lambda payload: None, "inference"), (_on_an_api_backend, "api")],
)
def test_rowwise_seed_lowers_to_task_seeds(
    mutate: Callable[[dict[str, Any]], None], task_type: str
) -> None:
    node = _build(mutate)
    assert node.task_type == task_type
    assert node.data_spec.model_dump(exclude_none=True)["seeds"] == {
        "node": next(dep for dep in node.dependencies if "Seeds" in dep),
        "path": "value.items.value",
    }


def test_rowwise_seed_from_a_literal_input_is_inlined() -> None:
    def seed_from_input(payload: dict[str, Any]) -> None:
        payload["inputs"] = {"Q": ["Q1", "Q2"], "S": ["7", ""]}
        payload["ops"][1]["inputs"] = ["S"]
        payload["ops"][1]["rowwise_seed"] = {"node": "S"}

    node = _build(seed_from_input)
    assert node.data_spec.model_dump(exclude_none=True)["seeds"] == [7, None]


def _seed_from_a_format(payload: dict[str, Any]) -> None:
    payload["ops"].insert(0, {"id": "Text", "op": "FormatOp", "template": "{q}"})
    payload["ops"][2]["rowwise_seed"] = {"node": "Text", "path": "items.output"}
    payload["ops"][2]["inputs"].append("Text")


def _seed_from_a_text_chat(payload: dict[str, Any]) -> None:
    payload["ops"].insert(
        0,
        {
            "id": "Text",
            "op": "LLMChatOp",
            "config": {"model": "m"},
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    payload["ops"][2]["rowwise_seed"] = {"node": "Text", "path": "items.output"}
    payload["ops"][2]["inputs"].append("Text")


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda p: p["ops"][1].pop("rowwise_template"), "rowwise_template"),
        (lambda p: p["ops"][1]["config"].update(num_beams=3), "num_beams"),
        (lambda p: p["ops"][1]["inputs"].remove("Seeds"), "in the op's inputs"),
        (_seed_from_a_format, "one value per row"),
        (_seed_from_a_text_chat, "one value per row"),
    ],
)
def test_rowwise_seed_refused(
    mutate: Callable[[dict[str, Any]], None], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _build(mutate)


def test_native_seed_carries_its_two_keys_and_ignores_the_rest() -> None:
    parsed = next(iter(parse_yaml_payload(_WORKFLOW).values()))
    chat = next(op for op in parsed.ops.values() if op.op == "LLMChatOp")
    assert isinstance(chat, ChatOpEntry)
    seed = chat.rowwise_seed
    assert isinstance(seed, NodeRead)
    producer = seed.node
    graph = _load_native({"node": producer, "path": None, "extra": 1})
    op = next(op for op in graph.iter_ops(LLMChatOp) if "Answer" in op.id)
    assert op.spec.rowwise_seed is not None
    assert op.spec.rowwise_seed == NodeRead(node=producer)


def test_native_seed_refuses_a_blank_node() -> None:
    with pytest.raises(ValueError, match="must be a non-empty string"):
        _load_native({"node": " ", "path": ""})
