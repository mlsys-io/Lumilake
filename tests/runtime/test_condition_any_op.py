"""A condition gates every op's runtime node, not only a chat."""

from typing import Any

import pytest

from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from tests.support.workflows import compile_spec

pytestmark = pytest.mark.usefixtures("lumid_envs")

_GATE = "def gate(items):\n    return list(items[0])\n"


def _doc(op: str) -> tuple[dict[str, Any], str]:
    base: dict[str, Any] = {
        "id": "Op",
        "op": op,
        "inputs": ["Src"],
        "condition": {"node": "Src", "expr": "Src == 'on'"},
    }
    match op:
        case "LambdaOp":
            entry = {
                **base,
                "fn_name": "step",
                "code": "def step(items):\n    return list(items[0])\n",
            }
        case "DataRetrievalOp":
            entry = {
                **base,
                "data_spec": {
                    "type": "lumid",
                    "mode": "sql",
                    "template": "SELECT id FROM t WHERE id = '{id}' ORDER BY id",
                    "params": [{"label": "id", "node": "Src", "path": "items.output"}],
                },
            }
        case "JoinOp":
            entry = {**base, "inputs": ["Src", "Src"], "by": "id"}
        case "LLMCompletionOp":
            entry = {**base, "prompt": "Src", "config": {"model": "m"}}
        case "LLMVisionOp":
            entry = {
                **base,
                "image_source": "Start",
                "messages": [{"role": "user", "content": "hi"}],
                "config": {"model": "m"},
            }
        case "EmbeddingOp":
            entry = {**base, "input": "Src", "config": {"model": "m"}}
        case "ImageGenerationOp":
            entry = {**base, "content": "Src", "config": {"model": "m"}}
        case "ClassificationOp":
            entry = {
                **base,
                "query": "Src",
                "candidates": ["a", "b"],
                "config": {"model": "m"},
            }
        case "HttpFetchOp":
            entry = {**base, "query": "Src", "url": "https://example.com/{query}"}
        case "LLMChatOp":
            entry = {
                **base,
                "messages": [{"role": "user", "content": "hi"}],
                "config": {"model": "m"},
            }
    return {
        "name": "cond",
        "inputs": {"Start": ["a", "b"]},
        "ops": [
            {
                "id": "Src",
                "op": "LambdaOp",
                "inputs": ["Start"],
                "mode": "list",
                "fn_name": "gate",
                "code": _GATE,
            },
            entry,
        ],
        "outputs": [{"name": "out", "ref": "Op"}],
    }, op


@pytest.mark.parametrize("op", ["DataOp", "MessageOp"])
def test_condition_on_an_op_with_no_runtime_task_is_refused(op: str) -> None:
    entry = (
        {"id": "Op", "op": "DataOp", "data": ["a"]}
        if op == "DataOp"
        else {
            "id": "Op",
            "op": "MessageOp",
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    entry["condition"] = {"node": "Gate", "expr": "Gate == 'x'"}
    doc = {
        "name": "cond",
        "inputs": {"Start": ["a"]},
        "ops": [
            entry,
            {
                "id": "Gate",
                "op": "LLMChatOp",
                "inputs": [],
                "config": {"model": "m"},
                "messages": [{"role": "user", "content": "hi"}],
            },
        ],
        "outputs": [{"name": "out", "ref": "Gate"}],
    }
    with pytest.raises(ValueError, match=f"{op} 'Op' lowers to no runtime task"):
        parse_yaml_payload(doc)


@pytest.mark.parametrize(
    "op",
    [
        "DataRetrievalOp",
        "EmbeddingOp",
        "HttpFetchOp",
        "ImageGenerationOp",
        "JoinOp",
        "LLMChatOp",
        "LLMCompletionOp",
        "LLMVisionOp",
        "LambdaOp",
    ],
)
def test_condition_gates_every_op(op: str) -> None:
    doc, _ = _doc(op)
    compiled = compile_spec(parse_yaml_payload(doc)["cond"])
    runtime = RuntimeGraphBuilder().build(compiled)
    conditioned = [
        node for node in runtime.nodes.values() if node.condition is not None
    ]
    assert conditioned, f"no runtime node carries the condition for {op}"
