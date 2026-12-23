"""A join read as a completion prompt or as a ParseOp column."""

import pytest

from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from tests.support.workflows import compile_spec

pytestmark = pytest.mark.usefixtures("lumid_envs")

_ROWS = ['{"id": "a", "text": "x"}', '{"id": "b", "text": "y"}']
_GATE = "def gate(rows):\n    return [json.loads(r) for r in rows[0]]\n"


def _ops(tail: dict) -> dict:
    return {
        "name": "m",
        "inputs": {"Start": _ROWS},
        "ops": [
            {
                "id": "Src",
                "op": "LambdaOp",
                "inputs": ["Start"],
                "mode": "list",
                "fn_name": "gate",
                "code": _GATE,
            },
            {"id": "J", "op": "JoinOp", "inputs": ["Src", "Src"], "by": "id"},
            tail,
        ],
        "outputs": [{"name": "out", "ref": "Op"}],
    }


def test_completion_prompt_reads_a_join() -> None:
    doc = _ops(
        {
            "id": "Op",
            "op": "LLMCompletionOp",
            "inputs": ["J"],
            "prompt": "J",
            "config": {"model": "m"},
        }
    )
    runtime = RuntimeGraphBuilder().build(compile_spec(parse_yaml_payload(doc)["m"]))
    node = next(n for n in runtime.nodes.values() if n.task_type == "inference")
    assert node.data_spec.model_dump(exclude_none=True)["path"] == "value.items.output"


def test_parse_reads_a_join_column() -> None:
    doc = _ops({"id": "Op", "op": "ParseOp", "inputs": ["J"], "format": "json"})
    runtime = RuntimeGraphBuilder().build(compile_spec(parse_yaml_payload(doc)["m"]))
    parse = next(
        n
        for n in runtime.nodes.values()
        if getattr(n.data_spec, "mode", None) == "parse"
    )
    join_id = next(
        n.node_id for n in runtime.nodes.values() if n.node_id.startswith("join_")
    )
    assert parse.dependencies == (join_id,)
    assert getattr(parse.data_spec, "plan", [])[0].path == "output"
