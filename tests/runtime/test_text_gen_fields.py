"""Every text-generating op shares structural_outputs and rowwise_seed."""

from typing import Any

import pytest

from lumilake_server.data_specs import PythonData
from tests.support.workflows import build_runtime_graph_from_yaml

_COMPLETION = """
name: text_gen
inputs: {Q: ["a", "b"], S: ["7", ""]}
ops:
- id: Seeds
  op: LambdaOp
  inputs: [Q]
  fn_name: seeds
  mode: row
  code: "def seeds(c):\\n    return 11"
- id: Op
  op: LLMCompletionOp
  inputs: [Q, Seeds]
  prompt: Q
  config: {model: m}
  structural_outputs: [{name: answer, type: integer}]
  rowwise_seed: {node: Seeds, path: items.output}
outputs: [{name: o, ref: Op}]
"""


def _completion_node() -> Any:
    runtime = build_runtime_graph_from_yaml(_COMPLETION)
    (node,) = [n for n in runtime.nodes.values() if n.task_type == "inference"]
    return node


def test_completion_carries_structural_outputs_and_rowwise_seed() -> None:
    node = _completion_node()
    assert node.inference_spec["templates"] == [{"name": "answer", "type": "integer"}]
    assert node.data_spec.model_dump(exclude_none=True)["seeds"] == {
        "node": next(dep for dep in node.dependencies if "Seeds" in dep),
        "path": "value.items.value",
    }


def test_completion_rowwise_seed_from_a_literal_input_is_inlined() -> None:
    workflow = _COMPLETION.replace("[Q, Seeds]", "[Q, S]").replace(
        "{node: Seeds, path: items.output}", "{node: S}"
    )
    runtime = build_runtime_graph_from_yaml(workflow)
    (node,) = [n for n in runtime.nodes.values() if n.task_type == "inference"]
    assert node.data_spec.model_dump(exclude_none=True)["seeds"] == [7, None]


def test_vision_carries_structural_outputs() -> None:
    runtime = build_runtime_graph_from_yaml("""
name: vision_fields
inputs: {Q: ["a", "b"]}
ops:
- id: Op
  op: LLMVisionOp
  inputs: [Q]
  image_source: Q
  messages: [{role: user, content: "hi"}]
  config: {model: m}
  structural_outputs: [{name: answer, type: string}]
outputs: [{name: o, ref: Op}]
""")
    (node,) = [n for n in runtime.nodes.values() if n.task_type == "inference"]
    assert node.inference_spec["templates"] == [{"name": "answer", "type": "string"}]


def test_keyed_seed_on_completion_reads_the_generated_seed_node() -> None:
    runtime = build_runtime_graph_from_yaml("""
name: keyed_completion
seed: 7
inputs: {Cases: ['{"case_id": "c1"}', '{"case_id": "c2"}']}
ops:
- id: Op
  op: LLMCompletionOp
  inputs: [Cases]
  prompt: Cases
  config: {model: m}
  rowwise_seed: {key: {node: Cases, path: items.output.case_id}, pairing: shared}
outputs: [{name: o, ref: Op}]
""")
    (node,) = [n for n in runtime.nodes.values() if n.task_type == "inference"]
    ((seed_id, seed),) = [
        (nid, n) for nid, n in runtime.nodes.items() if n.task_type == "python"
    ]
    assert isinstance(seed.data_spec, PythonData)
    assert seed.data_spec.fn_name == "seed_for_row"
    assert node.data_spec.model_dump(exclude_none=True)["seeds"] == {
        "node": seed_id,
        "path": "value.items.value",
    }
    assert seed_id in node.dependencies


def test_completion_refuses_a_rowwise_seed_with_beams() -> None:
    workflow = _COMPLETION.replace(
        "config: {model: m}", "config: {model: m, num_beams: 2}"
    )
    with pytest.raises(ValueError, match="num_beams"):
        build_runtime_graph_from_yaml(workflow)
