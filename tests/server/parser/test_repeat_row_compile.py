"""Every keyed loop the workloads use compiles into one plan per repeat."""

import gzip
from pathlib import Path
from typing import Any

import pytest
import yaml

from lumilake_server.graphs.graph import Graph
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.constructs import RouterOp, RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder

_FIXTURES = Path(__file__).parent / "fixtures"

_LOOPS: dict[str, tuple[str, set[str]]] = {
    "habermas-machine-live.yaml.gz": ("habermas-machine-live", {"Live"}),
    "polarization-epoch-release-live.yaml.gz": (
        "polarization-epoch-per-row",
        {"Created", "Updated", "Reconnected", "Persuaded"},
    ),
    "agentclinic-live.yaml.gz": ("agentclinic-live", {"Live"}),
    "medagentbench-live.yaml.gz": (
        "medagentbench-live",
        {f"Round{index}" for index in range(8)},
    ),
}


def _document(name: str) -> dict[str, Any]:
    text = gzip.decompress((_FIXTURES / name).read_bytes()).decode("utf-8")
    loaded = yaml.safe_load(text)
    if not isinstance(loaded, dict):
        raise AssertionError(f"fixture {name} is not a mapping")
    return loaded


def _authored_steps(repeat: RowRepeatOp) -> set[str]:
    names: set[str] = set()
    for item in repeat.body:
        if isinstance(item, RouterOp):
            names.update(f"{item.id}.{branch}" for branch in item.branches)
        else:
            names.add(item.id)
    return names


@pytest.mark.parametrize("fixture", sorted(_LOOPS))
def test_loop_compiles_into_plans(fixture: str) -> None:
    graph_name, expected = _LOOPS[fixture]
    document = _document(fixture)
    workflow = read_workflow(document)
    repeats = {op.id: op for op in workflow.ops if isinstance(op, RowRepeatOp)}
    assert set(repeats) == expected

    parsed = parse_yaml_payload(document)[graph_name]
    plans = {plan.authored_id: plan for plan in parsed.row_repeats.values()}
    assert set(plans) == expected
    for repeat_id, repeat in repeats.items():
        plan = plans[repeat_id]
        assert plan.key == repeat.key
        assert plan.until == repeat.until
        assert plan.max_iter == repeat.max_iter
        assert plan.attempt_seconds == tuple(float(s) for s in repeat.attempt_seconds)
        assert plan.input_id in parsed.ops
        assert plan.gather_id in parsed.ops
        assert {step.authored_id for step in plan.steps} == _authored_steps(repeat)

    graph = Graph.from_entries(parsed)
    compiled = graph.compile(**{k: list(v) for k, v in parsed.inputs.items()})
    runtime = RuntimeGraphBuilder().build(compiled)
    assert runtime.row_repeats == parsed.row_repeats
    roundtrip = RuntimeGraph.model_validate(runtime.serialize())
    assert roundtrip.row_repeats == runtime.row_repeats
