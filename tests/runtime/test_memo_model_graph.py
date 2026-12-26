import json
from collections.abc import Callable
from typing import Any

import pytest
from flowmesh.models.result import PythonResult

from lumilake_server.data_specs import PythonData
from lumilake_server.runtime.memo_types import ReuseIneligible
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.support.memo_graph import (
    CASES,
    CHAT,
    PINNED_REVISION,
    PLAIN,
    REDUCE_HEAD,
    ROW_HEAD,
    SAMPLED,
    WORKFLOW_HEAD,
    build,
    trio,
    worker,
)


@pytest.mark.parametrize("op,misses,receipts", CASES)
def test_trio(pipe: Callable[..., Any], op: str, misses: int, receipts: int) -> None:
    graph = build(op)
    lookup, infer, public = trio(graph)
    flags = [(node.task_type, node.skip_when_all_inputs_empty) for node in trio(graph)]
    assert flags == [("python", False), ("inference", True), ("python", False)]
    assert graph.dsl_to_runtime[public.node_id] == [public.node_id]
    assert graph.output_node_map == {public.node_id: "out"}
    assert graph.output_paths == {public.node_id: "items.output"}
    dependencies = (infer.dependencies, public.dependencies)
    assert dependencies == ((lookup.node_id,), (lookup.node_id, infer.node_id))
    spec = lookup.data_spec
    assert isinstance(spec, PythonData)
    assert spec.memo is not None
    whole = spec.memo.whole
    run = worker(graph, pipe)
    lookup_result, cold = run({})
    keys = [receipt["key"] for receipt in cold["receipts"]]
    assert (len(lookup_result["items"]), len(keys)) == (misses, receipts)
    positions = list(range(len(cold["items"])))
    assert [item["index"] for item in cold["items"]] == positions
    if not whole:
        sent = ["s" + json.dumps(item) for item in lookup_result["items"]]
        unit_of_position = {
            position: unit_index
            for unit_index, unit in enumerate(lookup_result["units"])
            for position in unit["at"]
        }
        outputs = [item["output"] for item in cold["items"]]
        assert outputs == [sent[unit_of_position[position]] for position in positions]
    result = PythonResult.model_validate({"value": cold, "exit_code": 0})
    resolve = FlowmeshRuntimeManager()._resolve_output_items
    assert resolve(result, public.node_id) == cold["items"]
    if whole:
        values = [cold["items"]]
    else:
        values = [item["output"] for item in cold["items"]]
    lookup_result, hot = run(dict(zip(keys, values)))
    assert lookup_result["items"] == []
    assert hot["items"] == cold["items"]


@pytest.mark.parametrize(
    "op,build_options,reason",
    [
        (PLAIN, {"image": None}, ReuseIneligible.UNAVAILABLE_VERSION),
        (
            PLAIN,
            {"head": WORKFLOW_HEAD.replace("true", "false")},
            ReuseIneligible.DISABLED,
        ),
        (CHAT % (SAMPLED, "", "Q", ""), {}, ReuseIneligible.UNPINNED),
        (
            CHAT % (SAMPLED, PINNED_REVISION, "Q", ", return_history: true"),
            {},
            ReuseIneligible.MODEL_SHAPE,
        ),
        (
            PLAIN.replace(" rowwise_template: '{q}',", ""),
            {},
            ReuseIneligible.AGGREGATE,
        ),
    ],
)
def test_bypass_keeps_the_ordinary_node(
    op: str, build_options: dict[str, Any], reason: ReuseIneligible
) -> None:
    graph = build(op, **build_options)
    (node,) = [node for node in graph.nodes.values() if node.task_type == "inference"]
    assert len(graph.nodes) == 2
    assert node.memo is reason


def test_false_condition_reaches_all_three() -> None:
    gate = ", condition: {node: G, expr: \"G == 'x'\"}"
    graph = build(CHAT % (SAMPLED, PINNED_REVISION, "Q", gate))
    nodes = trio(graph)
    assert len({str(node.condition) for node in nodes}) == 1
    assert nodes[0].condition
    assert all("G" in node.dependencies for node in nodes)


def test_a_per_row_lambda_prompt_is_admitted() -> None:
    """A chat whose row values come from a per-row Lambda keeps its memo trio."""
    graph = build(
        CHAT % (SAMPLED, PINNED_REVISION, "P, path: items.output", ""), head=ROW_HEAD
    )
    lookup, infer, public = trio(graph)
    spec = lookup.data_spec
    assert isinstance(spec, PythonData)
    assert spec.memo is not None
    assert any("_P_" in dependency for dependency in lookup.dependencies)
    assert [node.task_type for node in (lookup, infer, public)] == [
        "python",
        "inference",
        "python",
    ]


def test_a_reduce_lambda_prompt_is_refused() -> None:
    """A reduce Lambda emits one value per group, so its chat keeps no trio."""
    graph = build(
        CHAT % (SAMPLED, PINNED_REVISION, "R, path: items.output", ""),
        head=REDUCE_HEAD,
    )
    (node,) = [node for node in graph.nodes.values() if node.task_type == "inference"]
    assert node.memo is ReuseIneligible.UNSUPPORTED_INPUT


def test_a_beam_count_in_extra_sampling_params_is_not_a_sampled_draw() -> None:
    """A deterministic beam op serves without a seed, typed or through the extras."""
    for config in (
        "temperature: 0.7, num_beams: 3",
        "temperature: 0.7, extra_sampling_params: {num_beams: 3}",
    ):
        graph = build(CHAT % (config, PINNED_REVISION, "Q", ""))
        lookup, infer, public = trio(graph)
        assert public.samples is False
        assert infer.samples is False
        assert lookup.data_spec.memo is not None
        assert lookup.data_spec.memo.sampled is False
