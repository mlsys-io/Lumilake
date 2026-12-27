from collections.abc import Collection
from typing import Any

import pytest

from lumilake_server.data_specs import PythonData
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.python_chain import group_python_steps
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.runtime.runtime_ops import RuntimeOp
from tests.support.data_specs import python_op, runtime_op

ALL_ON_WORKER_ZERO = dict.fromkeys("ABCDEFG", ["w0"])
GPU_REQUEST = {"gpu": {"count": 1}}
CPU_WORKERS = {"w0", "w1"}


def detect(
    nodes: dict[str, RuntimeOp],
    candidates: dict[str, list[str]] = ALL_ON_WORKER_ZERO,
    cpu_workers: Collection[str] = (),
    outputs: dict[str, str] | None = None,
) -> list[tuple[str, ...]]:
    graph = RuntimeGraph(
        nodes=nodes, node_order=list(nodes), output_node_map=outputs or {}
    )
    return list(group_python_steps(graph, candidates, set(cpu_workers)))


def two_step_chain(**child_fields: Any) -> dict[str, RuntimeOp]:
    return {"A": python_op("A"), "B": python_op("B", "A", **child_fields)}


_CHAIN = two_step_chain()
_SHARDED = {**ALL_ON_WORKER_ZERO, "C": ["w0", "w1"]}
_W1 = {"candidates": {**ALL_ON_WORKER_ZERO, "B": ["w1"]}}
_CPU = {**_W1, "cpu_workers": {"w0", "w1"}}


@pytest.mark.parametrize(
    "nodes,expected,options",
    [
        pytest.param(two_step_chain(condition={"node": "A"}), [], {}, id="condition"),
        pytest.param(
            two_step_chain(skip_when_all_inputs_empty=True), [], {}, id="skip-empty"
        ),
        pytest.param(two_step_chain(spec={"cache": True}), [], {}, id="cache"),
        pytest.param(two_step_chain(spec={"image": "custom"}), [], {}, id="image"),
        pytest.param(
            two_step_chain(spec={"timeout_omitted": False}), [], {}, id="timeout"
        ),
        pytest.param(
            {**_CHAIN, "C": python_op("C", "B")},
            [],
            {"candidates": _SHARDED},
            id="later-sharded",
        ),
        pytest.param(
            {**_CHAIN, "C": python_op("C", "B", condition={"node": "A"})},
            [],
            {},
            id="later-conditional",
        ),
        pytest.param(
            {"A": python_op("A"), "C": python_op("C"), "B": python_op("B", "A", "C")},
            [("A", "C", "B")],
            {},
            id="two-roots",
        ),
        pytest.param(_CHAIN, [("A", "B")], {}, id="fused"),
        pytest.param(
            {"A": python_op("A"), "P": python_op("P", "A", spec={"partition": True})},
            [("A", "P")],
            {"candidates": {"A": ["w0"], "P": ["w0"]}},
            id="router-partition",
        ),
        pytest.param(_CHAIN, [("A", "B")], {"outputs": {"A": "out"}}, id="output-node"),
        pytest.param(
            {**_CHAIN, "C": python_op("C", "A")},
            [("A", "B", "C")],
            {},
            id="two-consumers",
        ),
        pytest.param(
            {**_CHAIN, "C": python_op("C", "A", "B")},
            [("A", "B", "C")],
            {},
            id="fork",
        ),
        pytest.param(
            {
                "A": python_op("A"),
                "B": python_op("B", "A"),
                "M": runtime_op("M", "api", "api", "", {}, {}, {}, dependencies=("A",)),
            },
            [],
            {},
            id="only-one-is-read-by-a-model",
        ),
        pytest.param(
            {
                "A": python_op("A"),
                "C": python_op("C", "A", spec={"image": "custom"}),
                "B": python_op("B", "A", "C"),
            },
            [],
            {},
            id="path-through-another-image",
        ),
        pytest.param(
            {**_CHAIN, "C": python_op("C", "B", condition={"node": "B"})},
            [("A", "B")],
            {},
            id="condition-source-last",
        ),
        pytest.param(
            {**_CHAIN, "C": python_op("C", "A", condition={"node": "A"})},
            [],
            {},
            id="condition-source-read-first",
        ),
        pytest.param(
            {
                "A": python_op("A", spec=GPU_REQUEST),
                "B": python_op("B", "A", spec=GPU_REQUEST),
            },
            [],
            _CPU,
            id="diff-gpu",
        ),
        pytest.param(
            {**_CHAIN, "C": python_op("C")},
            [],
            {
                "candidates": {**_W1["candidates"], "C": ["w0", "w1"]},
                "cpu_workers": _CPU["cpu_workers"],
            },
            id="sharded-graph",
        ),
        pytest.param(
            {
                "X": python_op("X"),
                "Y": python_op("Y", "X", spec={"timeout_omitted": False}),
                "A": python_op("A", "Y"),
                "B": python_op("B", "A", "X"),
            },
            [("A", "B")],
            {"outputs": {"B": "out"}},
            id="explicit-timeout",
        ),
    ],
)
def test_detected_chains(
    nodes: dict[str, RuntimeOp],
    expected: list[tuple[str, ...]],
    options: dict[str, Any],
) -> None:
    assert detect(nodes, **options) == expected


def test_a_chain_is_cut_at_six_steps(lumid_envs: Any) -> None:
    nodes = {"A": python_op("A")}
    for previous, step in zip("ABCDEF", "BCDEFG"):
        nodes[step] = python_op(step, previous)
    graph = RuntimeGraph(nodes=nodes, node_order=list(nodes))
    (plan,) = group_python_steps(graph, ALL_ON_WORKER_ZERO)
    fitted = list(FlowmeshRuntimeManager()._fit_chain(plan, graph))
    assert fitted == [tuple("ABCDEF")]


@pytest.mark.parametrize(
    "omitted_flags,expected",
    [
        pytest.param((True, True), True, id="all-omitted"),
        pytest.param((True, False), False, id="one-explicit"),
        pytest.param((False,), False, id="only-explicit"),
    ],
)
def test_timeout_omitted_survives_dedupe_only_when_all_omitted(
    omitted_flags: tuple[bool, ...], expected: bool
) -> None:
    graphs = {}
    for index, omitted in enumerate(omitted_flags):
        node_id = f"node{index}"
        graphs[node_id] = RuntimeGraph(
            nodes={node_id: python_op(node_id, spec={"timeout_omitted": omitted})},
            node_order=[node_id],
            dsl_to_runtime={"S": [node_id]},
        )
    (node,) = HaloOptimizer().optimize_graphs(graphs)[0].nodes.values()
    assert isinstance(node.data_spec, PythonData)
    assert node.data_spec.timeout_omitted is expected
