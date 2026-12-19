import pytest

from lumilake_server.data_specs import PythonData
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.python_chain import detect_python_chains
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from tests.support.data_specs import python_op

ALL_ON_WORKER_ZERO = dict.fromkeys("ABCDEFG", ["w0"])
GPU_REQUEST = {"gpu": {"count": 1}}


def detect(nodes, candidates=ALL_ON_WORKER_ZERO, cpu_workers=(), outputs=None):
    graph = RuntimeGraph(
        nodes=nodes, node_order=list(nodes), output_node_map=outputs or {}
    )
    return list(detect_python_chains(graph, candidates, set(cpu_workers)))


def two_step_chain(**child_fields):
    return {"A": python_op("A"), "B": python_op("B", "A", **child_fields)}


@pytest.mark.parametrize(
    "nodes,candidates",
    [
        pytest.param(
            two_step_chain(condition={"node": "A"}),
            ALL_ON_WORKER_ZERO,
            id="child-has-a-condition",
        ),
        pytest.param(
            two_step_chain(skip_when_all_inputs_empty=True),
            ALL_ON_WORKER_ZERO,
            id="child-skips-when-its-inputs-are-empty",
        ),
        pytest.param(
            two_step_chain(spec={"cache": True}),
            ALL_ON_WORKER_ZERO,
            id="child-caches",
        ),
        pytest.param(
            two_step_chain(spec={"image": "custom"}),
            ALL_ON_WORKER_ZERO,
            id="child-has-its-own-image",
        ),
        pytest.param(
            two_step_chain(spec={"timeout_omitted": False}),
            ALL_ON_WORKER_ZERO,
            id="child-has-an-explicit-timeout",
        ),
        pytest.param(
            {**two_step_chain(), "C": python_op("C", "B")},
            {**ALL_ON_WORKER_ZERO, "C": ["w0", "w1"]},
            id="a-later-step-is-sharded",
        ),
        pytest.param(
            {**two_step_chain(), "C": python_op("C", "B", condition={"node": "A"})},
            ALL_ON_WORKER_ZERO,
            id="a-later-step-is-conditional-on-the-first",
        ),
        pytest.param(
            {
                "A": python_op("A"),
                "X": python_op("X"),
                "B": python_op("B", "A", "X"),
            },
            ALL_ON_WORKER_ZERO,
            id="child-also-reads-an-unrelated-step",
        ),
        pytest.param(
            two_step_chain(),
            {**ALL_ON_WORKER_ZERO, "B": ["w1"]},
            id="steps-on-different-workers",
        ),
    ],
)
def test_ineligible_steps_are_not_fused(nodes, candidates) -> None:
    assert detect(nodes, candidates) == []


def test_two_steps_on_one_worker_are_fused() -> None:
    assert detect(two_step_chain()) == [("A", "B")]


def test_an_output_node_is_not_fused_into_its_consumer() -> None:
    assert detect(two_step_chain(), outputs={"A": "out"}) == []


def test_a_step_read_by_two_consumers_is_not_fused() -> None:
    nodes = {**two_step_chain(), "C": python_op("C", "A")}
    assert detect(nodes) == []


def test_a_consumer_of_a_fork_fuses_with_the_branch_it_also_reads() -> None:
    nodes = {**two_step_chain(), "C": python_op("C", "A", "B")}
    assert detect(nodes) == [("B", "C")]


def test_cpu_steps_on_different_cpu_workers_are_fused() -> None:
    candidates = {**ALL_ON_WORKER_ZERO, "B": ["w1"]}
    cpu_workers = {"w0", "w1"}
    assert detect(two_step_chain(), candidates, cpu_workers) == [("A", "B")]


def test_gpu_steps_on_different_workers_are_not_fused() -> None:
    nodes = {
        "A": python_op("A", spec=GPU_REQUEST),
        "B": python_op("B", "A", spec=GPU_REQUEST),
    }
    candidates = {**ALL_ON_WORKER_ZERO, "B": ["w1"]}
    assert detect(nodes, candidates, {"w0", "w1"}) == []


def test_a_sharded_step_disables_fusion_for_the_whole_graph() -> None:
    nodes = {**two_step_chain(), "C": python_op("C")}
    candidates = {**ALL_ON_WORKER_ZERO, "B": ["w1"], "C": ["w0", "w1"]}
    assert detect(nodes, candidates, {"w0", "w1"}) == []


def test_a_step_with_an_explicit_timeout_is_left_out_of_the_chain() -> None:
    nodes = {
        "X": python_op("X"),
        "Y": python_op("Y", "X", spec={"timeout_omitted": False}),
    }
    nodes["A"] = python_op("A", "Y")
    nodes["B"] = python_op("B", "A", "X")
    assert detect(nodes, outputs={"B": "out"}) == [("A", "B")]


def test_a_chain_is_cut_at_six_steps(lumid_envs) -> None:
    nodes = {"A": python_op("A")}
    for previous, step in zip("ABCDEF", "BCDEFG"):
        nodes[step] = python_op(step, previous)
    graph = RuntimeGraph(nodes=nodes, node_order=list(nodes))
    (plan,) = detect_python_chains(graph, ALL_ON_WORKER_ZERO)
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
    omitted_flags, expected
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
