"""Eligibility rules and emission for fused python chains."""

from typing import Any

from lumilake_server.runtime.python_chain import detect_python_chains
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.runtime.runtime_ops import RuntimeOp
from tests.support.data_specs import runtime_op


def _step(
    node_id: str,
    *,
    dependencies: tuple[str, ...] = (),
    stage_nodes: tuple[str, ...] = (),
    condition: dict[str, str] | None = None,
    skip: bool = False,
    **fields: Any,
) -> RuntimeOp:
    plan = [{"kind": "stage", "node": node} for node in stage_nodes]
    data: dict[str, Any] = {
        "code": "def f(x):\n    return x\n",
        "fn_name": "f",
        "plan": plan,
        "timeout_omitted": True,
        **fields,
    }
    return runtime_op(
        node_id,
        "python",
        "python",
        "",
        data,
        {},
        {},
        dependencies=dependencies,
        condition=condition,
        skip_when_all_inputs_empty=skip,
    )


def _graph(
    nodes: dict[str, RuntimeOp],
    *,
    order: list[str] | None = None,
    outputs: dict[str, str] | None = None,
) -> RuntimeGraph:
    order = order or list(nodes)
    return RuntimeGraph(
        nodes=nodes,
        node_order=order,
        output_node_map=outputs or {},
        dsl_to_runtime={},
    )


ONE_WORKER = {"A": ["w0"], "B": ["w0"], "C": ["w0"], "D": ["w0"]}


def test_a_two_step_chain_is_detected() -> None:
    graph = _graph(
        {"A": _step("A"), "B": _step("B", dependencies=("A",), stage_nodes=("A",))}
    )
    chains = detect_python_chains(graph, ONE_WORKER)
    assert [chain.members for chain in chains] == [("A", "B")]


def test_an_output_node_is_never_consumed_into_a_chain() -> None:
    graph = _graph(
        {"A": _step("A"), "B": _step("B", dependencies=("A",), stage_nodes=("A",))},
        outputs={"A": "out"},
    )
    assert detect_python_chains(graph, ONE_WORKER) == []


def test_a_second_consumer_refuses_the_edge() -> None:
    graph = _graph(
        {
            "A": _step("A"),
            "B": _step("B", dependencies=("A",), stage_nodes=("A",)),
            "C": _step("C", dependencies=("A",), stage_nodes=("A",)),
        }
    )
    assert detect_python_chains(graph, ONE_WORKER) == []


def test_a_condition_on_or_naming_a_node_refuses_fusion() -> None:
    named = _graph(
        {
            "A": _step("A"),
            "B": _step("B", dependencies=("A",), stage_nodes=("A",)),
            "C": _step(
                "C", dependencies=("B",), condition={"node": "A", "equals": "x"}
            ),
        }
    )
    assert detect_python_chains(named, ONE_WORKER) == []
    flagged = _graph(
        {
            "A": _step("A"),
            "B": _step(
                "B",
                dependencies=("A",),
                stage_nodes=("A",),
                condition={"node": "A", "equals": "x"},
            ),
        }
    )
    assert detect_python_chains(flagged, ONE_WORKER) == []


def test_skip_flag_cache_and_differing_image_refuse_the_edge() -> None:
    base = {
        "A": _step("A"),
        "B": _step("B", dependencies=("A",), stage_nodes=("A",)),
    }
    assert detect_python_chains(_graph(base), ONE_WORKER) != []
    no_skip = {
        "A": _step("A", skip=True),
        "B": _step("B", dependencies=("A",), stage_nodes=("A",)),
    }
    assert detect_python_chains(_graph(no_skip), ONE_WORKER) == []
    cached = {
        "A": _step("A", cache=True),
        "B": _step("B", dependencies=("A",), stage_nodes=("A",)),
    }
    assert detect_python_chains(_graph(cached), ONE_WORKER) == []
    image = {
        "A": _step("A", image="img:1"),
        "B": _step("B", dependencies=("A",), stage_nodes=("A",)),
    }
    assert detect_python_chains(_graph(image), ONE_WORKER) == []


def test_an_explicit_timeout_refuses_the_edge() -> None:
    graph = _graph(
        {
            "A": _step("A", timeout_omitted=False),
            "B": _step("B", dependencies=("A",), stage_nodes=("A",)),
        }
    )
    assert detect_python_chains(graph, ONE_WORKER) == []


def test_a_side_input_that_is_not_an_ancestor_refuses_the_edge() -> None:
    graph = _graph(
        {
            "A": _step("A"),
            "X": _step("X"),
            "B": _step("B", dependencies=("A", "X"), stage_nodes=("A", "X")),
        }
    )
    assert detect_python_chains(graph, ONE_WORKER) == []


def test_an_explicit_shard_skips_the_whole_dispatch() -> None:
    graph = _graph(
        {"A": _step("A"), "B": _step("B", dependencies=("A",), stage_nodes=("A",))}
    )
    candidates = {"A": ["w0"], "B": ["w0"], "C": ["w0", "w1"]}
    assert detect_python_chains(graph, candidates) == []


def test_a_node_with_two_consumers_refuses_both_edges() -> None:
    graph = _graph(
        {
            "A": _step("A"),
            "B": _step("B", dependencies=("A",), stage_nodes=("A",)),
            "C": _step("C", dependencies=("A", "B"), stage_nodes=("A", "B")),
        }
    )
    # A has consumers B and C, so neither A->B nor A->C fuses; B and C fuse.
    chains = detect_python_chains(graph, ONE_WORKER)
    assert [chain.members for chain in chains] == [("B", "C")]


def test_a_chain_over_the_spec_timeout_splits_at_the_overflowing_member(
    lumid_envs: Any,
) -> None:
    graph = _graph(
        {
            "A": _step("A", timeout_s=1500),
            "B": _step("B", dependencies=("A",), stage_nodes=("A",), timeout_s=1500),
            "C": _step("C", dependencies=("B",), stage_nodes=("B",), timeout_s=1500),
        }
    )
    (plan,) = detect_python_chains(graph, ONE_WORKER)
    manager = FlowmeshRuntimeManager()
    fitted = manager._fit_chain(plan, graph)
    assert [c.members for c in fitted] == [("A", "B")]
