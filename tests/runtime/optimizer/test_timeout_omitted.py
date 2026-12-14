"""A python step's timeout-omitted flag survives dedupe only when every
original omitted it."""

from typing import Any

from lumilake_server.data_specs import PythonData
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support.data_specs import runtime_op


def _python_graph(scope: str, timeout_s: int, omitted: bool) -> RuntimeGraph:
    node_id = f"{scope}__step"
    step: dict[str, Any] = {
        "code": "def f(row):\n    return row\n",
        "fn_name": "f",
        "timeout_s": timeout_s,
        "timeout_omitted": omitted,
    }
    return RuntimeGraph(
        nodes={
            node_id: runtime_op(
                node_id, "python", "python", "", step, {}, {}, dependencies=()
            )
        },
        node_order=[node_id],
        output_node_map={},
        dsl_to_runtime={"Step": [node_id]},
    )


def _merged_flag(graphs: dict[str, RuntimeGraph]) -> bool:
    merged, _, _ = HaloOptimizer().optimize_graphs(graphs)
    (node,) = merged.nodes.values()
    assert isinstance(node.data_spec, PythonData)
    return node.data_spec.timeout_omitted


def test_identical_omitted_steps_dedupe_and_stay_omitted() -> None:
    taken = _merged_flag(
        {"a": _python_graph("a", 600, True), "b": _python_graph("b", 600, True)}
    )
    assert taken is True


def test_explicit_timeout_keeps_a_deduped_step_unfused() -> None:
    assert (
        _merged_flag(
            {"a": _python_graph("a", 600, True), "b": _python_graph("b", 600, False)}
        )
        is False
    )


def test_explicit_timeout_alone_is_not_omitted() -> None:
    assert _merged_flag({"a": _python_graph("a", 600, False)}) is False
