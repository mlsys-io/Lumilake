from typing import Any

from lumilake_server.data_specs import DataSpecModel
from lumilake_server.graphs import CompiledGraph, Graph
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_ops import RuntimeOp


def build_dummy_runtime_graph(
    name: str, *, output_name: str = "output"
) -> RuntimeGraph:
    node_id = f"{name}_node"
    op = RuntimeOp(
        node_id=node_id,
        task_type="inference",
        backend="dummy",
        model="dummy-model",
        data_spec=DataSpecModel(),
        model_spec={},
        inference_spec={},
    )
    return RuntimeGraph(
        nodes={node_id: op},
        node_order=[node_id],
        output_node_map={node_id: output_name},
    )


class _EmptyBuilder:
    def build(
        self,
        compiled_graph: CompiledGraph,
        task_type_override: str | None = None,
        node_prefix: str | None = None,
    ) -> RuntimeGraph:
        return RuntimeGraph(nodes={}, node_order=[], output_node_map={})


class StubCompiledServer:
    """A fake server whose compiled and runtime graphs hold no ops, enough for
    the submit-time row-count checks."""

    _runtime_builder = _EmptyBuilder()

    def parse_query(
        self, graph_specs: dict[str, dict[str, Any]]
    ) -> dict[str, CompiledGraph]:
        return {
            name: CompiledGraph(Graph({}), spec["inputs"])
            for name, spec in graph_specs.items()
        }
