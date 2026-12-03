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


def stub_compiled_graph(inputs: dict[str, list[str]]) -> CompiledGraph:
    """A compiled graph with no ops, so the row-count checks over it have
    nothing to inspect."""
    return CompiledGraph(Graph({}), inputs)


class StubRuntimeBuilder:
    """A runtime builder whose graph holds nothing to inspect."""

    def build(
        self,
        compiled_graph: CompiledGraph,
        task_type_override: str | None = None,
        node_prefix: str | None = None,
    ) -> RuntimeGraph:
        return RuntimeGraph(nodes={}, node_order=[], output_node_map={})
