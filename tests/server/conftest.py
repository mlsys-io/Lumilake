import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server.graphs import CompiledGraph, Graph
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.utils.job_storage import InMemoryJobStorage

job_storage_module._job_storage = InMemoryJobStorage()


def stub_compiled_graph(inputs: dict[str, list[str]]) -> CompiledGraph:
    """A compiled graph with no ops, so the row-count checks over it have
    nothing to inspect."""
    return CompiledGraph(Graph({}), inputs)


def stub_runtime_graph(compiled: CompiledGraph, node_prefix: str) -> RuntimeGraph:
    return RuntimeGraph(nodes={}, node_order=[], output_node_map={})
