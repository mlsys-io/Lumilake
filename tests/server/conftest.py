import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server.graphs import CompiledGraph, Graph
from lumilake_server.ops import Op
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.utils.job_storage import InMemoryJobStorage

job_storage_module._job_storage = InMemoryJobStorage()


class StubSpecGraph(Graph):
    """A graph for a stubbed ``parse_query`` that returns raw specs: it carries
    no ops, so the row-count checks over it have nothing to inspect."""

    def compile(self, *_, **inputs: list[str]) -> CompiledGraph:
        return CompiledGraph(self, inputs)

    def as_dict(self) -> dict[str, Op]:
        return {}

    def list_lambda_cardinality_nodes(self) -> set[str]:
        return set()

    def own_row_count_nodes(self) -> set[str]:
        return set()


def stub_compiled_graph(inputs: dict[str, list[str]]) -> CompiledGraph:
    return StubSpecGraph({}).compile(**inputs)


def stub_runtime_graph(compiled: CompiledGraph, node_prefix: str) -> RuntimeGraph:
    return RuntimeGraph(nodes={}, node_order=[], output_node_map={})
