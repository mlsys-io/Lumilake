"""Building a runtime graph from a JSON-shaped graph payload in tests."""

from lumilake_server.graphs import Graph
from lumilake_server.parser.native import native_payload as native_payload
from lumilake_server.parser.native import read_native_graph


def graph_from_dict(
    graph: dict[str, object],
    inputs: dict[str, list[str]] | None = None,
) -> Graph:
    """The runtime graph a native payload names, read through the one reader."""
    return Graph.from_entries(
        read_native_graph({"graph": graph, "inputs": inputs or {}})
    )
