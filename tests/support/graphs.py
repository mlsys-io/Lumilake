"""Building a runtime graph from a JSON-shaped graph payload in tests."""

from collections.abc import Sequence
from typing import Any

from lumilake_server.graphs import Graph
from lumilake_server.parser.constructs import DocumentOp
from lumilake_server.parser.native import read_native_graph, read_native_payload


def graph_from_dict(
    graph: dict[str, object],
    inputs: dict[str, list[str]] | None = None,
) -> Graph:
    """The runtime graph a native payload names, read through the one reader."""
    return Graph.from_entries(
        read_native_graph(
            read_native_payload({"graph": graph, "inputs": inputs or {}}, "workflow")
        )
    )


def entries_payload(entries: Sequence[DocumentOp]) -> list[dict[str, Any]]:
    """Each entry as the payload a YAML document names, its unset fields left out."""
    return [entry.model_dump(exclude_unset=True) for entry in entries]
