"""Building a runtime graph from a JSON-shaped graph payload in tests."""

from typing import Any

from lumilake_server.graphs import Graph
from lumilake_server.ops.entries import OpEntry
from lumilake_server.parser.native import read_native_graph


def native_payload(entry: OpEntry) -> dict[str, Any]:
    """One entry as the underscore-keyed payload a native graph names."""
    return {
        "_id": entry.id,
        "_op": entry.op,
        "_inputs": entry.inputs,
        "_max_iter": entry.max_iter,
        **entry.model_dump(
            exclude_none=True, exclude={"id", "op", "inputs", "max_iter"}
        ),
    }


def graph_from_dict(
    graph: dict[str, object],
    inputs: dict[str, list[str]] | None = None,
) -> Graph:
    """The runtime graph a native payload names, read through the one reader."""
    return Graph.from_entries(
        read_native_graph({"graph": graph, "inputs": inputs or {}})
    )
