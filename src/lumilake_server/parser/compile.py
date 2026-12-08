"""Lowering a round's typed document ops into one graph of shared entries."""

from collections.abc import Sequence

from lumilake_server.parser.common import ParsedGraph
from lumilake_server.parser.constructs import DocumentOp
from lumilake_server.parser.lowering import lower_workflow
from lumilake_server.parser.yaml_workflow import YamlOutput


def compile_entries(
    ops: Sequence[DocumentOp],
    inputs: dict[str, list[str]],
    name: str,
    outputs: Sequence[YamlOutput] = (),
) -> ParsedGraph:
    """A round's typed document ops as one graph, its routers and repeats rewritten."""
    return lower_workflow(ops, inputs, outputs, name)
