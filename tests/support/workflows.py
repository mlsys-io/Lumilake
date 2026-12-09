"""Workflow payloads lowered to compiled or runtime graphs through the parser."""

from lumilake_server.graphs import CompiledGraph, Graph
from lumilake_server.parser import parse_n8n_payload, parse_yaml_payload
from lumilake_server.parser.common import ParsedGraph
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder


def compile_spec(spec: ParsedGraph) -> CompiledGraph:
    """Compile one parsed graph with its own inputs."""
    return Graph.from_entries(spec).compile(**spec.inputs)


def compile_yaml(payload: dict | str) -> CompiledGraph:
    """Compile the single graph a YAML workflow declares."""
    return compile_spec(next(iter(parse_yaml_payload(payload).values())))


def compile_n8n(payload: dict, name: str) -> CompiledGraph:
    """Compile the named graph of an n8n export."""
    return compile_spec(parse_n8n_payload(payload)[name])


def compile_all(graph_specs: dict[str, ParsedGraph]) -> dict[str, CompiledGraph]:
    """Compile every parsed graph spec, keyed by name."""
    return {name: compile_spec(spec) for name, spec in graph_specs.items()}


def build_runtime_graph(compiled: CompiledGraph) -> RuntimeGraph:
    """Build the runtime graph of a compiled graph."""
    return RuntimeGraphBuilder().build(compiled)


def build_runtime_graph_from_yaml(payload: dict | str) -> RuntimeGraph:
    """Build the runtime graph of the single graph a YAML workflow declares."""
    return build_runtime_graph(compile_yaml(payload))
