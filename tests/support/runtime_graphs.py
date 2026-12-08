"""Runtime graphs used across tests."""

from collections.abc import Sequence
from typing import Any

from lumilake_server.common import ApiConfig, GenerationConfig
from lumilake_server.data_specs import DataSpecModel
from lumilake_server.graphs import CompiledGraph, Graph
from lumilake_server.ops import (
    OpMessage,
    as_output,
    input_placeholder,
    llm_chat,
)
from lumilake_server.parser.common import ParsedGraph
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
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
        self, compiled_graph: CompiledGraph, node_prefix: str | None = None
    ) -> RuntimeGraph:
        return RuntimeGraph(nodes={}, node_order=[], output_node_map={})


class StubCompiledServer:
    """A fake server whose compiled and runtime graphs hold no ops, enough for
    the submit-time row-count checks."""

    _runtime_builder = _EmptyBuilder()

    def parse_query(
        self, graph_specs: dict[str, ParsedGraph]
    ) -> dict[str, CompiledGraph]:
        return {
            name: CompiledGraph(Graph({}), spec.inputs)
            for name, spec in graph_specs.items()
        }


def chat_over_stock_graph() -> CompiledGraph:
    """One chat graph over a stock input."""
    stock = input_placeholder("Stock")
    llm = llm_chat(
        [OpMessage(role="user", content=stock)],
        config=GenerationConfig(model="meta-llama/Llama-3.1-8B-Instruct"),
    )
    return Graph.from_ops([as_output("result", llm)]).compile(Stock=["NVDA"])


def tiny_preview_graphs() -> dict[str, CompiledGraph]:
    """The chat graph a preview schedule runs on."""
    return {"preview_graph": chat_over_stock_graph()}


def walk(value: Any, parts: Sequence[str | int]) -> Any:
    """Resolve path ``parts`` against a decoded result, mapping over lists."""
    for idx, part in enumerate(parts):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list):
            return [walk(item, parts[idx:]) for item in value]
        else:
            raise KeyError(part)
    return value


def single_row_api_request() -> tuple[RequestInfo, str]:
    """One compiled API chat graph as a request whose single row is the chat node."""
    stock = input_placeholder("Stock")
    llm = llm_chat(
        [OpMessage(role="user", content=stock)],
        config=GenerationConfig(
            model="meta-llama/Llama-3.1-8B-Instruct", api=ApiConfig()
        ),
    )
    output = as_output("result", llm)
    compiled = Graph.from_ops([output]).compile(Stock=["NVDA"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    (row_id,) = runtime_graph.dsl_to_runtime[llm.id]

    request_info = RequestInfo(
        request_id="req-history",
        runtime_graphs={"g": runtime_graph},
        data_profile_graphs={},
    )
    request_info.batch_id = "batch-1"
    request_info.runtime_graph = runtime_graph
    request_info.data_profile_graph = RuntimeGraph(
        nodes={}, node_order=[], output_node_map={}
    )
    return request_info, row_id
