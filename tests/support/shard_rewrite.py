"""Runtime graphs and shard rewrites for the FlowMesh shard-intent tests."""

from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import (
    FlowmeshRuntimeManager,
    ShardRewriteResult,
)
from lumilake_server.runtime.runtime_ops import RuntimeOp
from tests.support.data_specs import runtime_op

_MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def shard_op(
    *, node_id: str, data_spec: dict[str, object], deps: tuple[str, ...] = ()
) -> RuntimeOp:
    return runtime_op(
        node_id=node_id,
        task_type="inference",
        backend="vllm",
        model=_MODEL,
        data_spec=data_spec,
        model_spec={},
        inference_spec={"max_tokens": 32},
        dependencies=deps,
    )


def shard_graph(nodes: dict[str, RuntimeOp], order: list[str]) -> RuntimeGraph:
    return RuntimeGraph(
        nodes=nodes, node_order=order, output_node_map={}, dsl_to_runtime={}
    )


def two_node_graph(path: str, items: list[str] | None = None) -> RuntimeGraph:
    values = ["a", "b", "c", "d"] if items is None else items
    return shard_graph(
        nodes={
            "n0": shard_op(node_id="n0", data_spec={"type": "list", "items": values}),
            "n1": shard_op(
                node_id="n1",
                data_spec={
                    "type": "graph_template",
                    "template": {
                        "name": "format",
                        "columns": [{"label": "x", "node": "n0", "path": path}],
                        "options": {"format": {"messages": [{"content": "{x}"}]}},
                    },
                },
                deps=("n0",),
            ),
        },
        order=["n0", "n1"],
    )


def rewrite_shard_intent(
    manager: FlowmeshRuntimeManager,
    runtime_graph: RuntimeGraph,
    worker_assignment: dict[str, list[str]],
    *,
    reverse_nodes: bool = False,
) -> ShardRewriteResult:
    nodes = runtime_graph.to_flowmesh_nodes()
    if reverse_nodes:
        nodes = list(reversed(nodes))
    return manager._rewrite_nodes_for_shard_intent(
        nodes=nodes, worker_assignment=worker_assignment
    )
