"""Parse n8n workflows into Lumilake graph specs.

This module keeps the graph walk: node indexing, edge handling, dependency
ordering and output wiring. What each node type turns into lives in
:mod:`lumilake_server.parser.n8n_nodes`, reached through the tables in
:mod:`lumilake_server.parser.n8n_nodes.tables`.

The whole export is validated once by ``N8nGraphRequest`` and the models it
carries, and every step below reads typed fields off those models.
"""

from typing import Any

from pydantic import ValidationError

from .common import ParsedGraph, ParsedGraphSpec
from .common import make_id as _make_id
from .n8n_models import (
    ModelSpec,
    N8nExportWorkflow,
    N8nGraphRequest,
    N8nModelNode,
    N8nNode,
    request_error,
)
from .n8n_nodes.constants import N8N_CHAT_TRIGGER
from .n8n_nodes.entries import OpContext
from .n8n_nodes.tables import (
    INPUT_TYPES,
    NODE_TYPES,
    OUTPUT_TYPES,
    WORK_TYPES,
    dependencies,
    make_ops,
)
from .native import read_native_graph


def extract_chat_trigger_inputs(workflow: N8nExportWorkflow) -> dict[str, list[str]]:
    """Return ``{chat_trigger_name: []}`` for every ChatTrigger in ``workflow``.

    Tests and test harnesses use this to synthesize a minimal ``inputs``
    payload for a workflow without needing to know the n8n type string.
    """
    inputs: dict[str, list[str]] = {}
    for node in workflow.nodes:
        if node.type == N8N_CHAT_TRIGGER:
            inputs[node.name] = []
    return inputs


def parse_n8n_payload(payload: Any) -> dict[str, ParsedGraph]:
    """Parse an n8n request payload into Lumilake-style graph specs.

    Expected payload (flexible):
    {
      "graphs": [
        {
          "workflow": { ... n8n workflow json ... },
          "inputs": { "stock": ["NVDA"] },
          "name": "g0__slice_1",        # routing key; also default scope
          "scope": "g0"                  # optional; DSL-id scope override
        },
        ...
      ]
    }
    """
    try:
        request = N8nGraphRequest.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(request_error(payload, exc)) from exc

    graph_specs: dict[str, ParsedGraph] = {}
    for idx, item in enumerate(request.graphs):
        graph_name = item.name or f"graph_{idx}"
        scope = item.scope or graph_name
        compiled = _parse_n8n_workflow(item.workflow, item.inputs, scope)
        graph_specs[graph_name] = read_native_graph(
            {"graph": compiled.graph, "inputs": compiled.inputs},
            authored=compiled.authored,
        )

    return graph_specs


def _parse_n8n_workflow(
    workflow: N8nExportWorkflow, inputs: dict[str, list[str]], scope: str
) -> ParsedGraphSpec:
    node_map = workflow.node_map()
    incoming = workflow.incoming_edges()
    model_specs = _index_model_specs(node_map)
    if not node_map:
        raise ValueError("n8n workflow has no nodes")

    unsupported = [
        name for name, node in node_map.items() if node.type not in NODE_TYPES
    ]
    if unsupported:
        raise ValueError(f"Unsupported n8n node types: {unsupported}")

    ordered_ops: list[dict[str, Any]] = []
    graph_ops: dict[str, dict[str, Any]] = {}
    op_ids: dict[str, str] = {}
    ctx = OpContext(
        scope=scope,
        inputs=inputs,
        incoming=incoming,
        node_map=node_map,
        op_ids=op_ids,
        model_specs=model_specs,
    )

    def add_op(op: dict[str, Any] | None) -> None:
        if not op:
            return
        op_id = op["_id"]
        if op_id in graph_ops:
            return
        graph_ops[op_id] = op
        ordered_ops.append(op)

    # Inputs first
    for node_name, node in node_map.items():
        if node.type not in INPUT_TYPES:
            continue
        ops, op_id = make_ops(node, ctx, node_name)
        for op in ops:
            add_op(op)
        op_ids[node_name] = op_id

    pending = {name for name, node in node_map.items() if node.type in WORK_TYPES}
    while pending:
        progress = False
        for node_name in list(pending):
            node = node_map[node_name]
            deps = dependencies(node, ctx)
            if any(dep in pending for dep in deps):
                continue
            if any(dep not in op_ids for dep in deps):
                continue

            ops, op_id = make_ops(node, ctx, node_name)
            for op in ops:
                add_op(op)
            op_ids[node_name] = op_id
            pending.remove(node_name)
            progress = True
        if not progress:
            missing = ", ".join(sorted(pending))
            raise ValueError(f"Unresolved n8n dependencies: {missing}")

    # Outputs last, type by type in table order, so chain outputs come
    # before code outputs whatever order the nodes are declared in.
    output_owners: dict[str, str] = {}
    for node_name, node in (
        (name, node)
        for node_type in OUTPUT_TYPES
        for name, node in node_map.items()
        if node.type == node_type
    ):
        if not node.is_output:
            continue
        output_name = node.output_field or node_name
        upstream = op_ids.get(node_name)
        if not upstream:
            raise ValueError(f"Output node {node_name} missing op id")
        owner = output_owners.get(output_name)
        if owner is not None:
            raise ValueError(
                f"Duplicate output name '{output_name}' from nodes "
                f"'{owner}' and '{node_name}'"
            )
        output_owners[output_name] = node_name
        output_op = make_output_op(scope, output_name, upstream)
        add_op(output_op)

    graph = {op["_id"]: op for op in ordered_ops}
    authored = {internal: user for user, internal in op_ids.items()}
    return ParsedGraphSpec(graph=graph, inputs=inputs, authored=authored)


def make_output_op(scope: str, name: str, upstream_id: str) -> dict[str, Any]:
    return {
        "_id": _make_id(scope, "output", name),
        "_op": "OutputOp",
        "_max_iter": None,
        "_inputs": [upstream_id],
        "name": name,
    }


def _index_model_specs(node_map: dict[str, N8nNode]) -> dict[str, ModelSpec]:
    specs: dict[str, ModelSpec] = {}
    for name, node in node_map.items():
        if isinstance(node, N8nModelNode):
            specs[name] = node.to_spec()
    return specs
