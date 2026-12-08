"""How each n8n node type answers a reference from another node, keyed
by the type strings the walk uses.
"""

from lumilake_server import paths
from lumilake_server.common import InputRef, project_input_values, retrieval_items_path
from lumilake_server.data_specs import NodeRead

from ..n8n_models import N8nPostgresNode, N8nS3Node
from .constants import N8N_AGENT_NODE, N8N_CHAT_TRIGGER, N8N_POSTGRES_NODE, N8N_S3_NODE
from .entries import ColumnRef, Incoming, NodeDict, NodeMap, NodeReference


def _postgres_items_path(ref_path: str | None) -> str | None:
    column = path_to_label(ref_path)
    if not column:
        raise ValueError("Query parameter references a SQL node without a field path")
    return (retrieval_items_path("sql") + column).as_dotted()


def _s3_items_path(ref_path: str | None) -> str | None:
    if path_to_label(ref_path) in {None, "content"}:
        return retrieval_items_path("s3").as_dotted()
    return None


def _agent_items_path(_: str | None) -> str:
    return retrieval_items_path("agent").as_dotted()


def _read(ref: ColumnRef, path: str) -> NodeRead:
    """The read one column makes of its referenced node at ``path``."""
    return NodeRead(node=ref.op_ids[ref.node_name], path=path)


def _postgres_column(ref: ColumnRef) -> NodeDict:
    column = path_to_label(ref.path)
    if not column:
        raise ValueError(
            f"Rowwise reference to SQL node '{ref.node_name}' requires a field path"
        )
    path = (retrieval_items_path("sql") + column).as_dotted()
    return {"label": ref.label, **_read(ref, path).model_dump()}


def _s3_column(ref: ColumnRef) -> NodeDict:
    return {
        "label": ref.label,
        **_read(ref, retrieval_items_path("s3").as_dotted()).model_dump(),
    }


def _agent_column(ref: ColumnRef) -> NodeDict:
    return {
        "label": ref.label,
        **_read(ref, retrieval_items_path("agent").as_dotted()).model_dump(),
    }


def _postgres_table_column(ref: ColumnRef) -> NodeDict:
    suffix = path_to_label(ref.path) or ref.label
    return {
        "label": ref.label,
        **_read(ref, (retrieval_items_path("sql") + suffix).as_dotted()).model_dump(),
    }


def _agent_table_column(ref: ColumnRef) -> NodeDict:
    return {
        "label": ref.label,
        **_read(ref, retrieval_items_path("agent").as_dotted()).model_dump(),
    }


def _trigger_column(ref: ColumnRef) -> NodeDict:
    values = ref.inputs.get(ref.node_name)
    if values is None:
        raise ValueError(
            f"Rowwise reference to input '{ref.node_name}' has no provided values"
        )
    projected = project_input_values(values, ref.path, ref.node_name)
    input_ref: InputRef = {"key": ref.node_name, "path": ref.path}
    data: dict[str, object] = {"type": "list", "items": projected}
    # A multi-row input ref groups one projected value per input row.
    if len(values) > 1:
        data["grouped"] = True
    return {"label": ref.label, "data": data, "input_ref": input_ref}


def to_runtime_output_path(path: str | None) -> str | None:
    if not path:
        return None
    normalized = path.strip()
    if not normalized:
        return None
    dotted = paths.DotPath(normalized)
    if dotted in {paths.ITEM, paths.ITEM_OUTPUT}:
        return paths.WHOLE_OUTPUT.as_dotted()
    for root in (paths.ITEM_OUTPUT, paths.ITEM_JSON, paths.ITEM):
        if dotted.is_relative_to(root) and dotted != root:
            return (paths.WHOLE_OUTPUT + dotted.relative_to(root)).as_dotted()
    return (paths.WHOLE_OUTPUT + dotted).as_dotted()


def path_to_label(path: str | None) -> str | None:
    if not path:
        return None
    dotted = paths.DotPath(path.strip())
    if dotted in paths.WHOLE_ITEM_FORMS:
        return paths.WHOLE_OUTPUT.name
    if dotted.is_relative_to(paths.ITEM_JSON):
        dotted = dotted.relative_to(paths.ITEM_JSON)
    elif dotted.is_relative_to(paths.ITEM):
        dotted = dotted.relative_to(paths.ITEM)
    if not dotted.parts:
        return None
    return dotted.name


NODE_REFERENCES: dict[str, NodeReference] = {
    N8N_CHAT_TRIGGER: NodeReference(column=_trigger_column),
    N8N_POSTGRES_NODE: NodeReference(
        items_path=_postgres_items_path,
        column=_postgres_column,
        table_column=_postgres_table_column,
        retrieval_mode="sql",
        data_source=True,
    ),
    N8N_S3_NODE: NodeReference(
        items_path=_s3_items_path,
        column=_s3_column,
        retrieval_mode="s3",
        data_source=True,
    ),
    N8N_AGENT_NODE: NodeReference(
        items_path=_agent_items_path,
        column=_agent_column,
        table_column=_agent_table_column,
        retrieval_mode="agent",
    ),
}


def _node_type(node_map: NodeMap, node_name: str) -> str | None:
    node = node_map.get(node_name)
    return node.type if node is not None else None


def _generic_column(ref: ColumnRef) -> NodeDict:
    return {
        "label": ref.label,
        **_read(
            ref, to_runtime_output_path(ref.path) or paths.WHOLE_OUTPUT.as_dotted()
        ).model_dump(),
    }


def items_path(node_type: str | None, ref_path: str | None) -> str:
    """Resolve the items path for a node referenced as a query parameter."""
    reference = NODE_REFERENCES.get(node_type or "")
    if reference is not None and reference.items_path is not None:
        resolved = reference.items_path(ref_path)
        if resolved is not None:
            return resolved
    runtime_path = to_runtime_output_path(ref_path)
    return runtime_path or paths.WHOLE_OUTPUT.as_dotted()


def column(
    node_map: NodeMap,
    op_ids: dict[str, str],
    inputs: dict[str, list[str]],
    node_name: str,
    label: str,
    path: str | None,
) -> NodeDict:
    """Build one rowwise column for a referenced node."""
    ref = ColumnRef(
        node_name=node_name, label=label, path=path, op_ids=op_ids, inputs=inputs
    )
    reference = NODE_REFERENCES.get(_node_type(node_map, node_name) or "")
    rule = reference.column if reference is not None else None
    return rule(ref) if rule is not None else _generic_column(ref)


def table_column(
    node_map: NodeMap,
    op_ids: dict[str, str],
    node_name: str,
    label: str,
    path: str | None,
) -> NodeDict:
    """Build one aggregate-table column for a referenced node."""
    ref = ColumnRef(
        node_name=node_name, label=label, path=path, op_ids=op_ids, inputs={}
    )
    reference = NODE_REFERENCES.get(_node_type(node_map, node_name) or "")
    rule = reference.table_column if reference is not None else None
    return rule(ref) if rule is not None else _generic_column(ref)


def retrieval_mode(node_map: NodeMap, node_name: str) -> str | None:
    """The retrieval mode a referenced node carries, when it is a source."""
    return retrieval_mode_for_type(_node_type(node_map, node_name))


def retrieval_mode_for_type(node_type: str | None) -> str | None:
    reference = NODE_REFERENCES.get(node_type or "")
    return reference.retrieval_mode if reference is not None else None


def is_data_source_node(node_map: NodeMap, name: str) -> bool:
    """Whether the named node is a data source rather than an upstream op."""
    node = node_map.get(name)
    if node is None:
        return False
    reference = NODE_REFERENCES.get(node.type)
    return reference is not None and reference.data_source


def find_main_upstream(
    node_name: str,
    incoming: Incoming,
    node_map: NodeMap,
) -> str | None:
    for edge in incoming.get(node_name, []):
        if edge.type != "main":
            continue
        upstream = edge.node
        if not upstream:
            continue
        if is_data_source_node(node_map, upstream):
            continue
        return upstream
    return None


def main_incoming(
    node_name: str,
    incoming: Incoming,
    node_map: NodeMap,
) -> list[str]:
    return [
        edge.node
        for edge in incoming.get(node_name, [])
        if edge.type == "main"
        and edge.node
        and not is_data_source_node(node_map, edge.node)
    ]


def resolve_data_nodes(
    node_name: str,
    incoming: Incoming,
    node_map: NodeMap,
) -> tuple[N8nPostgresNode, N8nS3Node | None]:
    postgres_nodes: list[N8nPostgresNode] = []
    s3_nodes: list[N8nS3Node] = []
    visited: set[str] = set()
    queue = [node_name]
    while queue:
        target = queue.pop(0)
        for edge in incoming.get(target, []):
            if edge.type != "main":
                continue
            src = edge.node
            if not src or src in visited:
                continue
            visited.add(src)
            src_node = node_map.get(src)
            if src_node is None:
                continue
            mode = retrieval_mode_for_type(src_node.type)
            if mode == "sql" and isinstance(src_node, N8nPostgresNode):
                postgres_nodes.append(src_node)
            elif mode == "s3" and isinstance(src_node, N8nS3Node):
                s3_nodes.append(src_node)
            if mode != "sql":
                queue.append(src)
    if len(postgres_nodes) != 1:
        raise ValueError(
            f"n8n data-retrieval node '{node_name}' must have exactly one postgres"
            " input"
        )
    if len(s3_nodes) > 1:
        raise ValueError(
            f"n8n data-retrieval node '{node_name}' has multiple s3 inputs"
        )
    return postgres_nodes[0], s3_nodes[0] if s3_nodes else None
