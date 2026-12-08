"""The n8n node dispatch: the roles each node type plays, and the one place a
typed node is turned into ops or dependencies by its class."""

from ..n8n_models import (
    N8nAgentNode,
    N8nChainNode,
    N8nChatTriggerNode,
    N8nCodeNode,
    N8nNode,
    N8nPostgresNode,
    N8nS3Node,
)
from . import code, llm, retrieval
from .constants import (
    N8N_AGENT_NODE,
    N8N_CHAIN_TYPE,
    N8N_CHAT_TRIGGER,
    N8N_CODE_NODE,
    N8N_MODEL_NODE_TYPES,
    N8N_POSTGRES_NODE,
    N8N_S3_NODE,
)
from .entries import ChainBuilder, NodeDict, OpContext


def make_ops(
    node: N8nNode, ctx: OpContext, node_name: str
) -> tuple[list[NodeDict], str]:
    """Turn one typed node into Lumilake ops, by its class."""
    match node:
        case N8nChatTriggerNode():
            return code.make_trigger(node, ctx, node_name)
        case N8nChainNode():
            return _make_chain(node, ctx, node_name)
        case N8nAgentNode():
            return llm.make_agent(node, ctx, node_name)
        case N8nCodeNode():
            return code.make_code(node, ctx, node_name)
        case N8nPostgresNode():
            return retrieval.make_postgres(node, ctx, node_name)
        case N8nS3Node():
            return retrieval.make_s3(node, ctx, node_name)
    raise ValueError(f"Unsupported n8n node type '{node.type}'")


def dependencies(node: N8nNode, ctx: OpContext) -> list[str]:
    """The nodes one typed node waits on, by its class."""
    match node:
        case N8nChatTriggerNode():
            return code.trigger_dependencies(node, ctx)
        case N8nChainNode():
            return llm.chain_dependencies(node, ctx)
        case N8nAgentNode():
            return llm.agent_dependencies(node, ctx)
        case N8nCodeNode():
            return code.code_dependencies(node, ctx)
        case N8nPostgresNode():
            return retrieval.postgres_dependencies(node, ctx)
        case N8nS3Node():
            return retrieval.s3_dependencies(node, ctx)
    return []


def _make_chain(
    node: N8nChainNode, ctx: OpContext, node_name: str
) -> tuple[list[NodeDict], str]:
    """Dispatch a chain node to the builder its notes select."""
    plan = llm.chain_plan(node, ctx, node_name)
    notes = plan.notes
    return _chain_builder(notes.op_type, notes.mode)(plan)


def _chain_builder(op_type: str | None, mode: str | None) -> ChainBuilder:
    if op_type is None:
        return llm.build_text_generation
    return CHAIN_BUILDERS.get((op_type, mode), llm.build_text_generation)


CHAIN_BUILDERS: dict[tuple[str, str | None], ChainBuilder] = {
    ("text-generation", None): llm.build_text_generation,
    ("text-generation", "rowwise"): llm.build_rowwise,
    ("text-generation", "aggregate"): llm.build_aggregate,
    ("image-generation", None): llm.build_image_generation,
    ("image-understanding", None): llm.build_image_understanding,
}


_NODE_TYPE_ROLES: dict[str, tuple[bool, bool]] = {
    # type string -> (is_input, can_be_output)
    N8N_CHAT_TRIGGER: (True, False),
    N8N_CHAIN_TYPE: (False, True),
    N8N_CODE_NODE: (False, True),
    N8N_POSTGRES_NODE: (False, False),
    N8N_S3_NODE: (False, False),
    N8N_AGENT_NODE: (False, False),
}

NODE_TYPES: frozenset[str] = frozenset({*_NODE_TYPE_ROLES, *N8N_MODEL_NODE_TYPES})

INPUT_TYPES: frozenset[str] = frozenset(
    node_type for node_type, (is_input, _) in _NODE_TYPE_ROLES.items() if is_input
)
WORK_TYPES: frozenset[str] = frozenset(_NODE_TYPE_ROLES) - INPUT_TYPES
# Ordered, because the walk emits outputs in this order.
OUTPUT_TYPES: tuple[str, ...] = tuple(
    node_type
    for node_type, (_, can_be_output) in _NODE_TYPE_ROLES.items()
    if can_be_output
)
