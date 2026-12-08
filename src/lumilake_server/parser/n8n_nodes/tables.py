"""The n8n node dispatch: the one place a typed node is turned into its ops or
its dependencies, by its class."""

from lumilake_server.ops.entries import OpEntry

from ..n8n_models import (
    N8nAgentNode,
    N8nChainNode,
    N8nChatTriggerNode,
    N8nCodeNode,
    N8nModelNode,
    N8nNode,
    N8nPostgresNode,
    N8nS3Node,
    N8nUnknownNode,
)
from . import code, llm, retrieval
from .entries import ChainBuilder, OpContext


def make_ops(
    node: N8nNode, ctx: OpContext, node_name: str
) -> tuple[list[OpEntry], str]:
    """Turn one typed node into its op entries, by its class."""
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
        case N8nModelNode() | N8nUnknownNode():
            # Neither reaches the walk: a model node is a connection target and
            # an unknown node type is refused before dispatch.
            raise ValueError(f"Unsupported n8n node types: ['{node.type}']")


def dependencies(node: N8nNode, ctx: OpContext) -> list[str]:
    """The nodes one typed node waits on, by its class."""
    match node:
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
        case N8nChatTriggerNode() | N8nModelNode() | N8nUnknownNode():
            return []


def _make_chain(
    node: N8nChainNode, ctx: OpContext, node_name: str
) -> tuple[list[OpEntry], str]:
    """Dispatch a chain node to the builder its notes select."""
    plan = llm.chain_plan(node, ctx, node_name)
    notes = plan.notes
    return _chain_builder(notes.op_type, notes.mode)(plan)


def _chain_builder(op_type: str | None, mode: str | None) -> ChainBuilder:
    if op_type is None:
        return llm.build_text_generation
    return CHAIN_BUILDERS.get((op_type, mode)) or CHAIN_BUILDERS.get(
        (op_type, None), llm.build_text_generation
    )


CHAIN_BUILDERS: dict[tuple[str, str | None], ChainBuilder] = {
    ("text-generation", None): llm.build_text_generation,
    ("text-generation", "rowwise"): llm.build_rowwise,
    ("text-generation", "aggregate"): llm.build_aggregate,
    ("image-generation", None): llm.build_image_generation,
    ("image-understanding", None): llm.build_image_understanding,
}
