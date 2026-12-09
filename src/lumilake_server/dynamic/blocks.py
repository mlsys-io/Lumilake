"""Internal graph-assembly machinery for dynamic workflow execution.

A dynamic workflow is a YAML document; there is no user-facing Python class
hierarchy to subclass. Each round the planner emits a subgraph of ops in the
Lumilake YAML convention; this module validates the per-op contract and
assembles the round's native graph (the emitted subgraph, plus an
observation LambdaOp and a proposer LLMChatOp unless the proposer is
external). It is an internal implementation detail, not a public extension point.
"""

from collections.abc import Sequence
from typing import Any

from lumilake_server import paths
from lumilake_server.common import GenerationConfig
from lumilake_server.ops.data_ops import MessagePayload
from lumilake_server.ops.entries import (
    ChatOpEntry,
    FormatOpEntry,
    LambdaOpEntry,
    MessageOpEntry,
    OpEntry,
    OpType,
    OutputOpEntry,
)
from lumilake_server.ops.util_ops import serialize_fn
from lumilake_server.parser.common import ParsedGraph

INPUT_NODE_ID = "Symbols"
OBSERVATION_NODE_ID = "observation"
FORMAT_NODE_ID = "format"
MESSAGE_NODE_ID = "message"
PROPOSER_NODE_ID = "proposer"
OUTPUT_NODE_ID = "output"


def _escape_braces(text: str) -> str:
    """Escape braces in a literal message string.

    The runtime renders every literal message through ``str.format_map``, so a
    bare ``{`` in the plan schema or in a library entry's SQL template is read
    as a replacement field and rejected.
    """
    return text.replace("{", "{{").replace("}", "}}")


def observe(args):
    """Observation LambdaOp entry point; the real body is the ``lambda_code``
    the runtime embeds, so this stub only supplies the function name."""
    raise NotImplementedError("observation body is injected at render time")


def fused_round_graph(
    subgraph: ParsedGraph,
    *,
    leaf_ids: list[str],
    export_ids: Sequence[str] = (),
    proposer_system: str,
    proposer_user: str,
    lambda_code: str,
    model: str = "Qwen/Qwen3-8B",
    max_tokens: int = 768,
    temperature: float = 0.4,
    chat_template_kwargs: dict[str, Any] | None = None,
    max_model_len: int | None = None,
    gpu_memory_utilization: float | None = None,
    dtype: str | None = None,
    extra_engine_kwargs: dict[str, Any] | None = None,
    include_proposer: bool = True,
) -> ParsedGraph:
    """Assemble the round graph: the emitted ops plus its output, observation
    and proposer ops, as typed entries."""
    for leaf_id in leaf_ids:
        if leaf_id not in subgraph.ops:
            raise ValueError(f"leaf id {leaf_id!r} not present in the subgraph")
    for export_id in export_ids:
        if export_id not in subgraph.ops:
            raise ValueError(f"export id {export_id!r} not present in the subgraph")

    ops: dict[str, OpEntry] = {**subgraph.ops}
    for leaf_id in leaf_ids:
        ops[f"output_{leaf_id}"] = OutputOpEntry(
            id=f"output_{leaf_id}",
            op=OpType.OUTPUT,
            inputs=[leaf_id],
            name=f"leaf_{leaf_id}",
            path=paths.ITEMS.as_dotted(),
        )
    for export_id in export_ids:
        ops[f"output_export_{export_id}"] = OutputOpEntry(
            id=f"output_export_{export_id}",
            op=OpType.OUTPUT,
            inputs=[export_id],
            name=f"export_{export_id}",
            path=paths.ITEMS.as_dotted(),
        )

    if not include_proposer:
        return ParsedGraph(ops=ops, inputs=subgraph.inputs)

    if leaf_ids:
        rendered_leaves: list[str] = []
        for leaf_id in leaf_ids:
            render_id = f"render_{leaf_id}"
            ops[render_id] = FormatOpEntry(
                id=render_id,
                op=OpType.FORMAT,
                inputs=[leaf_id],
                template="{ref0}",
                format_kwargs={"ref0": leaf_id},
            )
            rendered_leaves.append(render_id)
        ops[OBSERVATION_NODE_ID] = LambdaOpEntry(
            id=OBSERVATION_NODE_ID,
            op=OpType.LAMBDA,
            inputs=rendered_leaves,
            fn_name=observe.__name__,
            code=lambda_code or serialize_fn(observe),
        )
        ops[FORMAT_NODE_ID] = FormatOpEntry(
            id=FORMAT_NODE_ID,
            op=OpType.FORMAT,
            inputs=[OBSERVATION_NODE_ID],
            template=f"{proposer_user}\n\n{{ref0}}",
            format_kwargs={"ref0": OBSERVATION_NODE_ID},
        )
        message_content = FORMAT_NODE_ID
    else:
        message_content = _escape_braces(proposer_user)

    ops[MESSAGE_NODE_ID] = MessageOpEntry(
        id=MESSAGE_NODE_ID,
        op=OpType.MESSAGE,
        inputs=[message_content] if leaf_ids else [],
        messages=[
            MessagePayload(role="system", content=_escape_braces(proposer_system)),
            MessagePayload(role="user", content=message_content),
        ],
    )
    ops[PROPOSER_NODE_ID] = ChatOpEntry(
        id=PROPOSER_NODE_ID,
        op=OpType.CHAT,
        inputs=[MESSAGE_NODE_ID],
        messages=MESSAGE_NODE_ID,
        config=GenerationConfig(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            chat_template_kwargs=chat_template_kwargs,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            extra_engine_kwargs=extra_engine_kwargs,
        ),
    )
    ops[OUTPUT_NODE_ID] = OutputOpEntry(
        id=OUTPUT_NODE_ID,
        op=OpType.OUTPUT,
        inputs=[PROPOSER_NODE_ID],
        name="plan",
        path=paths.WHOLE_OUTPUT.as_dotted(),
    )
    return ParsedGraph(ops=ops, inputs=subgraph.inputs)
