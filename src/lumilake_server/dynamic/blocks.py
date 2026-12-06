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
from lumilake_server.ops import (
    DataOp,
    DataSpec,
    FormatOp,
    FormatSpec,
    LambdaOp,
    LambdaSpec,
    OpMessage,
    OutputOp,
    OutputSpec,
    llm_chat,
    message_data,
    serialize_fn,
)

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
    subgraph: dict[str, dict[str, Any]],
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
) -> dict[str, Any]:
    """Assemble the native graph for one fused round.

    Each leaf and exported op gets an ``OutputOp`` with ``path: items`` so its
    whole result item is archived.
    """
    for leaf_id in leaf_ids:
        if leaf_id not in subgraph:
            raise ValueError(f"leaf id {leaf_id!r} not present in the subgraph")
    for export_id in export_ids:
        if export_id not in subgraph:
            raise ValueError(f"export id {export_id!r} not present in the subgraph")

    ordered: dict[str, Any] = {}
    for node_id, node in subgraph.items():
        ordered[node_id] = node

    leaf_outputs: dict[str, dict[str, Any]] = {}
    for leaf_id in leaf_ids:
        leaf_ref = DataOp(DataSpec(data=[]))
        leaf_ref.id = leaf_id
        output = OutputOp(
            OutputSpec(name=f"leaf_{leaf_id}", path=paths.ITEMS.as_dotted()), leaf_ref
        )
        output.id = f"output_{leaf_id}"
        leaf_outputs[output.id] = output.serialize()
    for export_id in export_ids:
        export_ref = DataOp(DataSpec(data=[]))
        export_ref.id = export_id
        output = OutputOp(
            OutputSpec(name=f"export_{export_id}", path=paths.ITEMS.as_dotted()),
            export_ref,
        )
        output.id = f"output_export_{export_id}"
        leaf_outputs[output.id] = output.serialize()
    for node_id, node in leaf_outputs.items():
        ordered[node_id] = node

    if not include_proposer:
        return ordered

    if leaf_ids:
        leaf_refs = [DataOp(DataSpec(data=[])) for _ in leaf_ids]
        for ref, leaf_id in zip(leaf_refs, leaf_ids):
            ref.id = leaf_id

        rendered_leaves = []
        for ref, leaf_id in zip(leaf_refs, leaf_ids):
            render_op = FormatOp(FormatSpec(template="{ref0}"), ref0=ref)
            render_op.id = f"render_{leaf_id}"
            ordered[render_op.id] = render_op.serialize()
            rendered_leaves.append(render_op)

        observation = LambdaOp(
            rendered_leaves,
            observe,
            spec=LambdaSpec(
                fn_name=observe.__name__, code=lambda_code or serialize_fn(observe)
            ),
        )
        observation.id = OBSERVATION_NODE_ID
        ordered[OBSERVATION_NODE_ID] = observation.serialize()

        format_op = FormatOp(
            FormatSpec(template=f"{proposer_user}\n\n{{ref0}}"), ref0=observation
        )
        format_op.id = FORMAT_NODE_ID
        ordered[FORMAT_NODE_ID] = format_op.serialize()
        user_content: Any = format_op
    else:
        user_content = _escape_braces(proposer_user)

    message_op = message_data(
        [
            OpMessage("system", _escape_braces(proposer_system)),
            OpMessage("user", user_content),
        ]
    )
    message_op.id = MESSAGE_NODE_ID
    ordered[MESSAGE_NODE_ID] = message_op.serialize()

    proposer = llm_chat(
        message_op,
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
        return_history=False,
        cacheable=False,
    )
    proposer.id = PROPOSER_NODE_ID
    ordered[PROPOSER_NODE_ID] = proposer.serialize()

    output = OutputOp(
        OutputSpec(name="plan", path=paths.WHOLE_OUTPUT.as_dotted()), proposer
    )
    output.id = OUTPUT_NODE_ID
    ordered[OUTPUT_NODE_ID] = output.serialize()
    return ordered
