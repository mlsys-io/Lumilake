"""Building each runtime op from its typed entry."""

from lumilake_server.data_specs import NodeRead
from lumilake_server.ops.classification_ops import ClassificationOp
from lumilake_server.ops.data_ops import (
    DataOp,
    DataRetrievalOp,
    InputOp,
    MessageEntry,
    MessageOp,
    MessageSpec,
    OutputOp,
)
from lumilake_server.ops.embedding_ops import EmbeddingOp
from lumilake_server.ops.entries import (
    ChatOpEntry,
    ClassificationOpEntry,
    CompletionOpEntry,
    DataOpEntry,
    EmbeddingOpEntry,
    FormatOpEntry,
    HttpFetchOpEntry,
    ImageGenOpEntry,
    InputOpEntry,
    JoinOpEntry,
    LambdaOpEntry,
    MessageOpEntry,
    OpEntry,
    OutputOpEntry,
    ParseOpEntry,
    RetrievalOpEntry,
    VisionOpEntry,
)
from lumilake_server.ops.http_fetch_ops import HttpFetchOp
from lumilake_server.ops.join_ops import JoinOp
from lumilake_server.ops.llm_ops import (
    ImageGenerationOp,
    LLMChatOp,
    LLMCompletionOp,
    LLMVisionOp,
)
from lumilake_server.ops.ops import Op
from lumilake_server.ops.parse_ops import ParseOp
from lumilake_server.ops.util_ops import FormatOp, LambdaOp, SubmittedFunction


def build_op(entry: OpEntry, other_ops: dict[str, Op]) -> Op:
    """The runtime op one typed entry names, its inputs resolved already."""
    if isinstance(entry, ChatOpEntry):
        return _chat(entry, other_ops)
    if isinstance(entry, CompletionOpEntry):
        completion = LLMCompletionOp(other_ops[entry.prompt], entry)
        if isinstance(entry.rowwise_seed, NodeRead):
            completion.inputs.append(
                _built_before(other_ops, entry.rowwise_seed.node, "rowwise_seed")
            )
        return completion
    if isinstance(entry, VisionOpEntry):
        op = LLMVisionOp(
            other_ops[entry.messages], entry, other_ops.get(entry.image_source)
        )
        op.add_column_producers(other_ops)
        return op
    if isinstance(entry, ImageGenOpEntry):
        return ImageGenerationOp(other_ops[entry.content], entry)
    if isinstance(entry, EmbeddingOpEntry):
        return EmbeddingOp(other_ops[entry.content], entry)
    if isinstance(entry, RetrievalOpEntry):
        return DataRetrievalOp(entry.data_spec, _inputs(entry, other_ops))
    if isinstance(entry, MessageOpEntry):
        return _message(entry, other_ops)
    if isinstance(entry, DataOpEntry):
        return DataOp(entry)
    if isinstance(entry, InputOpEntry):
        return InputOp(entry)
    if isinstance(entry, OutputOpEntry):
        if len(entry.inputs) != 1:
            raise ValueError("OutputOp must have exactly one input")
        return OutputOp(entry, other_ops[entry.inputs[0]])
    if isinstance(entry, ClassificationOpEntry):
        return ClassificationOp(
            other_ops[entry.query], other_ops[entry.candidates], entry
        )
    if isinstance(entry, HttpFetchOpEntry):
        return HttpFetchOp(other_ops[entry.query], entry)
    if isinstance(entry, ParseOpEntry):
        return ParseOp(_inputs(entry, other_ops), entry)
    if isinstance(entry, JoinOpEntry):
        return _join(entry, other_ops)
    if isinstance(entry, FormatOpEntry):
        args = [other_ops[arg] for arg in entry.format_args]
        kwargs = {key: other_ops[value] for key, value in entry.format_kwargs.items()}
        return FormatOp(entry, *args, **kwargs)
    if isinstance(entry, LambdaOpEntry):
        try:
            fn = SubmittedFunction(
                entry.code,
                entry.fn_name,
                seeded=isinstance(entry.seed, NodeRead),
            )
        except ValueError as exc:
            raise ValueError(
                f"Invalid LambdaOp function '{entry.fn_name}': {exc}"
            ) from exc
        return LambdaOp(
            inputs=_inputs(entry, other_ops),
            fn=fn,
            spec=entry,
            sample_value=entry.sample_value,
        )
    raise ValueError(f"unsupported op type {entry.op!r}")


def _inputs(entry: OpEntry, other_ops: dict[str, Op]) -> list[Op]:
    return [other_ops[op_id] for op_id in entry.inputs]


def _chat(entry: ChatOpEntry, other_ops: dict[str, Op]) -> LLMChatOp:
    message = other_ops[entry.messages]
    rowwise_messages_op: Op | None = None
    if entry.rowwise_messages is not None:
        rowwise_messages_op = _built_before(
            other_ops, entry.rowwise_messages.node, "rowwise_messages"
        )
    seed_op: Op | None = None
    if isinstance(entry.rowwise_seed, NodeRead):
        seed_op = _built_before(other_ops, entry.rowwise_seed.node, "rowwise_seed")
    op = LLMChatOp(message, entry, rowwise_messages_op, seed_op, entry.condition)
    op.add_column_producers(other_ops)
    return op


def _message(entry: MessageOpEntry, other_ops: dict[str, Op]) -> MessageOp:
    entries: list[MessageEntry] = []
    inputs: list[Op] = []
    for message in entry.messages:
        source = other_ops.get(message.content)
        if source is None:
            entries.append(MessageEntry(role=message.role, text=message.content))
            continue
        index = next((i for i, op in enumerate(inputs) if op is source), None)
        if index is None:
            index = len(inputs)
            inputs.append(source)
        entries.append(MessageEntry(role=message.role, input=index))
    return MessageOp(MessageSpec(messages=entries), inputs)


def _join(entry: JoinOpEntry, other_ops: dict[str, Op]) -> JoinOp:
    joined = [_built_before(other_ops, name, "input") for name in entry.inputs]
    attach = {
        field: _built_before(other_ops, op_id, f"attach field {field!r}")
        for field, op_id in entry.attach.items()
    }
    return JoinOp(joined, entry, attach)


def _built_before(other_ops: dict[str, Op], op_id: str | None, role: str) -> Op:
    """The op a chat or join reads, from the ops the graph already built."""
    if op_id is None:
        raise ValueError(f"the {role} reference names no node")
    op = other_ops.get(op_id)
    if op is None:
        raise ValueError(
            f"{role} references '{op_id}', which is not built before it; list it in"
            " the op's inputs"
        )
    return op
