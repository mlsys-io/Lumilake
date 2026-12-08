"""The one reader of a native graph payload, validated as one document model."""

from typing import Annotated, Any, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    ValidationError,
)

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
from lumilake_server.utils.retrieval_spec import CHECK_ROW_ORDER

from .common import ParsedGraph

_NATIVE = ConfigDict(
    extra="forbid",
    validate_by_name=False,
    validate_by_alias=True,
    alias_generator=lambda name: (
        f"_{name}" if name in {"id", "op", "inputs", "max_iter"} else name
    ),
)
"""A native op payload is exactly its serialized keys, underscored."""


class NativeDataOp(DataOpEntry):
    """A DataOp payload."""

    model_config = _NATIVE


class NativeInputOp(InputOpEntry):
    """An InputOp payload."""

    model_config = _NATIVE


class NativeOutputOp(OutputOpEntry):
    """An OutputOp payload."""

    model_config = _NATIVE


class NativeRetrievalOp(RetrievalOpEntry):
    """A DataRetrievalOp payload, its spec nested under ``data_spec``."""

    model_config = _NATIVE


class NativeMessageOp(MessageOpEntry):
    """A MessageOp payload."""

    model_config = _NATIVE


class NativeChatOp(ChatOpEntry):
    """An LLMChatOp payload."""

    model_config = _NATIVE


class NativeCompletionOp(CompletionOpEntry):
    """An LLMCompletionOp payload."""

    model_config = _NATIVE


class NativeVisionOp(VisionOpEntry):
    """An LLMVisionOp payload."""

    model_config = _NATIVE


class NativeImageGenOp(ImageGenOpEntry):
    """An ImageGenerationOp payload."""

    model_config = _NATIVE


class NativeEmbeddingOp(EmbeddingOpEntry):
    """An EmbeddingOp payload."""

    model_config = _NATIVE


class NativeClassificationOp(ClassificationOpEntry):
    """A ClassificationOp payload."""

    model_config = _NATIVE


class NativeHttpFetchOp(HttpFetchOpEntry):
    """An HttpFetchOp payload."""

    model_config = _NATIVE


class NativeFormatOp(FormatOpEntry):
    """A FormatOp payload."""

    model_config = _NATIVE


class NativeLambdaOp(LambdaOpEntry):
    """A LambdaOp payload."""

    model_config = _NATIVE


class NativeJoinOp(JoinOpEntry):
    """A JoinOp payload."""

    model_config = _NATIVE


class NativeParseOp(ParseOpEntry):
    """A ParseOp payload."""

    model_config = _NATIVE


_ENTRY_TYPES: tuple[type[OpEntry], ...] = (
    NativeDataOp,
    NativeInputOp,
    NativeOutputOp,
    NativeRetrievalOp,
    NativeMessageOp,
    NativeChatOp,
    NativeCompletionOp,
    NativeVisionOp,
    NativeImageGenOp,
    NativeEmbeddingOp,
    NativeClassificationOp,
    NativeHttpFetchOp,
    NativeFormatOp,
    NativeLambdaOp,
    NativeJoinOp,
    NativeParseOp,
)
"""One native op model per entry type."""

type NativeOpKind = (
    NativeDataOp
    | NativeInputOp
    | NativeOutputOp
    | NativeRetrievalOp
    | NativeMessageOp
    | NativeChatOp
    | NativeCompletionOp
    | NativeVisionOp
    | NativeImageGenOp
    | NativeEmbeddingOp
    | NativeClassificationOp
    | NativeHttpFetchOp
    | NativeFormatOp
    | NativeLambdaOp
    | NativeJoinOp
    | NativeParseOp
)
"""One native op payload of any kind; each is its entry in the native spelling."""

NativeOpKindField = Annotated[NativeOpKind, Field(discriminator="op")]
"""One native op payload, told apart on ``op``."""


class NativeGraphDocument(BaseModel):
    """A native graph submission: its ops by id, and its inputs.

    A wrapped submission carries its graph under ``graph``; the submission
    envelope's own keys beside it (a seed, a note) belong to the entry, not the
    graph, so they are ignored here. A bare payload has no envelope: every
    top-level key is an op, so a key that is not one is refused.
    """

    model_config = ConfigDict(extra="ignore")

    graph: dict[StrictStr, NativeOpKindField]
    inputs: dict[StrictStr, list[StrictStr]] = Field(default_factory=dict)


def native_payload(entry: OpEntry) -> dict[str, Any]:
    """One entry as the underscored payload a native graph names."""
    native_type = next(
        native
        for native in _ENTRY_TYPES
        if str(get_args(native.model_fields["op"].annotation)[0]) == entry.op
    )
    fields = entry.model_dump(exclude_none=True)
    wire: dict[str, Any] = {
        "_id": fields.pop("id"),
        "_op": fields.pop("op"),
        "_inputs": fields.pop("inputs"),
    }
    if "max_iter" in fields:
        wire["_max_iter"] = fields.pop("max_iter")
    return native_type.model_validate({**wire, **fields}).model_dump(
        mode="json", by_alias=True, exclude_none=True
    )


def read_native_graph(
    payload: Any,
    inputs: dict[str, list[str]] | None = None,
    where: str = "workflow",
    authored: dict[str, str] | None = None,
) -> ParsedGraph:
    """Read a native graph payload once, naming the op and field on failure."""
    names = {} if authored is None else authored
    if not isinstance(payload, dict):
        raise ValueError(f"{where} must be an object")
    document = payload if "graph" in payload else {"graph": payload}
    try:
        parsed = NativeGraphDocument.model_validate(
            document, context={CHECK_ROW_ORDER: True}
        )
    except ValidationError as exc:
        raise ValueError(f"{where}: {_problems(exc, names)}") from None
    for op_id, entry in parsed.graph.items():
        if entry.id != op_id:
            raise ValueError(
                f"{where}: op '{op_id}' carries the id '{entry.id}'; a graph key and"
                " its op's '_id' must name the same op"
            )
    ops: dict[str, OpEntry] = {op_id: entry for op_id, entry in parsed.graph.items()}
    effective_inputs = inputs if inputs is not None else parsed.inputs
    return ParsedGraph(ops=ops, inputs=effective_inputs)


def _problems(exc: ValidationError, authored: dict[str, str]) -> str:
    """Each error as the op, the user's field path and the message."""
    parts: list[str] = []
    for error in exc.errors():
        loc = [str(part) for part in error["loc"]]
        message = error["msg"].removeprefix("Value error, ")
        in_graph = len(loc) > 1 and loc[0] == "graph"
        op_id = authored.get(loc[1], loc[1]) if in_graph else None
        named = loc[2:] if in_graph else loc
        path = [part for part in named if part not in _ENTRY_TAGS]
        field = ".".join(path)
        where = f"op '{op_id}': " if op_id is not None else ""
        parts.append(f"{where}{field}: {message}" if field else f"{where}{message}")
    return "; ".join(dict.fromkeys(parts))


_ENTRY_TAGS: frozenset[str] = frozenset(
    str(get_args(entry_type.model_fields["op"].annotation)[0])
    for entry_type in _ENTRY_TYPES
)
"""The union tags Pydantic puts in a location beside the op's id."""
