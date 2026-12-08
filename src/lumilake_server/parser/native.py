"""The one reader of a native graph payload, validated as one document model."""

from typing import Annotated, Any, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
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

_NATIVE = ConfigDict(extra="forbid", populate_by_name=False)
"""A native op payload is exactly its serialized keys, underscored."""


class NativeOp(BaseModel):
    """The wiring keys a native op payload names, in their underscored spelling."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: StrictStr = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")

    @field_validator("inputs", mode="before")
    @classmethod
    def _none_as_empty(cls, value: Any) -> Any:
        return [] if value is None else value


class NativeDataOp(DataOpEntry):
    """A DataOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["DataOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeInputOp(InputOpEntry):
    """An InputOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["InputOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeOutputOp(OutputOpEntry):
    """An OutputOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["OutputOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeRetrievalOp(RetrievalOpEntry):
    """A DataRetrievalOp payload, its spec nested under ``data_spec``."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["DataRetrievalOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeMessageOp(MessageOpEntry):
    """A MessageOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["MessageOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeChatOp(ChatOpEntry):
    """An LLMChatOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["LLMChatOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeCompletionOp(CompletionOpEntry):
    """An LLMCompletionOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["LLMCompletionOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeVisionOp(VisionOpEntry):
    """An LLMVisionOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["LLMVisionOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeImageGenOp(ImageGenOpEntry):
    """An ImageGenerationOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["ImageGenerationOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeEmbeddingOp(EmbeddingOpEntry):
    """An EmbeddingOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["EmbeddingOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeClassificationOp(ClassificationOpEntry):
    """A ClassificationOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["ClassificationOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeHttpFetchOp(HttpFetchOpEntry):
    """An HttpFetchOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["HttpFetchOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeFormatOp(FormatOpEntry):
    """A FormatOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["FormatOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeLambdaOp(LambdaOpEntry):
    """A LambdaOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["LambdaOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeJoinOp(JoinOpEntry):
    """A JoinOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["JoinOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


class NativeParseOp(ParseOpEntry):
    """A ParseOp payload."""

    model_config = _NATIVE

    id: StrictStr = Field(alias="_id")
    op: Literal["ParseOp"] = Field(alias="_op")
    inputs: list[StrictStr] = Field(default_factory=list, alias="_inputs")
    max_iter: StrictInt | None = Field(default=None, alias="_max_iter")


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

_ENTRY_TYPES = (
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
        if error["type"] in {"union_tag_invalid", "union_tag_not_found"}:
            message = message.replace(" found using 'op' | '_op'", " found using 'op'")
        op_id = loc[1] if len(loc) > 1 else None
        if isinstance(op_id, str):
            op_id = authored.get(op_id, op_id)
        path = [part for part in loc[2:] if part not in _ENTRY_TAGS]
        field = ".".join(path)
        where = f"op '{op_id}': " if op_id is not None else ""
        parts.append(f"{where}{field}: {message}" if field else f"{where}{message}")
    return "; ".join(dict.fromkeys(parts))


_ENTRY_TAGS: frozenset[str] = frozenset(
    str(get_args(entry_type.model_fields["op"].annotation)[0])
    for entry_type in _ENTRY_TYPES
)
"""The union tags Pydantic puts in a location beside the op's id."""
