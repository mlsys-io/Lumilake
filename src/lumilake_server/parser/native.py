"""The one reader of a native graph payload, validated as one document model."""

from typing import Annotated, Any, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    Tag,
    ValidationError,
)

from lumilake_server.data_specs import SEED_FORM_TAGS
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
from .keyed_seed import rewrite_native_keys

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


type NativeOpKind = (
    Annotated[NativeDataOp, Tag("DataOp")]
    | Annotated[NativeInputOp, Tag("InputOp")]
    | Annotated[NativeOutputOp, Tag("OutputOp")]
    | Annotated[NativeRetrievalOp, Tag("DataRetrievalOp")]
    | Annotated[NativeMessageOp, Tag("MessageOp")]
    | Annotated[NativeChatOp, Tag("LLMChatOp")]
    | Annotated[NativeCompletionOp, Tag("LLMCompletionOp")]
    | Annotated[NativeVisionOp, Tag("LLMVisionOp")]
    | Annotated[NativeImageGenOp, Tag("ImageGenerationOp")]
    | Annotated[NativeEmbeddingOp, Tag("EmbeddingOp")]
    | Annotated[NativeClassificationOp, Tag("ClassificationOp")]
    | Annotated[NativeHttpFetchOp, Tag("HttpFetchOp")]
    | Annotated[NativeFormatOp, Tag("FormatOp")]
    | Annotated[NativeLambdaOp, Tag("LambdaOp")]
    | Annotated[NativeJoinOp, Tag("JoinOp")]
    | Annotated[NativeParseOp, Tag("ParseOp")]
)
"""One native op payload of any kind, each told apart by its own ``_op`` tag."""


def _tagged(member: Any) -> tuple[type[BaseModel], str]:
    """The entry model and tag one member of :data:`NativeOpKind` carries."""
    entry_type, tag = get_args(member)
    if not isinstance(tag, Tag):
        raise TypeError(f"{member!r} carries no tag")
    return entry_type, tag.tag


NATIVE_BY_TAG: dict[str, type[BaseModel]] = {
    tag: entry_type
    for entry_type, tag in map(_tagged, get_args(NativeOpKind.__value__))
}
"""The native op model for each ``_op`` tag."""

_ENTRY_TAGS: frozenset[str] = frozenset(NATIVE_BY_TAG)
"""The tags a native payload's ``_op`` may name."""


def _native_tag(value: Any) -> str | None:
    """The ``_op`` a native payload names, read before its model validates."""
    if isinstance(value, dict):
        op = value.get("_op")
        return op if isinstance(op, str) else None
    if isinstance(value, OpEntry):
        return value.op
    return None


NativeOpKindField = Annotated[
    NativeOpKind,
    Discriminator(
        _native_tag,
        custom_error_type="op_type",
        custom_error_message=f"'_op' must be one of {sorted(_ENTRY_TAGS)}",
    ),
]
"""One native op payload, told apart on its ``_op`` tag."""


class NativeGraphDocument(BaseModel):
    """A native graph submission: its ops by id, and its inputs.

    A wrapped submission carries its graph under ``graph``; the envelope's own
    keys beside it (a seed, a note) belong to the entry, not the graph, so they
    are not read here. A bare payload has no envelope: every top-level key is
    an op, so a key that is not one is refused.
    """

    model_config = ConfigDict(extra="forbid")

    graph: dict[StrictStr, NativeOpKindField]
    inputs: dict[StrictStr, list[StrictStr]] = Field(default_factory=dict)


def native_payload(entry: OpEntry) -> dict[str, Any]:
    """One entry as the underscored payload a native graph names."""
    return (
        NATIVE_BY_TAG[entry.op]
        .model_validate(entry.model_dump(exclude={"uses"}), by_name=True)
        .model_dump(mode="json", by_alias=True, exclude_none=True)
    )


class NativeWorkflowPayload(BaseModel):
    """A native workflow submission, as one typed envelope.

    A wrapped submission carries its ops under ``graph``; the envelope's other
    keys beside it (its own ``inputs``, a note) belong to the entry, not the
    graph, so they are not read. A bare payload has every top-level key as an
    op, except the reserved ``seed``.
    """

    model_config = ConfigDict(extra="ignore")

    graph: dict[StrictStr, Any]
    """The ops as written; the typed reader validates each one."""
    seed: StrictInt = 0
    fuse_python_steps: StrictBool = False


def read_native_payload(payload: dict[str, Any], where: str) -> NativeWorkflowPayload:
    """One native submission's graph and job seed, validated once."""
    if "graph" in payload:
        document = payload
    else:
        document = {
            "graph": {
                key: op
                for key, op in payload.items()
                if key not in {"seed", "fuse_python_steps"}
            },
            "seed": payload.get("seed", 0),
            "fuse_python_steps": payload.get("fuse_python_steps", False),
        }
    try:
        return NativeWorkflowPayload.model_validate(document)
    except ValidationError as exc:
        raise ValueError(f"{where}: {_problems(exc, {})}") from None


def read_native_graph(
    payload: NativeWorkflowPayload,
    inputs: dict[str, list[str]] | None = None,
    where: str = "workflow",
    authored: dict[str, str] | None = None,
) -> ParsedGraph:
    """Read a native graph payload once, naming the op and field on failure.

    A key-form seed is first rewritten into the row function it generates, so
    the entry the typed reader validates is the one the YAML lowering would
    produce. The payload's seed is the draw that function folds into its hash.
    """
    names = {} if authored is None else authored
    document: dict[str, Any] = {
        "graph": payload.graph,
        "inputs": {} if inputs is None else inputs,
    }
    try:
        document["graph"] = rewrite_native_keys(payload.graph, job_seed=payload.seed)
    except (ValueError, ValidationError) as exc:
        raise ValueError(f"{where}: {_rewrite_error(exc, names)}") from None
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
    return ParsedGraph(
        ops=ops,
        inputs=inputs or {},
        seed=payload.seed,
        fuse_python_steps=payload.fuse_python_steps,
    )


def _rewrite_error(exc: ValueError | ValidationError, authored: dict[str, str]) -> str:
    """A keyed-seed rewrite failure as the op it names and its message."""
    if isinstance(exc, ValidationError):
        return _problems(exc, authored)
    return str(exc)


def _problems(exc: ValidationError, authored: dict[str, str]) -> str:
    """Each error as the op, the user's field path and the message."""
    parts: list[str] = []
    for error in exc.errors():
        loc = [str(part) for part in error["loc"]]
        message = error["msg"].removeprefix("Value error, ")
        in_graph = len(loc) > 1 and loc[0] == "graph"
        op_id = authored.get(loc[1], loc[1]) if in_graph else None
        named = loc[2:] if in_graph else loc
        path = [part for part in named if part not in _ENTRY_TAGS | SEED_FORM_TAGS]
        field = ".".join(path)
        where = f"op '{op_id}': " if op_id is not None else ""
        parts.append(f"{where}{field}: {message}" if field else f"{where}{message}")
    return "; ".join(dict.fromkeys(parts))
