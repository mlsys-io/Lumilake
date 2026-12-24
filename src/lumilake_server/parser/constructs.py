"""The YAML document's own constructs: a router, a repeat and a Lambda with ``uses``.

Each is rewritten into ordinary entries before any graph is built, so no
shared entry names them and nothing after the parser sees them.
"""

from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    Tag,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from lumilake_server.ops.classification_ops import ClassificationConfig
from lumilake_server.ops.data_ops import MessagePayload
from lumilake_server.ops.entries import (
    CompletionOpEntry,
    DataOpEntry,
    EmbeddingOpEntry,
    FormatOpEntry,
    HttpFetchOpEntry,
    ImageGenOpEntry,
    JoinOpEntry,
    MessageOpEntry,
    OpEntry,
    ParseOpEntry,
    RetrievalOpEntry,
)
from lumilake_server.ops.llm_ops import (
    LLMChatSpec,
    LLMVisionSpec,
)
from lumilake_server.ops.router_ops import RouterSpec
from lumilake_server.ops.util_ops import LambdaEntry

INPUT_REF = "$in"
MAX_UNROLLED = 1000

_OPEN_YAML = ConfigDict(extra="forbid", populate_by_name=True)


class RouterOp(RouterSpec):
    """A router: its source, ordered rules, a default branch and an error flag."""

    model_config = _OPEN_YAML

    op: Literal["RouterOp"]


class PromptSpec(BaseModel):
    """A template and the upstream ids its ``{name}`` placeholders read."""

    model_config = _OPEN_YAML

    template: StrictStr
    format_kwargs: dict[StrictStr, StrictStr] = Field(default_factory=dict)


class _NamedModel:
    """Refuses a config mapping that does not name a model, before its dataclass."""

    @field_validator("config", mode="before")
    @classmethod
    def _config_named(cls, value: Any) -> Any:
        if not isinstance(value, dict) or not value.get("model"):
            raise PydanticCustomError(
                "config_model", "requires 'config' with a 'model' field"
            )
        return value


class ChatDoc(LLMChatSpec, _NamedModel, OpEntry):
    """A text chat: its inline or referenced messages, or a prompt template."""

    model_config = _OPEN_YAML

    op: Literal["LLMChatOp"]
    messages: list[MessagePayload] | None = None
    messages_ref: StrictStr | None = None
    prompt: PromptSpec | None = None


class VisionDoc(LLMVisionSpec, _NamedModel, OpEntry):
    """A vision chat: its messages, or a prompt template, beside its image source."""

    model_config = _OPEN_YAML

    op: Literal["LLMVisionOp"]
    messages: list[MessagePayload] | None = None
    messages_ref: StrictStr | None = None
    prompt: PromptSpec | None = None


class LambdaDoc(LambdaEntry, OpEntry):
    """A Python step, with the shared ``functions`` blocks it ``uses``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    op: Literal["LambdaOp"]
    code: StrictStr = ""
    uses: list[StrictStr] = Field(default_factory=list)
    sample_value: Any = None
    clears_markers: StrictBool = Field(default=False, exclude=True)

    @model_validator(mode="after")
    def _uses_without_lambda(self) -> Self:
        if not self.uses:
            if not self.code:
                raise ValueError("write the function source or name it in 'uses'")
            return self
        if self.code.strip().startswith("lambda"):
            raise ValueError(
                "cannot combine 'uses' with lambda-expression code; write the function "
                "as a 'def'"
            )
        for name in self.uses:
            if self.uses.count(name) > 1:
                raise ValueError(f"names the function {name!r} more than once")
        return self


class EmbeddingDoc(EmbeddingOpEntry, _NamedModel):
    """An embedding of the ``input`` reference's text."""

    model_config = _OPEN_YAML

    input: StrictStr
    content: StrictStr = ""

    @model_validator(mode="before")
    @classmethod
    def _content_from_input(cls, value: Any) -> Any:
        if isinstance(value, dict) and "content" not in value:
            return {**value, "content": value.get("input", "")}
        return value


class ImageGenDoc(ImageGenOpEntry):
    """An image generation from the ``content`` reference's value."""

    model_config = _OPEN_YAML

    content: StrictStr


class CompletionDoc(CompletionOpEntry, _NamedModel):
    """A raw-prompt completion of the ``prompt`` reference's value."""

    model_config = _OPEN_YAML

    prompt: StrictStr


class ClassificationDocConfig(ClassificationConfig):
    """A classification op's document config: no key beyond its own."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ClassificationDoc(OpEntry):
    """A classification of a ``query`` reference and its candidates."""

    model_config = _OPEN_YAML

    op: Literal["ClassificationOp"]
    query: StrictStr
    candidates: StrictStr | list[StrictStr]
    config: ClassificationDocConfig


class HttpFetchDoc(HttpFetchOpEntry):
    """A per-row fetch of the ``query`` reference's value."""

    model_config = _OPEN_YAML

    query: StrictStr


class FormatDoc(FormatOpEntry):
    """A ``str.format`` template over the references it names."""

    model_config = _OPEN_YAML

    format_args: list[StrictStr] = Field(default_factory=list)
    format_kwargs: dict[StrictStr, StrictStr] = Field(default_factory=dict)


class RepeatOp(BaseModel):
    """A fixed-count repeat over the op union, which may hold routers and repeats."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: StrictStr
    op: Literal["RepeatOp"]
    inputs: list[StrictStr] = Field(default_factory=list)
    max_iter: StrictInt | None = None
    times: StrictInt
    input: StrictStr
    output: StrictStr
    body: list["DocumentOpKindField"]

    @field_validator("times", mode="before")
    @classmethod
    def _times(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("must be a positive integer")
        return value

    @field_validator("body", mode="before")
    @classmethod
    def _body(cls, value: Any) -> Any:
        if not isinstance(value, list) or not value:
            raise ValueError("must be a non-empty list")
        return value

    @field_validator("input", "output", mode="before")
    @classmethod
    def _ref(cls, value: Any, info: ValidationInfo) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be a non-empty string")
        stripped = value.strip()
        if INPUT_REF in stripped and (
            info.field_name == "output" or stripped != INPUT_REF
        ):
            raise ValueError(f"may not use '{INPUT_REF}'")
        return stripped

    @field_validator("body")
    @classmethod
    def _body_shapes(cls, body: list[Any]) -> list[Any]:
        for entry in body:
            if "." in entry.id:
                raise ValueError(f"id '{entry.id}' may not contain '.'")
        return body

    @property
    def body_ids(self) -> list[str]:
        return [entry.id for entry in self.body]


_KEY_NAME = Annotated[StrictStr, StringConstraints(strip_whitespace=True, min_length=1)]
_SECONDS = Annotated[StrictInt | StrictFloat, Field(gt=0, allow_inf_nan=False)]


class RowRepeatOp(BaseModel):
    """A keyed repeat: one bounded loop per row, with a stop flag and deadlines."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: StrictStr
    op: Literal["RepeatOp"]
    input: StrictStr
    output: StrictStr
    key: _KEY_NAME
    until: _KEY_NAME
    max_iter: StrictInt = Field(ge=1)
    attempt_seconds: tuple[_SECONDS, _SECONDS]
    body: list["DocumentOpKindField"]

    @field_validator("body", mode="before")
    @classmethod
    def _body(cls, value: Any) -> Any:
        if not isinstance(value, list) or not value:
            raise ValueError("must be a non-empty list")
        return value

    @field_validator("input", "output", mode="before")
    @classmethod
    def _ref(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be a non-empty string")
        stripped = value.strip()
        if INPUT_REF in stripped:
            raise ValueError(f"may not use '{INPUT_REF}'")
        return stripped

    @field_validator("body")
    @classmethod
    def _body_shapes(cls, body: list[Any]) -> list[Any]:
        for entry in body:
            if entry.op == "RepeatOp":
                raise ValueError(f"may not hold a '{entry.op}'")
            if "." in entry.id:
                raise ValueError(f"id '{entry.id}' may not contain '.'")
        return body

    @model_validator(mode="after")
    def _distinct_columns(self) -> Self:
        if self.key == self.until:
            raise ValueError("key and until must name different row fields")
        return self

    @property
    def body_ids(self) -> list[str]:
        return [entry.id for entry in self.body]


type DocumentOpKind = (
    DataOpEntry
    | RetrievalOpEntry
    | MessageOpEntry
    | ChatDoc
    | CompletionDoc
    | VisionDoc
    | ImageGenDoc
    | EmbeddingDoc
    | ClassificationDoc
    | HttpFetchDoc
    | FormatDoc
    | LambdaDoc
    | JoinOpEntry
    | ParseOpEntry
    | RouterOp
    | RepeatOp
    | RowRepeatOp
)
"""Every op a YAML document holds: a typed entry, a router, or a repeat.

It is `OpEntryKind` with its Lambda entry carrying the document's ``uses``
block, plus the two constructs the parser rewrites before a graph is built.
"""

type DocumentOp = OpEntry | RouterOp | RepeatOp | RowRepeatOp
"""Every op a YAML document holds, for annotating a parser's sequences."""

_OP_TAGS: frozenset[str] = frozenset(
    {
        "DataOp",
        "DataRetrievalOp",
        "MessageOp",
        "LLMChatOp",
        "LLMCompletionOp",
        "LLMVisionOp",
        "ImageGenerationOp",
        "EmbeddingOp",
        "ClassificationOp",
        "HttpFetchOp",
        "FormatOp",
        "LambdaOp",
        "JoinOp",
        "ParseOp",
        "RouterOp",
        "RepeatOp",
    }
)
_ROW_REPEAT_FIELDS: tuple[str, ...] = ("key", "until", "attempt_seconds")


def _document_op_form(value: Any) -> Any:
    """Refuse an op entry that is not a mapping or names an unsupported op."""
    if isinstance(value, BaseModel):
        return value
    if not isinstance(value, dict):
        raise PydanticCustomError(
            "model_attributes_type",
            "Input should be a valid dictionary or object to extract fields from",
        )
    op = value.get("op")
    if op is None:
        raise PydanticCustomError(
            "union_tag_not_found", "Unable to extract tag using discriminator 'op'"
        )
    if not isinstance(op, str) or op not in _OP_TAGS:
        raise PydanticCustomError(
            "union_tag_invalid",
            "Input tag '{tag}' found using 'op' does not match any of the "
            "expected tags: {expected}",
            {"tag": str(op), "expected": sorted(_OP_TAGS)},
        )
    return value


def _document_op_tag(value: Any) -> str:
    """The choice tag of one op entry, keyed on its ``op`` and repeat form."""
    if isinstance(value, RowRepeatOp):
        return "RowRepeatOp"
    if isinstance(value, RepeatOp):
        return "RepeatOp"
    if isinstance(value, (OpEntry, RouterOp)):
        return value.op
    if isinstance(value, dict):
        op = value.get("op")
        if op == "RepeatOp":
            if any(field in value for field in _ROW_REPEAT_FIELDS):
                return "RowRepeatOp"
            return "RepeatOp"
        if isinstance(op, str):
            return op
    return ""


DocumentOpKindField = Annotated[
    Annotated[DataOpEntry, Tag("DataOp")]
    | Annotated[RetrievalOpEntry, Tag("DataRetrievalOp")]
    | Annotated[MessageOpEntry, Tag("MessageOp")]
    | Annotated[ChatDoc, Tag("LLMChatOp")]
    | Annotated[CompletionDoc, Tag("LLMCompletionOp")]
    | Annotated[VisionDoc, Tag("LLMVisionOp")]
    | Annotated[ImageGenDoc, Tag("ImageGenerationOp")]
    | Annotated[EmbeddingDoc, Tag("EmbeddingOp")]
    | Annotated[ClassificationDoc, Tag("ClassificationOp")]
    | Annotated[HttpFetchDoc, Tag("HttpFetchOp")]
    | Annotated[FormatDoc, Tag("FormatOp")]
    | Annotated[LambdaDoc, Tag("LambdaOp")]
    | Annotated[JoinOpEntry, Tag("JoinOp")]
    | Annotated[ParseOpEntry, Tag("ParseOp")]
    | Annotated[RouterOp, Tag("RouterOp")]
    | Annotated[RepeatOp, Tag("RepeatOp")]
    | Annotated[RowRepeatOp, Tag("RowRepeatOp")],
    Discriminator(_document_op_tag),
    BeforeValidator(_document_op_form),
]
"""The document union as a field validates it, told apart on ``op``."""


RepeatOp.model_rebuild(_types_namespace={"DocumentOpKindField": DocumentOpKindField})
RowRepeatOp.model_rebuild(_types_namespace={"DocumentOpKindField": DocumentOpKindField})
