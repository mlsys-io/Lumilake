"""The YAML document's own constructs: a router, a repeat and a Lambda with ``uses``.

Each is rewritten into ordinary entries before any graph is built, so no
shared entry names them and nothing after the parser sees them.
"""

from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationInfo,
    field_validator,
    model_validator,
)

from lumilake_server.ops.data_ops import MessagePayload
from lumilake_server.ops.entries import (
    ClassificationOpEntry,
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


class ChatDoc(LLMChatSpec, OpEntry):
    """A text chat: its inline or referenced messages, or a prompt template."""

    model_config = _OPEN_YAML

    op: Literal["LLMChatOp"]
    messages: list[MessagePayload] | None = None
    messages_ref: StrictStr | None = None
    prompt: PromptSpec | None = None

    @model_validator(mode="after")
    def _config_named(self) -> Self:
        """The config names its model, so a refusal is the op's own."""
        if not self.config.model:
            raise ValueError("requires 'config' with a 'model' field")
        return self


class VisionDoc(LLMVisionSpec, OpEntry):
    """A vision chat: its messages, or a prompt template, beside its image source."""

    model_config = _OPEN_YAML

    op: Literal["LLMVisionOp"]
    messages: list[MessagePayload] | None = None
    messages_ref: StrictStr | None = None
    prompt: PromptSpec | None = None

    @model_validator(mode="after")
    def _config_named(self) -> Self:
        if not self.config.model:
            raise ValueError("requires 'config' with a 'model' field")
        return self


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


class EmbeddingDoc(EmbeddingOpEntry):
    """An embedding of the ``input`` reference's text."""

    model_config = _OPEN_YAML

    input: StrictStr
    content: StrictStr = ""

    @model_validator(mode="after")
    def _config_named(self) -> Self:
        if not self.config.model:
            raise ValueError("requires 'config' with a 'model' field")
        return self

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


class CompletionDoc(CompletionOpEntry):
    """A raw-prompt completion of the ``prompt`` reference's value."""

    model_config = _OPEN_YAML

    prompt: StrictStr

    @model_validator(mode="after")
    def _config_named(self) -> Self:
        if not self.config.model:
            raise ValueError("requires 'config' with a 'model' field")
        return self


class ClassificationDoc(ClassificationOpEntry):
    """A classification of the ``query`` and ``candidates`` references."""

    model_config = _OPEN_YAML

    query: StrictStr
    candidates: StrictStr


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
    """A fixed-count repeat over the op union, with no router or nested repeat."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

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

    @model_validator(mode="after")
    def _known_fields(self) -> Self:
        unknown = sorted(self.model_extra or {})
        if unknown:
            raise ValueError(f"has unknown fields: {unknown}")
        return self

    @field_validator("input", "output", mode="before")
    @classmethod
    def _ref(cls, value: Any, info: ValidationInfo) -> str:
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
            if entry.op in {"RouterOp", "RepeatOp"}:
                raise ValueError(f"may not hold a '{entry.op}'")
            if "." in entry.id:
                raise ValueError(f"id '{entry.id}' may not contain '.'")
        return body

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
)
"""Every op a YAML document holds: a typed entry, a router, or a repeat.

It is `OpEntryKind` with its Lambda entry carrying the document's ``uses``
block, plus the two constructs the parser rewrites before a graph is built.
"""

type DocumentOp = OpEntry | RouterOp | RepeatOp
"""Every op a YAML document holds, for annotating a parser's sequences."""

DocumentOpKindField = Annotated[DocumentOpKind, Field(discriminator="op")]
"""The document union as a field validates it, told apart on ``op``."""


RepeatOp.model_rebuild()
