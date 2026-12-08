"""The YAML document's own constructs: a router, a repeat and a Lambda with ``uses``.

Each is rewritten into ordinary entries before any graph is built, so no
shared entry names them and nothing after the parser sees them.
"""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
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
    LambdaOpEntry,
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


class YamlChatOp(LLMChatSpec, OpEntry):
    """A text chat: its inline or referenced messages, or a prompt template."""

    model_config = _OPEN_YAML

    op: Literal["LLMChatOp"]
    messages: list[MessagePayload] | None = None
    messages_ref: StrictStr | None = None
    prompt: PromptSpec | None = None


class YamlVisionOp(LLMVisionSpec, OpEntry):
    """A vision chat: its messages, or a prompt template, beside its image source."""

    model_config = _OPEN_YAML

    op: Literal["LLMVisionOp"]
    messages: list[MessagePayload] | None = None
    messages_ref: StrictStr | None = None
    prompt: PromptSpec | None = None


class LambdaDoc(LambdaOpEntry):
    """A Python step, with the shared ``functions`` blocks it ``uses``."""

    model_config = _OPEN_YAML

    code: StrictStr = ""
    uses: list[StrictStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def _uses_without_lambda(self) -> Self:
        if not self.uses:
            if not self.code:
                raise ValueError("code: write the function source or name it in 'uses'")
            return self
        if self.code.strip().startswith("lambda"):
            raise ValueError(
                "cannot combine 'uses' with lambda-expression code; write the function "
                "as a 'def'"
            )
        for name in self.uses:
            if self.uses.count(name) > 1:
                raise ValueError(f"uses: names the function {name!r} more than once")
        return self


class RepeatOp(BaseModel):
    """A fixed-count repeat over the op union, with no router or nested repeat."""

    model_config = _OPEN_YAML

    id: StrictStr
    op: Literal["RepeatOp"]
    inputs: list[StrictStr] = Field(default_factory=list)
    max_iter: StrictInt | None = None
    times: StrictInt = Field(ge=1)
    input: StrictStr
    output: StrictStr
    body: list["DocumentOpKindField"] = Field(min_length=1)

    @field_validator("input", "output")
    @classmethod
    def _ref(cls, value: str, info: ValidationInfo) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"requires a non-empty '{info.field_name}'")
        if INPUT_REF in stripped:
            raise ValueError(f"may not use '{INPUT_REF}' in '{info.field_name}'")
        return stripped

    @model_validator(mode="after")
    def _body_shapes(self) -> Self:
        for entry in self.body:
            if entry.op in {"RouterOp", "RepeatOp"}:
                raise ValueError(f"body may not hold a '{entry.op}'")
            if "." in entry.id:
                raise ValueError(f"body id '{entry.id}' may not contain '.'")
        return self

    @property
    def body_ids(self) -> list[str]:
        return [entry.id for entry in self.body]


type DocumentOpKind = (
    DataOpEntry
    | RetrievalOpEntry
    | MessageOpEntry
    | YamlChatOp
    | CompletionOpEntry
    | YamlVisionOp
    | ImageGenOpEntry
    | EmbeddingOpEntry
    | ClassificationOpEntry
    | HttpFetchOpEntry
    | FormatOpEntry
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
