"""The YAML document's own constructs: a router, a repeat and a Lambda with ``uses``.

Each is rewritten into ordinary entries before any graph is built, so no
shared entry names them and nothing after the parser sees them.
"""

import math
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


_ROW_REPEAT_FIELDS: tuple[str, ...] = ("key", "until", "attempt_seconds")


def _not_none(value: Any) -> bool:
    return value is None


class RepeatOp(BaseModel):
    """A repeat over the op union: fixed-count, or keyed per row with a deadline.

    A fixed-count repeat holds a router but no nested repeat and unrolls before
    any id. A keyed repeat names a row key, a stop flag and two attempt
    deadlines; it holds a router but no nested repeat and keeps its body as one
    per-row plan.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: StrictStr
    op: Literal["RepeatOp"]
    inputs: list[StrictStr] = Field(default_factory=list)
    max_iter: StrictInt | None = None
    times: StrictInt | None = Field(default=None, exclude_if=_not_none)
    key: StrictStr | None = Field(default=None, exclude_if=_not_none)
    until: StrictStr | None = Field(default=None, exclude_if=_not_none)
    attempt_seconds: list[float] | None = Field(default=None, exclude_if=_not_none)
    input: StrictStr
    output: StrictStr
    body: list["DocumentOpKindField"]

    @model_validator(mode="before")
    @classmethod
    def _form(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        if not any(field in value for field in _ROW_REPEAT_FIELDS):
            if "times" not in value or value["times"] is None:
                raise ValueError("times: Field required")
            return value
        if "times" in value:
            raise ValueError("may not set 'times' beside keyed row fields")
        for field in _ROW_REPEAT_FIELDS:
            if field not in value:
                raise ValueError(f"{field}: Field required")
            if value[field] is None:
                raise ValueError(f"{field}: must not be null")
        if value.get("inputs"):
            raise ValueError("inputs: not permitted; a body op lists its own inputs")
        normalized = dict(value)
        limit = normalized.get("max_iter")
        if limit is None:
            raise ValueError("max_iter: Field required")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("max_iter: must be a positive integer")
        for field in ("key", "until"):
            named = normalized[field]
            if not isinstance(named, str) or not named.strip():
                raise ValueError(f"{field}: must be a non-empty string")
            normalized[field] = named.strip()
        if normalized["key"] == normalized["until"]:
            raise ValueError("key and until must name different row fields")
        normalized["attempt_seconds"] = _attempt_seconds(normalized["attempt_seconds"])
        return normalized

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

    @property
    def body_ids(self) -> list[str]:
        return [entry.id for entry in self.body]

    @property
    def keyed(self) -> bool:
        """Whether the repeat runs one bounded loop per keyed row."""
        return self.key is not None


def _attempt_seconds(value: Any) -> list[float]:
    """The two positive finite attempt deadlines, initial then subsequent."""
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(
            "attempt_seconds: must be a list of two positive numbers, "
            "initial then subsequent"
        )
    seconds: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("attempt_seconds: each deadline must be a number")
        if not math.isfinite(item) or item <= 0:
            raise ValueError(
                "attempt_seconds: each deadline must be finite and positive"
            )
        seconds.append(float(item))
    return seconds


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
