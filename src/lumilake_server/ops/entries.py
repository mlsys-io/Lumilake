"""Format-agnostic typed op entries: one closed model per op type, each the op's
own fields plus the references its builder wires."""

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
)

from lumilake_server.data_specs import ParseSpec
from lumilake_server.ops.classification_ops import ClassificationSpec
from lumilake_server.ops.data_ops import (
    DataSpec,
    InputSpec,
    MessagePayloadList,
    OutputSpec,
)
from lumilake_server.ops.http_fetch_ops import HttpFetchSpec
from lumilake_server.ops.join_ops import JoinSpec
from lumilake_server.ops.llm_ops import (
    LLMChatSpec,
    LLMCompletionSpec,
    LLMSpec,
    LLMVisionSpec,
)
from lumilake_server.ops.util_ops import FormatSpec, LambdaSpec
from lumilake_server.utils.retrieval_spec import RetrievalSpec

CLOSED = ConfigDict(extra="forbid", populate_by_name=True)


class OpEntry(BaseModel):
    """The wiring every op entry carries: its ids, its inputs and its loop cap."""

    model_config = CLOSED

    id: StrictStr
    op: StrictStr
    inputs: list[StrictStr] = Field(default_factory=list)
    max_iter: StrictInt | None = None

    @field_validator("id", "op")
    @classmethod
    def _named(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip()

    @field_validator("inputs", mode="before")
    @classmethod
    def _none_as_empty(cls, value: Any) -> Any:
        return [] if value is None else value


class DataOpEntry(DataSpec, OpEntry):
    """An inline literal row list."""

    model_config = CLOSED

    op: Literal["DataOp"]


class InputOpEntry(InputSpec, OpEntry):
    """A workflow input placeholder by name."""

    model_config = CLOSED

    op: Literal["InputOp"]


class OutputOpEntry(OutputSpec, OpEntry):
    """A workflow output reading its single input."""

    model_config = CLOSED

    op: Literal["OutputOp"]


class RetrievalOpEntry(RetrievalSpec, OpEntry):
    """A lumid-data retrieval with its typed data spec."""

    model_config = CLOSED

    op: Literal["DataRetrievalOp"]


class MessageOpEntry(MessagePayloadList, OpEntry):
    """A role/content message list."""

    model_config = CLOSED

    op: Literal["MessageOp"]


class ChatOpEntry(LLMChatSpec, OpEntry):
    """A text chat, row-wise or aggregate."""

    model_config = CLOSED

    op: Literal["LLMChatOp"]
    messages: StrictStr


class CompletionOpEntry(LLMCompletionSpec, OpEntry):
    """A raw-prompt completion."""

    model_config = CLOSED

    op: Literal["LLMCompletionOp"]
    prompt: StrictStr


class VisionOpEntry(LLMVisionSpec, OpEntry):
    """A vision chat over an image column."""

    model_config = CLOSED

    op: Literal["LLMVisionOp"]
    messages: StrictStr


class ImageGenOpEntry(LLMSpec, OpEntry):
    """An image generation from a prompt column."""

    model_config = CLOSED

    op: Literal["ImageGenerationOp"]
    content: StrictStr


class EmbeddingOpEntry(LLMSpec, OpEntry):
    """An embedding of a text column."""

    model_config = CLOSED

    op: Literal["EmbeddingOp"]
    content: StrictStr


class ClassificationOpEntry(ClassificationSpec, OpEntry):
    """A cross-encoder classification of query/candidate columns."""

    model_config = CLOSED

    op: Literal["ClassificationOp"]
    query: StrictStr
    candidates: StrictStr


class HttpFetchOpEntry(HttpFetchSpec, OpEntry):
    """A per-row HTTP fetch with a bounded request config."""

    model_config = CLOSED

    op: Literal["HttpFetchOp"]
    query: StrictStr


class FormatOpEntry(FormatSpec, OpEntry):
    """A str.format template over upstream outputs."""

    model_config = CLOSED

    op: Literal["FormatOp"]
    format_args: list[StrictStr] = Field(default_factory=list)
    format_kwargs: dict[StrictStr, StrictStr] = Field(default_factory=dict)


class LambdaOpEntry(LambdaSpec, OpEntry):
    """A Python step, with its source and task settings."""

    model_config = CLOSED

    op: Literal["LambdaOp"]
    sample_value: Any = None


class JoinOpEntry(JoinSpec, OpEntry):
    """A keyed join of row columns and attaches."""

    model_config = CLOSED

    op: Literal["JoinOp"]


class ParseOpEntry(ParseSpec, OpEntry):
    """A per-row parse into JSON or a regex."""

    model_config = CLOSED

    op: Literal["ParseOp"]


type OpEntryKind = (
    DataOpEntry
    | InputOpEntry
    | OutputOpEntry
    | RetrievalOpEntry
    | MessageOpEntry
    | ChatOpEntry
    | CompletionOpEntry
    | VisionOpEntry
    | ImageGenOpEntry
    | EmbeddingOpEntry
    | ClassificationOpEntry
    | HttpFetchOpEntry
    | FormatOpEntry
    | LambdaOpEntry
    | JoinOpEntry
    | ParseOpEntry
)
"""One typed op entry of any kind; every member subclasses ``OpEntry``."""

OpEntryKindAdapter = Annotated[OpEntryKind, Field(discriminator="op")]
"""The union as a field validates it, told apart on ``op``."""

OP_PREFIXES: dict[str, str] = {
    "ClassificationOp": "classification",
    "DataOp": "data",
    "DataRetrievalOp": "retrieval",
    "EmbeddingOp": "embedding",
    "FormatOp": "format",
    "HttpFetchOp": "httpfetch",
    "ImageGenerationOp": "imagegen",
    "InputOp": "input",
    "JoinOp": "join",
    "LLMChatOp": "llm",
    "LLMCompletionOp": "llmcompletion",
    "LLMVisionOp": "llmvision",
    "LambdaOp": "lambda",
    "MessageOp": "message",
    "OutputOp": "output",
    "ParseOp": "parse",
}
"""The id prefix of each op type, shared by every format's id derivation."""


def op_id_prefix(op_type: str) -> str:
    """Id prefix for an op type; falls back to the lowercased name."""
    return OP_PREFIXES.get(op_type, op_type.lower())
