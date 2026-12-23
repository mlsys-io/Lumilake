"""Format-agnostic op entries: one model per op type, its fields plus its wiring."""

from enum import StrEnum
from typing import Any, Literal, Self, get_args

from pydantic import Field, StrictStr, model_validator

from lumilake_server.data_specs import ParseSpec
from lumilake_server.ops.classification_ops import ClassificationSpec
from lumilake_server.ops.data_ops import (
    DataSpec,
    InputSpec,
    MessagePayloadList,
    OutputSpec,
)
from lumilake_server.ops.entry_base import CLOSED, OpEntry
from lumilake_server.ops.http_fetch_ops import HttpFetchSpec, validate_fetch_request
from lumilake_server.ops.join_ops import JoinSpec
from lumilake_server.ops.llm_ops import (
    LLMChatSpec,
    LLMCompletionSpec,
    LLMSpec,
    LLMVisionSpec,
)
from lumilake_server.ops.util_ops import FormatSpec, LambdaSpec
from lumilake_server.utils.retrieval_spec import RetrievalSpec


class OpType(StrEnum):
    """The op type each entry names in its ``op`` field."""

    DATA = "DataOp"
    INPUT = "InputOp"
    OUTPUT = "OutputOp"
    RETRIEVAL = "DataRetrievalOp"
    MESSAGE = "MessageOp"
    CHAT = "LLMChatOp"
    COMPLETION = "LLMCompletionOp"
    VISION = "LLMVisionOp"
    IMAGE_GEN = "ImageGenerationOp"
    EMBEDDING = "EmbeddingOp"
    CLASSIFICATION = "ClassificationOp"
    HTTP_FETCH = "HttpFetchOp"
    FORMAT = "FormatOp"
    LAMBDA = "LambdaOp"
    JOIN = "JoinOp"
    PARSE = "ParseOp"


class DataOpEntry(DataSpec, OpEntry):
    """An inline literal row list."""

    model_config = CLOSED

    op: Literal[OpType.DATA]

    @model_validator(mode="after")
    def _no_condition(self) -> Self:
        if self.condition is not None:
            raise ValueError(
                f"DataOp '{self.id}' lowers to no runtime task, so it cannot carry a"
                " condition; remove 'condition' or gate another op"
            )
        return self


class InputOpEntry(InputSpec, OpEntry):
    """A workflow input placeholder by name."""

    model_config = CLOSED

    op: Literal[OpType.INPUT]


class OutputOpEntry(OutputSpec, OpEntry):
    """A workflow output reading its single input."""

    model_config = CLOSED

    op: Literal[OpType.OUTPUT]


class RetrievalOpEntry(OpEntry):
    """A lumid-data retrieval with its typed data spec."""

    model_config = CLOSED

    op: Literal[OpType.RETRIEVAL]
    data_spec: RetrievalSpec


class MessageOpEntry(MessagePayloadList, OpEntry):
    """A role/content message list."""

    model_config = CLOSED

    op: Literal[OpType.MESSAGE]

    @model_validator(mode="after")
    def _no_condition(self) -> Self:
        if self.condition is not None:
            raise ValueError(
                f"MessageOp '{self.id}' lowers to no runtime task, so it cannot carry"
                " a condition; remove 'condition' or gate another op"
            )
        return self


class ChatOpEntry(LLMChatSpec, OpEntry):
    """A text chat, row-wise or aggregate."""

    model_config = CLOSED

    op: Literal[OpType.CHAT]
    messages: StrictStr


class CompletionOpEntry(LLMCompletionSpec, OpEntry):
    """A raw-prompt completion."""

    model_config = CLOSED

    op: Literal[OpType.COMPLETION]
    prompt: StrictStr


class VisionOpEntry(LLMVisionSpec, OpEntry):
    """A vision chat over an image column."""

    model_config = CLOSED

    op: Literal[OpType.VISION]
    messages: StrictStr


class ImageGenOpEntry(LLMSpec, OpEntry):
    """An image generation from a prompt column."""

    model_config = CLOSED

    op: Literal[OpType.IMAGE_GEN]
    content: StrictStr


class EmbeddingOpEntry(LLMSpec, OpEntry):
    """An embedding of a text column."""

    model_config = CLOSED

    op: Literal[OpType.EMBEDDING]
    content: StrictStr


class ClassificationOpEntry(ClassificationSpec, OpEntry):
    """A cross-encoder classification of query/candidate columns."""

    model_config = CLOSED

    op: Literal[OpType.CLASSIFICATION]
    query: StrictStr
    candidates: StrictStr


class HttpFetchOpEntry(HttpFetchSpec, OpEntry):
    """A per-row HTTP fetch with a bounded request config."""

    model_config = CLOSED

    op: Literal[OpType.HTTP_FETCH]
    query: StrictStr

    @model_validator(mode="after")
    def _request_is_fetchable(self) -> Self:
        """Check the request template where every format's entry is validated."""
        validate_fetch_request(self.url, self.method, self.params, self.body, where="")
        return self


class FormatOpEntry(FormatSpec, OpEntry):
    """A str.format template over upstream outputs."""

    model_config = CLOSED

    op: Literal[OpType.FORMAT]
    format_args: list[StrictStr] = Field(default_factory=list)
    format_kwargs: dict[StrictStr, StrictStr] = Field(default_factory=dict)


class LambdaOpEntry(LambdaSpec, OpEntry):
    """A Python step, with its source and task settings."""

    model_config = CLOSED

    op: Literal[OpType.LAMBDA]
    sample_value: Any = None


class JoinOpEntry(JoinSpec, OpEntry):
    """A keyed join of row columns and attaches."""

    model_config = CLOSED

    op: Literal[OpType.JOIN]


class ParseOpEntry(ParseSpec, OpEntry):
    """A per-row parse into JSON or a regex."""

    model_config = CLOSED

    op: Literal[OpType.PARSE]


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


def _op_tag(entry_type: type[OpEntry]) -> str:
    """The one ``op`` value an entry class accepts."""
    (tag,) = get_args(entry_type.model_fields["op"].annotation)
    return OpType(tag).value


SUPPORTED_OPS: frozenset[str] = frozenset(
    _op_tag(entry_type)
    for entry_type in get_args(OpEntryKind.__value__)
    if entry_type not in (InputOpEntry, OutputOpEntry)
)
"""The op types a workflow entry may name."""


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
    """The id prefix of one op type."""
    return OP_PREFIXES[op_type]
