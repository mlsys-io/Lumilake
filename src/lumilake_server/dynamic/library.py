"""A dynamic workflow's reference library: its op templates, read once at submit."""

from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from lumilake_server.data_specs import RetrievalParam
from lumilake_server.ops.entries import (
    DataOpEntry,
    JoinOpEntry,
    MessageOpEntry,
    ParseOpEntry,
    RetrievalOpEntry,
)
from lumilake_server.ops.spec_validation import describe_errors
from lumilake_server.parser.constructs import (
    ChatDoc,
    ClassificationDoc,
    CompletionDoc,
    DocumentOp,
    EmbeddingDoc,
    FormatDoc,
    HttpFetchDoc,
    ImageGenDoc,
    LambdaDoc,
    VisionDoc,
)
from lumilake_server.utils.retrieval_spec import CHECK_ROW_ORDER, RetrievalSpec


class ParamBinding(BaseModel):
    """One library param slot: the label it fills and the input index it reads."""

    model_config = ConfigDict(extra="forbid")

    label: StrictStr
    input: int = Field(ge=0)


class LibraryRetrievalSpec(RetrievalSpec):
    """A library retrieval's spec, with the param slots a reference binds."""

    model_config = ConfigDict(extra="allow")

    param_bindings: list[ParamBinding] = Field(default_factory=list)


class RetrievalDoc(RetrievalOpEntry):
    """A library retrieval: its parsed spec."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    data_spec: LibraryRetrievalSpec


type LibraryOp = (
    DataOpEntry
    | RetrievalDoc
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
)
"""The document forms a library may hold, minus routers and repeats."""

LibraryOpField = Annotated[LibraryOp, Field(discriminator="op")]

_LIBRARY_OP: TypeAdapter[LibraryOp] = TypeAdapter(LibraryOpField)

_SUPPORTED = sorted(
    (
        "ClassificationOp",
        "DataOp",
        "DataRetrievalOp",
        "EmbeddingOp",
        "FormatOp",
        "HttpFetchOp",
        "ImageGenerationOp",
        "JoinOp",
        "LLMChatOp",
        "LLMCompletionOp",
        "LLMVisionOp",
        "LambdaOp",
        "MessageOp",
        "ParseOp",
    )
)


class LibraryEntry(BaseModel):
    """One library op template, read once at submit."""

    model_config = ConfigDict(extra="forbid")

    template: LibraryOpField

    @model_validator(mode="before")
    @classmethod
    def _defaults(cls, value: Any) -> Any:
        """A template carries no id or inputs of its own; a reference sets them."""
        if not isinstance(value, dict):
            return {"template": value}
        body = {"id": "template", "inputs": [], **value}
        return {"template": body}

    def render(self, ref: str, op_id: str, inputs: list[str]) -> DocumentOp:
        """This template as the document op one reference names, its slots bound."""
        template = self.template
        if isinstance(template, RetrievalDoc):
            return _bind_params(ref, template, op_id, inputs)
        return template.model_copy(update={"id": op_id, "inputs": inputs})


def _bind_params(
    ref: str, template: RetrievalDoc, op_id: str, inputs: list[str]
) -> DocumentOp:
    """The retrieval document with each binding's param node set from an input."""
    bindings = template.data_spec.param_bindings
    if not bindings:
        return template.model_copy(update={"id": op_id, "inputs": inputs})
    if len(inputs) != len(bindings):
        raise ValueError(
            f"library entry {ref!r} declares {len(bindings)} param"
            f" binding(s) but got {len(inputs)} input(s)"
        )
    by_label: dict[str | None, RetrievalParam] = {
        param.label: param for param in template.data_spec.params
    }
    for binding in bindings:
        if binding.label not in by_label:
            raise ValueError(
                f"library entry {ref!r} param_binding references unknown label"
                f" {binding.label!r}"
            )
        if binding.input >= len(inputs):
            raise ValueError(
                f"library entry {ref!r} param_binding for {binding.label!r} has"
                f" invalid input slot {binding.input!r}"
            )
        by_label[binding.label] = by_label[binding.label].model_copy(
            update={"node": inputs[binding.input]}
        )
    spec = template.data_spec.model_copy(update={"params": list(by_label.values())})
    return template.model_copy(
        update={"id": op_id, "inputs": inputs, "data_spec": spec}
    )


def read_library(library: dict[str, dict[str, Any]] | None) -> dict[str, LibraryEntry]:
    """Read every library template once, naming the entry and field on failure."""
    if not library:
        return {}
    entries: dict[str, LibraryEntry] = {}
    for ref, template in library.items():
        try:
            entries[ref] = LibraryEntry.model_validate(
                template, context={CHECK_ROW_ORDER: True}
            )
        except ValidationError as exc:
            raise ValueError(_refusal(ref, template, exc)) from None
    return entries


def _refusal(ref: str, template: Any, exc: ValidationError) -> str:
    """The library's own refusal, keeping main's wording for a bad op type."""
    op_type = template.get("op") if isinstance(template, dict) else None
    error = exc.errors()[0]
    if error["type"] in {"union_tag_invalid", "union_tag_not_found"}:
        return (
            f"library entry {ref!r} has unsupported op type {op_type!r}; "
            f"supported: {_SUPPORTED}"
        )
    return f"library entry {ref!r}: {describe_errors(exc)}"
