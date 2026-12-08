"""A dynamic workflow's reference library: its op templates, read once at
submit and filled from one planner reference."""

from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    TypeAdapter,
    ValidationError,
)

from lumilake_server.data_specs import RetrievalParam
from lumilake_server.ops.entries import (
    ChatOpEntry,
    LambdaOpEntry,
    OpEntry,
    RetrievalOpEntry,
)
from lumilake_server.ops.spec_validation import describe_errors
from lumilake_server.utils.retrieval_spec import CHECK_ROW_ORDER

Templates = Annotated[
    ChatOpEntry | RetrievalOpEntry | LambdaOpEntry, Field(discriminator="op")
]
"""The op templates a library may hold."""

_TEMPLATE: TypeAdapter[ChatOpEntry | RetrievalOpEntry | LambdaOpEntry] = TypeAdapter(
    Templates
)


class ParamBinding(BaseModel):
    """One library param slot: the label it fills and the input index it reads."""

    model_config = ConfigDict(extra="forbid")

    label: StrictStr
    input: int = Field(ge=0)


class LibraryEntry(BaseModel):
    """One library op template, validated once at submit.

    ``param_bindings`` name the ``data_spec`` param slots a reference wires
    through its own ``inputs``, so the template's config is never mutated.
    """

    model_config = ConfigDict(extra="forbid")

    template: ChatOpEntry | RetrievalOpEntry | LambdaOpEntry
    param_bindings: list[ParamBinding] = Field(default_factory=list)

    def render(self, ref: str, op_id: str, inputs: list[str]) -> OpEntry:
        """This template as the entry one reference names, its slots bound."""
        entry = self.template.model_copy(update={"id": op_id, "inputs": inputs})
        if not self.param_bindings:
            return entry
        if not isinstance(entry, RetrievalOpEntry):
            raise ValueError(f"library entry {ref!r} declares param bindings")
        if len(inputs) != len(self.param_bindings):
            raise ValueError(
                f"library entry {ref!r} declares {len(self.param_bindings)} param"
                f" binding(s) but got {len(inputs)} input(s)"
            )
        by_label: dict[str | None, RetrievalParam] = {
            param.label: param for param in entry.data_spec.params
        }
        for binding in self.param_bindings:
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
        spec = entry.data_spec.model_copy(update={"params": list(by_label.values())})
        return entry.model_copy(update={"data_spec": spec})


def read_library(
    library: dict[str, dict[str, Any]] | None,
) -> dict[str, LibraryEntry]:
    """Read every library template once, naming the entry and field on failure."""
    if not library:
        return {}
    entries: dict[str, LibraryEntry] = {}
    for ref, template in library.items():
        try:
            entries[ref] = _read_template(template)
        except ValueError as exc:
            raise ValueError(f"library entry {ref!r}: {exc}") from None
    return entries


def _read_template(template: dict[str, Any]) -> LibraryEntry:
    """One template body, its param bindings lifted out of its data spec."""
    body = {key: value for key, value in template.items() if key != "param_bindings"}
    spec = body.get("data_spec")
    bindings: list[Any] = []
    if isinstance(spec, dict):
        bindings = spec.get("param_bindings") or []
        body["data_spec"] = {
            key: value for key, value in spec.items() if key != "param_bindings"
        }
    body.setdefault("id", f"template_{body.get('op', 'op').lower()}")
    body.setdefault("inputs", [])
    try:
        entry = _TEMPLATE.validate_python(body, context={CHECK_ROW_ORDER: True})
        return LibraryEntry(
            template=entry,
            param_bindings=[ParamBinding.model_validate(b) for b in bindings],
        )
    except ValidationError as exc:
        raise ValueError(describe_errors(exc)) from None
