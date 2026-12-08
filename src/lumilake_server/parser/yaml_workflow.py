"""The typed YAML workflow document: its top-level fields and its ops list,
validated once before the compile reads any field."""

from typing import Any, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    ValidationError,
    field_validator,
)

from lumilake_server.ops.entries import OpEntry
from lumilake_server.ops.spec_validation import entry_where
from lumilake_server.utils.retrieval_spec import CHECK_ROW_ORDER

from .constructs import DocumentOpKind, DocumentOpKindField, LambdaDoc, RepeatOp
from .yaml_functions import WorkflowFunctions, parse_functions

_OPEN = ConfigDict(extra="ignore")


def _op_tag(entry_type: type[OpEntry]) -> str:
    """The one ``op`` value an entry model accepts."""
    (tag,) = get_args(entry_type.model_fields["op"].annotation)
    return tag


_OP_TYPES: tuple[type[OpEntry], ...] = tuple(
    member
    for member in get_args(DocumentOpKind.__value__)
    if issubclass(member, OpEntry)
)

SUPPORTED_OPS: frozenset[str] = frozenset(
    _op_tag(entry_type) for entry_type in _OP_TYPES
)
"""The op types a document entry expands to directly."""


class YamlOutput(BaseModel):
    """One workflow output: the op it exposes and the result path it reads."""

    model_config = _OPEN

    name: StrictStr
    ref: StrictStr
    path: StrictStr | None = None

    @field_validator("name", "ref")
    @classmethod
    def _named(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip()

    @field_validator("path")
    @classmethod
    def _path_named(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip() if value is not None else None


class YamlWorkflow(BaseModel):
    """A YAML workflow document: its top-level fields and typed ops."""

    model_config = _OPEN

    name: StrictStr | None = None
    inputs: dict[StrictStr, list[StrictStr]] = Field(default_factory=dict)
    outputs: list[YamlOutput] = Field(default_factory=list)
    functions: WorkflowFunctions = Field(default_factory=lambda: WorkflowFunctions({}))
    ops: list[DocumentOpKindField] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _named(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip() if value is not None else None

    @field_validator("functions", mode="before")
    @classmethod
    def _functions(cls, value: Any) -> WorkflowFunctions:
        return parse_functions(value)

    @field_validator("inputs")
    @classmethod
    def _input_names(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        for name in value:
            if not name.strip():
                raise ValueError("input names must be non-empty strings")
        return value

    @property
    def graph_name(self) -> str:
        return "yaml_workflow" if self.name is None else self.name


def read_workflow(spec: dict[str, Any]) -> YamlWorkflow:
    """The one validation of a YAML workflow document, then the ``uses`` blocks
    spliced into each ``LambdaOp``'s code."""
    if "ops" not in spec:
        raise ValueError("YAML workflow must declare an 'ops:' list at the top level")
    try:
        workflow = YamlWorkflow.model_validate(spec, context={CHECK_ROW_ORDER: True})
    except ValidationError as exc:
        raise ValueError(_document_errors(exc, spec.get("ops"))) from exc
    return _splice_functions(workflow)


def _splice_functions(workflow: YamlWorkflow) -> YamlWorkflow:
    """Each ``LambdaOp``'s ``code`` with the ``functions`` blocks its ``uses``
    names appended, on a copy of the entry."""
    ops = [_splice_entry(entry, workflow.functions) for entry in workflow.ops]
    return workflow.model_copy(update={"ops": ops})


def _splice_entry(entry: Any, functions: WorkflowFunctions) -> Any:
    if isinstance(entry, LambdaDoc) and entry.uses:
        code = functions.include(entry.uses, entry.id, entry.code or None)
        return entry.model_copy(update={"code": code})
    if isinstance(entry, RepeatOp):
        body = [_splice_entry(item, functions) for item in entry.body]
        return entry.model_copy(update={"body": body})
    return entry


def _document_errors(exc: ValidationError, raw_ops: Any) -> str:
    """The document's refusals, each naming the op and the field the user wrote."""
    parts: list[str] = []
    for error in exc.errors():
        loc = _named_location(error["loc"])
        message = error["msg"].removeprefix("Value error, ").strip()
        entry = _raw_entry(raw_ops, loc)
        if entry is not None:
            index = int(loc[1])
            where = entry_where(entry, index)
            if error["type"] in {"union_tag_invalid", "union_tag_not_found"}:
                parts.append(f"{where}: {_unsupported(entry)}")
                continue
            if error["type"] == "model_attributes_type":
                parts.append(f"op entry at index {index} must be a mapping")
                continue
            field = _field_path(loc[2:])
            if entry.get("op") == "RouterOp":
                where = f"RouterOp '{entry.get('id')}'"
            repeat_named = _repeat_refusal(entry, error, field, loc[2:])
            if repeat_named is not None:
                parts.append(repeat_named)
                continue
            named_op = False
            if error["type"] == "greater_than_equal" and entry.get("op") in {
                "LLMChatOp",
                "LLMVisionOp",
                "LLMCompletionOp",
                "EmbeddingOp",
            }:
                where = f"{entry['op']} '{entry.get('id')}'"
                named_op = True
            named = _named_refusal(entry, error)
            if named is not None:
                parts.append(named)
            elif field and named_op:
                parent, _, leaf = field.rpartition(".")
                path = f"{parent}: {leaf}" if parent else leaf
                parts.append(f"{where} {path}: {message}")
            elif field:
                parts.append(f"{where}: {field}: {message}")
            else:
                parts.append(f"{where}: {message}")
            continue
        if error["type"] == "model_attributes_type":
            if len(loc) > 1 and loc[1].isdigit():
                parts.append(f"op entry at index {loc[1]} must be a mapping")
            else:
                parts.append(f"{_field_path(loc)}: must be a mapping")
            continue
        field = _field_path(loc)
        parts.append(f"{field}: {message}" if field else message)
    return "; ".join(dict.fromkeys(parts))


def _repeat_refusal(
    entry: dict[str, Any], error: Any, field: str, path: list[str]
) -> str | None:
    """A repeat's own wording for its shape, before the field path is shown."""
    if entry.get("op") != "RepeatOp":
        return None
    where = entry_where(entry, 0)
    message = str(error.get("ctx", {}).get("error", ""))
    if error["type"] == "value_error" and "must be a positive integer" in message:
        return f"{where}: 'times' must be a positive integer"
    if error["type"] == "missing" and error["loc"][-1:] == ("id",):
        return f"{where}: missing 'id'"
    if error["type"] == "extra_forbidden":
        return f"{where}: has unknown fields: {[str(error['loc'][-1])]}"
    body_entries = entry.get("body")
    if len(path) >= 2 and path[0] == "body" and path[1].isdigit():
        index = int(path[1])
        if isinstance(body_entries, list) and index < len(body_entries):
            body_op = body_entries[index].get("op")
            if (
                body_op in {"RouterOp", "RepeatOp"}
                and "takes exactly one input" not in message
            ):
                return f"{where}: body may not hold a '{body_op}'"
            if error["type"] == "missing" and str(error["loc"][-1]) == "id":
                return f"{where}: body entry {index} missing 'id'"
            if "may not contain" in message:
                return f"{where}: body id may not contain '.'"
    return None


def _named_refusal(entry: dict[str, Any], error: Any) -> str | None:
    """An op's own wording for the cases its constructor names the op in."""
    op_type = entry.get("op")
    op_id = entry.get("id")
    if error["type"] == "extra_forbidden" and error["loc"][-1:] == ("_clears_markers",):
        return f"op '{op_id}': _clears_markers: Extra inputs are not permitted"
    if error["type"] == "extra_forbidden" and error["loc"][-1:] == ("uses",):
        return f"op '{op_id}': declares 'uses', which only a LambdaOp accepts"
    if error["type"] == "value_error" and op_type == "ParseOp":
        message = str(error.get("ctx", {}).get("error", ""))
        return f"ParseOp '{op_id}': {message}"
    if op_type == "LLMVisionOp" and error["type"] == "extra_forbidden":
        return f"LLMVisionOp '{op_id}' does not support rowwise_messages"
    if op_type in {"LLMChatOp", "LLMVisionOp", "LLMCompletionOp", "EmbeddingOp"}:
        if error["type"] == "missing" and error["loc"][-1:] == ("config",):
            return f"{op_type} '{op_id}' requires 'config' with a 'model' field"
        if error["type"] == "value_error" and "model" in str(
            error.get("ctx", {}).get("error", "")
        ):
            return f"{op_type} '{op_id}' requires 'config' with a 'model' field"
        if error["type"] == "unexpected_keyword_argument" and error["loc"][-2] == (
            "config"
        ):
            return f"{op_type} '{op_id}' config has unknown fields"
    if op_type == "HttpFetchOp" and error["type"] == "extra_forbidden":
        return f"HttpFetchOp '{op_id}' config has unknown fields"
    return None


def _named_location(loc: tuple[Any, ...]) -> list[str]:
    """The location with each union branch's model name dropped."""
    return [str(part) for part in loc if str(part) not in _BRANCH_FIELDS]


def _raw_entry(raw_ops: Any, loc: list[str]) -> dict[str, Any] | None:
    """The raw op dict an error's location points into, when it points at one."""
    if (
        len(loc) >= 2
        and loc[0] == "ops"
        and loc[1].isdigit()
        and isinstance(raw_ops, list)
        and int(loc[1]) < len(raw_ops)
        and isinstance(raw_ops[int(loc[1])], dict)
    ):
        return raw_ops[int(loc[1])]
    return None


def _unsupported(entry: dict[str, Any]) -> str:
    if not entry.get("op"):
        return "op: Field required"
    return (
        f"unsupported op type {entry['op']!r}." f" Supported: {sorted(SUPPORTED_OPS)}"
    )


_BRANCH_FIELDS: frozenset[str] = (
    frozenset(entry_type.__name__ for entry_type in _OP_TYPES)
    | frozenset(_op_tag(entry_type) for entry_type in _OP_TYPES)
    | frozenset({"RouterOp", "RepeatOp", "NodeColumn", "LiteralColumn"})
)
"""Union branch names pydantic puts in an error's location; a refusal names the
field the user wrote, not its model."""


def _field_path(loc: list[str]) -> str:
    """The user's field path, with a union branch name and its tag dropped."""
    parts: list[str] = []
    for part in loc:
        if part in _BRANCH_FIELDS:
            continue
        parts.append(f"[{part}]" if part.isdigit() else f".{part}")
    return "".join(parts).lstrip(".")


__all__ = ["SUPPORTED_OPS", "YamlOutput", "YamlWorkflow", "read_workflow"]
