"""The typed YAML workflow document, validated once with its ops."""

from typing import Any, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
)

from lumilake_server.data_specs import SEED_FORM_TAGS
from lumilake_server.ops.entries import OpEntry, OpType
from lumilake_server.ops.spec_validation import entry_where
from lumilake_server.utils.retrieval_spec import CHECK_ROW_ORDER

from .constructs import DocumentOpKind, DocumentOpKindField, LambdaDoc, RepeatOp
from .yaml_functions import WorkflowFunctions, parse_functions

_OPEN = ConfigDict(extra="ignore")


def _op_tag(entry_type: type[OpEntry]) -> str:
    """The one ``op`` value an entry model accepts."""
    (tag,) = get_args(entry_type.model_fields["op"].annotation)
    return OpType(tag).value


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
    seed: StrictInt = 0
    fuse_python_steps: StrictBool = False
    batch_python_steps: StrictBool = False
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
    """The document's one validation, then each Lambda's ``uses`` spliced in."""
    if "ops" not in spec:
        raise ValueError("YAML workflow must declare an 'ops:' list at the top level")
    try:
        workflow = YamlWorkflow.model_validate(spec, context={CHECK_ROW_ORDER: True})
    except ValidationError as exc:
        raise ValueError(_document_errors(exc, spec.get("ops"))) from exc
    return _splice_functions(workflow)


def _splice_functions(workflow: YamlWorkflow) -> YamlWorkflow:
    """Each Lambda's code with the ``functions`` blocks its ``uses`` names."""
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
    """Each error as the op it is about and the field path the user wrote."""
    parts: list[str] = []
    unknown_config: dict[tuple[int, int | None], tuple[str, Any, list[str]]] = {}
    for error in exc.errors():
        loc = _named_location(error["loc"])
        message = error["msg"].removeprefix("Value error, ").strip()
        entry = _raw_entry(raw_ops, loc)
        if entry is None:
            if error["type"] == "model_attributes_type" and loc[1:2] == ["ops"]:
                parts.append(f"{_field_path(loc)}: must be a mapping")
                continue
            field = _field_path(loc)
            parts.append(f"{field}: {message}" if field else message)
            continue
        index = int(loc[1])
        if error["type"] in {"union_tag_invalid", "union_tag_not_found"}:
            parts.append(_unsupported(entry))
            continue
        if error["type"] == "model_attributes_type":
            parts.append(f"op entry at index {index} must be a mapping")
            continue
        field = _field_path(loc[2:])
        op_type = entry.get("op")
        config_at = loc.index("config", 2) if "config" in loc[2:] else None
        body_at = int(loc[3]) if loc[2:3] == ["body"] and len(loc) > 3 else None
        owner = entry if body_at is None else entry["body"][body_at]
        where = _entry_where(entry, index)
        if config_at is not None:
            field = _field_path(loc[config_at:])
            if body_at is not None:
                where = _owner_where(entry, index, owner, body_at)
            if len(loc) == config_at + 1:
                if error["type"] == "missing":
                    parts.append(f"{where} requires 'config' with a 'model' field")
                    continue
                if error["type"] == "config_model":
                    parts.append(f"{where} {message}")
                    continue
            if (
                error["type"] in {"unexpected_keyword_argument", "extra_forbidden"}
                and len(loc) == config_at + 2
            ):
                named = unknown_config.setdefault(
                    (index, body_at), (where, owner.get("op"), [])
                )
                named[2].append(loc[-1])
                continue
            if error["type"] in {"unexpected_keyword_argument", "extra_forbidden"}:
                parts.append(f"{where}: {field}: {message}")
                continue
        if (
            op_type == "LLMVisionOp"
            and error["type"] == "extra_forbidden"
            and error["loc"][-1:] == ("rowwise_messages",)
        ):
            parts.append(f"{where} does not support rowwise_messages")
            continue
        if error["type"] == "missing" and error["loc"][-1:] == ("id",):
            if body_at is not None:
                own_where = _owner_where(entry, index, owner, body_at)
                parts.append(f"{own_where}: missing 'id'")
            elif op_type == "RepeatOp":
                parts.append(f"op entry at index {index}: missing 'id'")
            else:
                parts.append(f"op entry at index {index}: id: Field required")
            continue
        body = entry.get("body")
        body_index = next(
            (
                int(loc[position + 1])
                for position, part in enumerate(loc)
                if part == "body"
                and position + 1 < len(loc)
                and loc[position + 1].isdigit()
            ),
            None,
        )
        if (
            op_type == "RepeatOp"
            and loc[2:3] == ["body"]
            and body_index is not None
            and isinstance(body, list)
            and body_index < len(body)
        ):
            held = body[body_index].get("op")
            if held == "RepeatOp":
                parts.append(f"{where}: body may not hold a '{held}'")
                continue
        parts.append(f"{where}: {field}: {message}" if field else f"{where}: {message}")
    for (index, body_at), (where, op_type, names) in unknown_config.items():
        hint = (
            ". Use 'extra_sampling_params' for keys not on GenerationConfig."
            if op_type in {"LLMChatOp", "LLMVisionOp", "LLMCompletionOp", "EmbeddingOp"}
            else ""
        )
        parts.append(f"{where} config has unknown fields: {sorted(names)}{hint}")
    return "; ".join(dict.fromkeys(parts))


def _owner_where(
    entry: dict[str, Any], index: int, inner: dict[str, Any], body_at: int
) -> str:
    """The op inside a repeat body, named by its own id or by its repeat."""
    op_id = inner.get("id")
    if inner.get("op") and isinstance(op_id, str) and op_id.strip():
        return f"{inner['op']} '{op_id}'"
    repeat_id = entry.get("id")
    if isinstance(repeat_id, str) and repeat_id.strip():
        return f"RepeatOp '{repeat_id}' body[{body_at}]"
    return f"op entry at index {index}: body[{body_at}]"


def _entry_where(entry: dict[str, Any], index: int) -> str:
    """The op's own id, or the index before an id exists."""
    op_id = entry.get("id")
    if entry.get("op") and isinstance(op_id, str) and op_id.strip():
        return f"{entry['op']} '{op_id}'"
    return entry_where(entry, index)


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
    | SEED_FORM_TAGS
)
"""Union branch names and tags pydantic puts in an error's location; a refusal
names the field the user wrote, not its model."""


def _field_path(loc: list[str]) -> str:
    """The user's field path, with a union branch name and its tag dropped."""
    parts: list[str] = []
    for part in loc:
        if part in _BRANCH_FIELDS:
            continue
        parts.append(f"[{part}]" if part.isdigit() else f".{part}")
    return "".join(parts).lstrip(".")


__all__ = ["SUPPORTED_OPS", "YamlOutput", "YamlWorkflow", "read_workflow"]
