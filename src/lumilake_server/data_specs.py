"""Typed ``data_spec`` for every runtime task type."""

import re
from collections.abc import Callable, Mapping
from enum import Enum, StrEnum
from typing import Annotated, Any, ClassVar, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    StrictBool,
    StrictStr,
    Tag,
    TypeAdapter,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from lumilake_server.common import InputRef
from lumilake_server.paths import VALUE_FIELD, DotPath
from lumilake_server.runtime.lambda_task_helpers import (
    ExpandOnEmpty,
    JoinCardinality,
    JoinHow,
    OnMissing,
    ParseFormat,
    ParseOnFail,
    ReduceOnFail,
)
from lumilake_server.utils.utils import parse_memory_to_bytes

PARSE_FLAGS = "ism"

SeedRole = Literal["seed"]
SEED_ROLE: Final[SeedRole] = "seed"
"""A plan entry's role when a seeded step reads its per-row seed from it."""

_KEY_PART = re.compile(r"^\w+$")
"""One part of a join key: the worker reads each part as a dict field name."""

PYTHON_TASK_TYPE = "python"
RETRIEVAL_TASK_TYPE = "data_retrieval"
PROFILE_TASK_TYPE = "data_profiling"
GPU_TYPE_WILDCARDS = frozenset({"any", "auto", "*"})
"""``GpuRequest.type`` values that place no type constraint."""
"""A join key: a dotted path of word segments."""

MODEL_TASK_TYPES = frozenset(
    {"inference", "diffusion", "embedding", "classification", "omni_text2image", "api"}
)
ALL_TASK_TYPES = MODEL_TASK_TYPES | {
    PYTHON_TASK_TYPE,
    RETRIEVAL_TASK_TYPE,
    PROFILE_TASK_TYPE,
}


class PythonMode(StrEnum):
    """The mode a python step runs in; each member's value is its YAML word."""

    ROW = "row"
    LIST = "list"
    ALIGNED = "aligned"
    FLATTEN = "flatten"
    REGROUP = "regroup"
    PAIRS = "pairs"
    FLATTEN_STEP = "flatten_step"
    EXPAND = "expand"
    REDUCE = "reduce"
    JOIN = "join"
    PARSE = "parse"


class DataType(StrEnum):
    """The wire ``type`` of a data spec."""

    LIST = "list"
    DATAFRAME = "dataframe"
    GRAPH_TEMPLATE = "graph_template"
    LUMID = "lumid"
    SQL = "sql"
    S3 = "s3"


class PlanKind(StrEnum):
    """Whether a python plan entry reads an upstream stage or holds literals."""

    STAGE = "stage"
    LITERAL = "literal"


class RetrievalMode(StrEnum):
    """How a retrieval reads lumid-data-app."""

    SQL = "sql"
    S3 = "s3"
    AGENT = "agent"


class RetrievalRows(StrEnum):
    """Whether a retrieval returns one row per parameter row or its whole table."""

    ONE = "one"
    TABLE = "table"


class GpuRequest(BaseModel):
    """GPUs a standalone python step asks FlowMesh for.

    ``type`` and ``memory`` narrow which device FlowMesh may pick.
    """

    model_config = ConfigDict(extra="forbid")

    count: int = Field(default=1, ge=1, le=8)
    type: str | None = Field(default=None, max_length=128)
    """Device-name substring; a wildcard such as ``any`` places no constraint."""
    memory: str | None = Field(
        default=None, max_length=6, pattern=r"^[1-9]\d{0,3}(Ki|Mi|Gi|Ti)$"
    )
    """Per-device memory floor (e.g. ``"24Gi"``)."""

    def allows_device(self, name: str | None, memory_total_bytes: int | None) -> bool:
        """True when one card, by name and total memory, meets this request."""
        wanted = (self.type or "").strip().lower()
        if (
            wanted
            and wanted not in GPU_TYPE_WILDCARDS
            and name is not None
            and wanted not in name.lower()
        ):
            return False
        floor = parse_memory_to_bytes(self.memory) if self.memory else None
        if floor is None or memory_total_bytes is None:
            return True
        return memory_total_bytes >= floor


class DataSpecModel(BaseModel):
    """Base model of every runtime task's data spec."""

    model_config = ConfigDict(extra="forbid")

    _discriminator: ClassVar[DataType | None] = None
    """The one ``type`` member this model carries, so a union tells its members
    apart by value rather than accepting whichever parses first."""

    @field_validator("type", check_fields=False)
    @classmethod
    def _pin_discriminator(cls, value: DataType) -> DataType:
        expected = cls._discriminator
        if expected is not None and value is not expected:
            raise ValueError(f"expected {expected.value!r}, got {value.value!r}")
        return value

    @property
    def gpu_request(self) -> GpuRequest | None:
        """The GPUs this step's task asks FlowMesh for, if any."""
        return None


class NodeRead(DataSpecModel):
    """An upstream node read at a path."""

    node: str
    path: str = ""


class RefTableEntry(NodeRead):
    """A column-table entry that reads an upstream result at a named path."""

    model_config = ConfigDict(extra="allow")

    path: str


_ColumnEntry = Annotated[
    RefTableEntry | dict[str, Any],
    Field(union_mode="left_to_right"),
]


class DataSpecRefs(BaseModel):
    """The part of an op's ``data_spec`` that can hold explicit refs."""

    model_config = ConfigDict(extra="allow")

    params: list[_ColumnEntry] = []


class Pairing(StrEnum):
    """Whether rows sharing a key share the seed it draws."""

    UNIQUE = "unique"
    SHARED = "shared"


class SeedKey(NodeRead):
    """The column a key form reads each row's key from, at a named path."""

    path: str


class KeySeed(BaseModel):
    """A seed derived from each row's key, one per key or shared across them."""

    model_config = ConfigDict(extra="forbid")

    key: SeedKey
    pairing: Pairing = Pairing.UNIQUE


KEY_FORM_TAG = "key form"
COLUMN_READ_TAG = "column read"
SEED_FORM_TAGS = frozenset({KEY_FORM_TAG, COLUMN_READ_TAG})
"""The union tags a seed form names, which an error path drops again.

They are prose, not field names, so a tag cannot be mistaken for a field the
user wrote; the error formatters drop them all the same.
"""


def _seed_kind(value: Any) -> str:
    """The form a seed value names: its key form when it carries ``key``."""
    if isinstance(value, dict):
        return KEY_FORM_TAG if "key" in value else COLUMN_READ_TAG
    return KEY_FORM_TAG if isinstance(value, KeySeed) else COLUMN_READ_TAG


SeedForm = Annotated[
    Annotated[KeySeed, Tag(KEY_FORM_TAG)] | Annotated[NodeRead, Tag(COLUMN_READ_TAG)],
    Discriminator(_seed_kind),
]
"""A seed in either form, told apart on the ``key`` field it carries.

A discriminated union reports only the branch the value names, so a malformed
seed gives one message rooted at the user's field rather than one per branch.
"""


_SeedEntry = Annotated[
    KeySeed | RefTableEntry | dict[str, Any],
    Field(union_mode="left_to_right"),
]
"""A seed in any form: a key form first, then a plain ``{node, path}`` read."""


class SubgraphOpRefs(BaseModel):
    """The ref-bearing fields of one op entry, read once.

    A table entry or seed that names both ``node`` and ``path`` is a reference;
    the left-to-right union picks it over a plain dict. A seed without a ``path``
    reads a whole upstream list, so it stays a plain entry. A ``seed`` or
    ``rowwise_seed`` that carries a ``key`` is a key form. Every other op key
    rides along through ``extra="allow"`` and is dumped back unchanged.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    aggregate_table: list[_ColumnEntry] | None = None
    rowwise_columns: list[_ColumnEntry] | None = None
    rowwise_seed: _SeedEntry | None = None
    seed: _SeedEntry | None = None
    data_spec: DataSpecRefs | None = None

    def ref_entries(self) -> list[RefTableEntry]:
        """Every table entry and data-spec param that carries a reference."""
        tables = [self.aggregate_table, self.rowwise_columns]
        if self.data_spec is not None:
            tables.append(self.data_spec.params)
        return [
            entry
            for table in tables
            if table is not None
            for entry in table
            if isinstance(entry, RefTableEntry)
        ]

    def seed_refs(self) -> list[NodeRead]:
        """Every seed a plain ``{node, path}`` carries, and every key form's key."""
        refs: list[NodeRead] = []
        for seed in (self.rowwise_seed, self.seed):
            if isinstance(seed, KeySeed):
                refs.append(seed.key)
            elif isinstance(seed, RefTableEntry):
                refs.append(seed)
        return refs


class ListData(DataSpecModel):
    """A list-fed task reading literal items, an upstream node, or a
    placeholder that resolves to a whole upstream list."""

    _discriminator: ClassVar[DataType | None] = DataType.LIST

    type: DataType = DataType.LIST
    items: list[Any] | str | None = None
    node: str | None = None
    path: str | None = None
    grouped: bool | None = None
    lumid_cfg: dict[str, str] | None = None


class Message(DataSpecModel):
    """One chat message in a template's format step."""

    role: str | None = None
    content: str


class FormatArgument(DataSpecModel):
    """One placeholder value a format step fills."""

    label: str
    value: str


class FormatStep(DataSpecModel):
    """One format step holding a template or a function and its arguments."""

    label: str
    template: str | None = None
    function: str | None = None
    arguments: list[FormatArgument | str | list[Message]] = Field(default_factory=list)


class FormatConfig(DataSpecModel):
    """The format options a graph template carries."""

    messages: list[Message] = Field(default_factory=list)
    steps: list[FormatStep] | None = None


class TemplateOptions(DataSpecModel):
    """A graph template's options block."""

    format: FormatConfig


type ColumnList = list[Column]


class DataFrame(DataSpecModel):
    """A rowwise table with one column per value and the messages its rows render."""

    _discriminator: ClassVar[DataType | None] = DataType.DATAFRAME

    type: DataType
    columns: ColumnList = Field(default_factory=list)
    messages: list[Message] | None = None
    seeds: list[int | None] | NodeRead | None = None


class Column(DataSpecModel):
    """One labelled column: a nested table, a literal list or an upstream read."""

    label: str | None = None
    data: DataFrame | ListData | None = None
    node: str | None = None
    path: str | None = None
    input_ref: InputRef | None = None

    @field_serializer("input_ref")
    def _keep_ref_path(self, value: InputRef | None) -> Any:
        """Serialize the ref whole: a dump would drop its null path."""
        return value


class LiteralColumn(Column):
    """A ``rowwise_columns`` or ``aggregate_table`` entry holding its own list."""

    label: str
    data: DataFrame | ListData
    node: None = None
    path: None = None


class NodeColumn(Column):
    """A rowwise table entry read from a node's output at an optional path."""

    label: str
    node: str
    data: None = None


ColumnTable = list[LiteralColumn | NodeColumn]


_ColumnTableEntry = Annotated[
    NodeColumn | LiteralColumn, Field(union_mode="left_to_right")
]
_COLUMN_TABLE: TypeAdapter[ColumnTable] = TypeAdapter(list[_ColumnTableEntry])


def build_column_table(table: Any, field: str) -> ColumnTable | None:
    """Validate one ``rowwise_columns`` or ``aggregate_table`` table."""
    if table is None:
        return None
    try:
        return _COLUMN_TABLE.validate_python(table)
    except ValidationError as exc:
        error = exc.errors(include_url=False)[0]
        where = "".join(
            f"[{part}]" if isinstance(part, int) else f".{part}"
            for part in error["loc"]
            if part not in ("NodeColumn", "LiteralColumn")
        )
        message = error["msg"].removeprefix("Value error, ")
        raise ValueError(f"{field}{where}: {message}") from exc


class GraphTemplate(DataSpecModel):
    """The template a message-chain task renders."""

    name: str
    columns: list[Column] = Field(default_factory=list)
    options: TemplateOptions


class GraphTemplateData(DataSpecModel):
    """A message-chain task over a rendered graph template."""

    _discriminator: ClassVar[DataType | None] = DataType.GRAPH_TEMPLATE

    type: DataType
    template: GraphTemplate
    image_embedding: NodeRead | None = None


class ColumnPlanEntry(DataSpecModel):
    """One python plan entry: an upstream stage read or literal values."""

    kind: PlanKind
    node: str | None = None
    path: str | None = None
    role: SeedRole | None = None
    """Set only on the entry a seeded step reads its per-row seed from."""
    branch: str | None = None
    """Set only on a stage entry reading one branch of a router partition."""
    flatten: bool | None = None
    """Set only when the entry's grouped column is expanded; never ``False``."""

    values: list[Any] | None = None
    label: str | None = None
    grouped: bool | None = None
    file: str | None = None
    whole: bool | None = None
    """Set only on a fan-out's cell entry, which hands the value on undecoded."""
    task: str | None = None
    """Set, with ``member``, when ``node`` runs in a task that returns several
    results: the step that names that task."""
    member: str | None = None
    """The key of ``node``'s result among its task's results."""

    @field_validator("flatten")
    @classmethod
    def _flatten_is_true(cls, value: bool | None) -> bool | None:
        if value is False:
            raise ValueError("must be true when set")
        return value


class JoinFields(DataSpecModel):
    """The join options a `JoinOp` entry and its lowered description share."""

    by: list[StrictStr]
    row_key: list[StrictStr] | None = None
    how: JoinHow = JoinHow.LEFT
    require_match: StrictBool = False
    cardinality: JoinCardinality = JoinCardinality.ONE_TO_ONE
    on_missing: OnMissing = OnMissing.NULL_FILL

    @field_validator("by", "row_key", mode="before")
    @classmethod
    def _dotted_paths(cls, value: Any) -> Any:
        """Take each key as its paths, from one dotted name or a list of them."""
        if value is None:
            return None
        entries = [value] if isinstance(value, str) else value
        if not isinstance(entries, list) or not entries:
            raise ValueError("must be a dotted field name or a list of them")
        paths: list[str] = []
        for entry in entries:
            if not isinstance(entry, str):
                raise ValueError("must be dotted field names")
            try:
                dotted = DotPath(entry)
            except ValueError:
                raise ValueError("must be dotted field names") from None
            if any(
                not isinstance(part, str) or not _KEY_PART.fullmatch(part)
                for part in dotted.parts
            ):
                raise ValueError(
                    f"must be a dotted field name of word segments, got '{entry}'"
                )
            paths.append(dotted.as_dotted())
        return paths


class JoinDescription(JoinFields):
    """A lowered join: key paths, row-column plan indexes, attach values and sources."""

    node: str
    inputs: list[int]
    attach: list[tuple[str, int, int, bool]]


class ParseSpec(DataSpecModel):
    """A `ParseOp` entry: the format, its pattern or required keys, and the
    failure policy. Every source of the op builds this one model."""

    format: ParseFormat = ParseFormat.JSON
    on_fail: ParseOnFail = ParseOnFail.MARKER
    pattern: StrictStr | None = None
    require: list[StrictStr] | None = None
    flags: StrictStr | None = None

    @field_validator("require")
    @classmethod
    def _field_names(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and (not value or not all(value)):
            raise ValueError("must be a non-empty list of field names")
        return value

    @field_validator("flags")
    @classmethod
    def _flag_letters(cls, value: str | None) -> str | None:
        if value is not None and set(value) - set(PARSE_FLAGS):
            raise ValueError(f"must be a string of {list(PARSE_FLAGS)}")
        return value

    @model_validator(mode="after")
    def _format_fields(self) -> Self:
        if self.format is ParseFormat.JSON:
            if self.pattern is not None:
                raise ValueError("takes 'pattern' only with format: regex")
            if self.flags:
                raise ValueError("takes 'flags' only with format: regex")
            return self
        if self.require is not None:
            raise ValueError("takes 'require' only with format: json")
        if not self.pattern:
            raise ValueError("format: regex requires a non-empty 'pattern'")
        try:
            compiled = re.compile(self.pattern)
        except re.error as exc:
            raise ValueError(f"pattern does not compile: {exc}") from exc
        if not compiled.groupindex:
            raise ValueError(
                "pattern must name at least one group, such as (?P<name>...)"
            )
        return self


class PythonData(DataSpecModel):
    """A standalone or reshape python step."""

    code: str | None = None
    fn_name: str | None = None
    plan: list[ColumnPlanEntry] = Field(default_factory=list)
    mode: PythonMode | None = None
    by: str | None = None
    on_fail: ReduceOnFail = Field(
        default=ReduceOnFail.FAIL_GROUP,
        exclude_if=lambda policy: policy is ReduceOnFail.FAIL_GROUP,
    )
    on_empty: ExpandOnEmpty = Field(
        default=ExpandOnEmpty.DROP,
        exclude_if=lambda policy: policy is ExpandOnEmpty.DROP,
    )
    join: JoinDescription | None = None
    parse: ParseSpec | None = None
    template: str | None = None
    timeout_s: int | float = 600
    timeout_omitted: bool = Field(
        default=False,
        exclude_if=lambda flag: not flag,
    )
    """True when the workflow gave no timeout."""
    memory_mb: int | None = None
    image: str | None = None
    gpu: GpuRequest | None = None
    expected_runtime_s: float | None = None
    row_count: int | None = None
    cache: bool | None = None
    partition: bool = Field(default=False, exclude_if=lambda flag: not flag)

    @property
    def gpu_request(self) -> GpuRequest | None:
        """The GPUs this step's task asks FlowMesh for, if any."""
        return self.gpu


class RetrievalParam(Column):
    """One retrieval placeholder bound to a literal list or an upstream read,
    carrying any other key the user wrote for the worker."""

    model_config = ConfigDict(extra="allow")

    data: ListData | None = None


class RetrievalKey(DataSpecModel):
    """The column whose value is each emitted row's record key."""

    column: StrictStr


class RetrievalData(DataSpecModel):
    """A lumid-data backend retrieval."""

    _discriminator: ClassVar[DataType | None] = DataType.LUMID

    type: DataType
    mode: RetrievalMode
    rows: RetrievalRows | None = None
    require_non_empty_rows: bool | None = None
    lumid_data_url: str | None = None
    lumid_data_token: str | None = None
    params: list[RetrievalParam] = Field(default_factory=list)
    template: str | None = None
    table: str | None = None
    output_format: str | None = None
    encoding: str | None = None
    description: str | None = None
    schema_scope: str | None = None
    max_steps: int | None = None
    model: str | None = None
    verify: bool | None = None
    key: RetrievalKey | None = None


class SqlProfileData(DataSpecModel):
    """A SQL data-profile task."""

    _discriminator: ClassVar[DataType | None] = DataType.SQL

    type: DataType
    template: str
    params: list[RetrievalParam] = Field(default_factory=list)
    constraints: list[dict[str, Any]] | None = None
    num_test_queries: int | None = None
    table: str | None = None


class S3ProfileData(DataSpecModel):
    """An S3 data-profile task."""

    _discriminator: ClassVar[DataType | None] = DataType.S3

    type: DataType
    template: str
    params: list[RetrievalParam] = Field(default_factory=list)
    encoding: str | None = None


ModelTaskData = Annotated[
    ListData | GraphTemplateData | DataFrame,
    Field(union_mode="left_to_right"),
]

_MODEL_DATA: TypeAdapter[ModelTaskData] = TypeAdapter(ModelTaskData)
_PROFILE_DATA: TypeAdapter[SqlProfileData | S3ProfileData] = TypeAdapter(
    Annotated[SqlProfileData | S3ProfileData, Field(union_mode="left_to_right")]
)


def parse_data_spec(task_type: str, value: dict[str, Any]) -> DataSpecModel:
    """The model a serialized ``data_spec`` dict of ``task_type`` carries."""
    if not value:
        return DataSpecModel()
    if task_type not in ALL_TASK_TYPES:
        raise ValueError(f"data_spec of unknown task type {task_type!r}")
    try:
        if task_type == PYTHON_TASK_TYPE:
            return PythonData.model_validate(value)
        if task_type == RETRIEVAL_TASK_TYPE:
            return RetrievalData.model_validate(value)
        if task_type == PROFILE_TASK_TYPE:
            return _PROFILE_DATA.validate_python(value)
        return _MODEL_DATA.validate_python(value)
    except ValidationError as exc:
        raise ValueError(f"invalid data_spec for a {task_type} task: {exc}") from exc


_PLACEHOLDER_RE = re.compile(r"\$\{([^}.]+)\.([^}]+)\}")


def placeholder_references(value: Any) -> set[str]:
    """The node ids named by ``${node.path}`` placeholders in ``value``.

    ``value`` is a string or a model, dict or sequence nested inside one.
    Typed ``node`` fields are not placeholders and are not reported.
    """
    found: set[str] = set()
    seen: set[int] = set()
    pending: list[Any] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            found.update(match.group(1) for match in _PLACEHOLDER_RE.finditer(item))
        elif isinstance(item, Enum):
            continue
        elif isinstance(item, BaseModel):
            if id(item) in seen:
                continue
            seen.add(id(item))
            stored = {**item.__dict__, **(item.model_extra or {})}
            pending.extend(stored.values())
        elif isinstance(item, (dict, list, tuple, set, frozenset)):
            if id(item) in seen:
                continue
            seen.add(id(item))
            pending.extend(item.values() if isinstance(item, dict) else item)
    return found


NodeUpdate = Callable[[BaseModel, str], dict[str, Any] | None]
"""Field updates a mapped model's ``node`` rewrite returns, or ``None``."""


def _remap_entry(
    key: str,
    item: Any,
    mapping: Mapping[str, str],
    node_update: NodeUpdate | None = None,
) -> Any:
    """A dict or model field with its value renamed when it is a mapped node."""
    if key == "node" and isinstance(item, str) and item in mapping:
        return mapping[item]
    return _remap_value(item, mapping, node_update)


def _remap_value(
    value: Any,
    mapping: Mapping[str, str],
    node_update: NodeUpdate | None = None,
) -> Any:
    if isinstance(value, Enum):
        return value
    if isinstance(value, BaseModel):
        return remap_model(value, mapping, node_update)
    if isinstance(value, dict):
        return remap_node_dict(value, mapping, node_update)
    if isinstance(value, (list, tuple)):
        items = [_remap_value(item, mapping, node_update) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, str):
        return _PLACEHOLDER_RE.sub(
            lambda match: (
                f"${{{mapping[match.group(1)]}.{match.group(2)}}}"
                if match.group(1) in mapping
                else match.group(0)
            ),
            value,
        )
    return value


def remap_model[M: BaseModel](
    model: M,
    mapping: Mapping[str, str],
    node_update: NodeUpdate | None = None,
) -> M:
    """Copy ``model`` with the ``node`` keys and ``${node.path}`` placeholders
    of mapped nodes renamed, including inside its extra keys.

    ``node_update``, when given, is called for each model with a string
    ``node``; returned field updates replace the walker's rewrite of that model.
    """
    stored = {**model.__dict__, **(model.model_extra or {})}
    if node_update is not None:
        node = stored.get("node")
        if isinstance(node, str):
            updates = node_update(model, node)
            if updates is not None:
                return model.model_copy(update=updates)
    return model.model_copy(
        update={
            name: _remap_entry(name, item, mapping, node_update)
            for name, item in stored.items()
        }
    )


def remap_node_dict(
    spec: dict[str, Any],
    mapping: Mapping[str, str],
    node_update: NodeUpdate | None = None,
) -> dict[str, Any]:
    """Copy a free-form spec with the ``node`` keys and ``${node.path}``
    placeholders of mapped nodes renamed."""
    return {
        key: _remap_entry(key, item, mapping, node_update) for key, item in spec.items()
    }


def redirect_node_reads(value: Any, reads: Mapping[str, tuple[str, str]]) -> Any:
    """Copy a task spec, pointing reads of the steps in ``reads`` at the task
    that holds their result. ``reads`` maps a step to ``(task node, key)``."""

    def member_path(node: str, path: str) -> str:
        dotted = DotPath(path)
        if not dotted.is_relative_to(VALUE_FIELD):
            raise ValueError(f"cannot read '{path}' of fused step '{node}'")
        key = DotPath(f"members.{reads[node][1]}")
        return (VALUE_FIELD + key + dotted.relative_to(VALUE_FIELD)).as_dotted()

    def placeholder(match: re.Match[str]) -> str:
        node, path = match.group(1), match.group(2)
        if node not in reads:
            return match.group(0)
        return f"${{{reads[node][0]}.{member_path(node, path)}}}"

    if isinstance(value, dict):
        copied = {key: redirect_node_reads(item, reads) for key, item in value.items()}
        node = value.get("node")
        if isinstance(node, str) and node in reads:
            path = value.get("path")
            if not isinstance(path, str):
                raise ValueError(f"cannot read fused step '{node}' without a path")
            copied["node"] = reads[node][0]
            copied["path"] = member_path(node, path)
        return copied
    if isinstance(value, list):
        return [redirect_node_reads(item, reads) for item in value]
    if isinstance(value, str):
        return _PLACEHOLDER_RE.sub(placeholder, value)
    return value


Column.model_rebuild()
