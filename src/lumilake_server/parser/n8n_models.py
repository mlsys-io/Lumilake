"""The typed n8n export: the request envelope, each workflow, each node with its
notes, and one ``parameters`` model per supported node type.

``parse_n8n_payload`` validates the whole export once through these models, and
the node translators read typed fields off them.
"""

import json
from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    Tag,
    ValidationError,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from lumilake_server.data_specs import PythonMode, RetrievalRows

from .n8n_nodes.constants import (
    N8N_AGENT_NODE,
    N8N_CHAIN_TYPE,
    N8N_CHAT_TRIGGER,
    N8N_CODE_NODE,
    N8N_MODEL_NODE_TYPES,
    N8N_POSTGRES_NODE,
    N8N_S3_NODE,
)

type JsonValue = (
    StrictStr | StrictInt | StrictFloat | StrictBool | None | list[Any] | dict[str, Any]
)
"""A JSON value the parser scans for references or passes to an op unchanged."""

type JsonObject = dict[str, Any]


class OperationKind(StrEnum):
    """The chain-node kinds the parser turns into ops."""

    TEXT_GENERATION = "text-generation"
    IMAGE_GENERATION = "image-generation"
    IMAGE_UNDERSTANDING = "image-understanding"


class ChainMode(StrEnum):
    """How a chain node consumes its upstream rows."""

    ROWWISE = "rowwise"
    AGGREGATE = "aggregate"


def _positive_int(value: Any) -> int:
    """A positive integer, from a JSON number or the numeric string n8n writes."""
    if isinstance(value, str):
        text = value.strip()
        if not text.isdigit():
            raise ValueError("must be a positive integer")
        value = int(text)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("must be a positive integer")
    return value


PositiveInt = Annotated[StrictInt, BeforeValidator(_positive_int)]
"""A positive count: a JSON integer or a numeric string such as ``"3"``."""


def _notes_object(value: JsonValue) -> JsonValue:
    if value is None or value == "":
        return {}
    if not isinstance(value, str):
        return value
    raw = value.strip()
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in n8n notes: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError("n8n notes must be a JSON object")
    return loaded


class N8nNotes(BaseModel):
    """The notes keys every node may carry; a node family adds its own."""

    model_config = ConfigDict(extra="ignore")

    is_output: StrictBool | None = Field(
        default=None, validation_alias=AliasChoices("is-output", "is_output")
    )
    output_field: StrictStr | None = Field(
        default=None, validation_alias=AliasChoices("output-field", "output_field")
    )

    @field_validator("output_field")
    @classmethod
    def _output_field_named(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must be a non-empty string")
        return value

    @model_validator(mode="before")
    @classmethod
    def _decode(cls, value: Any) -> Any:
        return _notes_object(value)


class ChatTriggerNotes(N8nNotes):
    """The notes of a chat trigger node."""


class ChainNotes(N8nNotes):
    """The notes of a chain node, whose ``op-type`` selects its builder."""

    op_type: OperationKind | None = Field(
        default=None, validation_alias=AliasChoices("op-type", "op_type")
    )
    mode: ChainMode | None = None
    return_history: StrictBool | None = Field(
        default=None, validation_alias=AliasChoices("return-history", "return_history")
    )
    structural_outputs: list[JsonObject] | None = Field(
        default=None,
        validation_alias=AliasChoices("structural-outputs", "structural_outputs"),
    )
    image_input: StrictStr | None = Field(
        default=None, validation_alias=AliasChoices("image-input", "image_input")
    )
    image_path: StrictStr | None = Field(
        default=None, validation_alias=AliasChoices("image-path", "image_path")
    )
    model: StrictStr | None = None
    filters: JsonValue = None
    input: JsonValue = None

    @field_validator("op_type", mode="before")
    @classmethod
    def _refuse_data_retrieval(cls, value: Any) -> Any:
        if value == "data-retrieval":
            raise ValueError(
                "op-type 'data-retrieval' is unsupported. Use op-type 'text-generation'"
                " with notes.mode='rowwise' instead."
            )
        return value


class AgentNotes(N8nNotes):
    """The notes of an agent node."""

    schema_scope: StrictStr = Field(
        validation_alias=AliasChoices("schema-scope", "schema_scope")
    )
    output_format: StrictStr = Field(
        default="jsonl", validation_alias=AliasChoices("output-format", "output_format")
    )
    max_steps: PositiveInt | None = Field(
        default=None, validation_alias=AliasChoices("max-steps", "max_steps")
    )
    verify: StrictBool | StrictStr | None = None
    filters: JsonValue = None
    input: JsonValue = None

    @field_validator("schema_scope")
    @classmethod
    def _named(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value


class CodeNotes(N8nNotes):
    """The notes of a code node."""

    input: list[StrictStr] | None = Field(
        default=None, validation_alias=AliasChoices("inputs", "input")
    )
    mode: PythonMode | None = None
    by: StrictStr | None = None
    image: StrictStr | None = None
    timeout_s: StrictFloat | None = Field(
        default=None, gt=0, validation_alias=AliasChoices("timeout-s", "timeout_s")
    )
    memory_mb: StrictInt | None = Field(
        default=None, gt=0, validation_alias=AliasChoices("memory-mb", "memory_mb")
    )
    expected_runtime_s: StrictFloat | None = Field(
        default=None,
        gt=0,
        validation_alias=AliasChoices("expected-runtime-s", "expected_runtime_s"),
    )
    cache: StrictBool | None = None
    sample_value: JsonValue = Field(
        default=None, validation_alias=AliasChoices("sample-value", "sample_value")
    )

    @property
    def has_sample_value(self) -> bool:
        """Whether the notes carry a ``sample-value`` key at all."""
        return "sample-value" in self.model_fields_set or (
            "sample_value" in self.model_fields_set
        )


class RetrievalNotes(N8nNotes):
    """The notes of a postgres or s3 retrieval node."""

    rows: RetrievalRows | None = None


class ModelRef(BaseModel):
    """A model name written as a string or as an n8n resource locator."""

    model_config = ConfigDict(extra="ignore")

    value: StrictStr

    @model_validator(mode="before")
    @classmethod
    def _wrap_scalar(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return data
        return {"value": data}

    @field_validator("value")
    @classmethod
    def _named(cls, value: str) -> str:
        if not value:
            raise ValueError("must be a non-empty string")
        return value


class ModelOptions(BaseModel):
    """The sampling options a model node carries."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    max_tokens: PositiveInt | None = Field(
        default=None, validation_alias=AliasChoices("maxTokens", "max_tokens")
    )
    temperature: StrictFloat | None = None
    top_p: StrictFloat | None = Field(
        default=None, validation_alias=AliasChoices("topP", "top_p")
    )


class ModelConfig(BaseModel):
    """A model node's resolved request config."""

    model_config = ConfigDict(extra="ignore")

    model: StrictStr
    max_tokens: StrictInt | None = Field(default=None, gt=0)
    temperature: StrictFloat | None = None
    top_p: StrictFloat | None = None

    def to_dict(self) -> dict[str, Any]:
        """The config as the emitter hands it to the op."""
        return self.model_dump(exclude_none=True)


class VlmParameters(BaseModel):
    """The vision model a model node's notes pair with it."""

    model_config = ConfigDict(extra="ignore")

    model: ModelRef
    options: ModelOptions = Field(default_factory=ModelOptions)


class ModelSpecNotes(N8nNotes):
    """The notes of a model node, with its optional vision model."""

    vlm_parameters: VlmParameters | None = None

    def vision_config(self) -> ModelConfig | None:
        """The vision model these notes declare, if any."""
        if self.vlm_parameters is None:
            return None
        options = self.vlm_parameters.options
        return ModelConfig(
            model=self.vlm_parameters.model.value,
            max_tokens=options.max_tokens,
            temperature=options.temperature,
            top_p=options.top_p,
        )


class ModelSpecParams(BaseModel):
    """The parameters of a model node."""

    model_config = ConfigDict(extra="ignore")

    model: ModelRef
    options: ModelOptions = Field(default_factory=ModelOptions)

    def to_config(self) -> ModelConfig:
        """This node's resolved request config."""
        return ModelConfig(
            model=self.model.value,
            max_tokens=self.options.max_tokens,
            temperature=self.options.temperature,
            top_p=self.options.top_p,
        )


class ModelSpec(BaseModel):
    """A model node's config and its optional vision config."""

    config: ModelConfig
    vlm_config: ModelConfig | None = None


class ChatTriggerParams(BaseModel):
    """The parameters of a chat trigger node."""

    model_config = ConfigDict(extra="ignore")


class MessageValue(BaseModel):
    """One system message a chain node declares."""

    model_config = ConfigDict(extra="ignore")

    message: StrictStr | None = None


class MessageValues(BaseModel):
    """The ``messages`` parameter of a chain node."""

    model_config = ConfigDict(extra="ignore")

    message_values: list[MessageValue] = Field(
        default=[], validation_alias=AliasChoices("messageValues", "message_values")
    )


class ChainParams(BaseModel):
    """The parameters of a chain node."""

    model_config = ConfigDict(extra="ignore")

    text: StrictStr | None = None
    messages: MessageValues = Field(default_factory=MessageValues)


class AgentOptions(BaseModel):
    """The options an agent node carries."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    max_iterations: StrictInt | None = Field(
        default=None,
        gt=0,
        validation_alias=AliasChoices("maxIterations", "max_iterations"),
    )


class AgentParams(BaseModel):
    """The parameters of an agent node."""

    model_config = ConfigDict(extra="ignore")

    text: StrictStr | None = None
    options: AgentOptions | None = None

    @field_validator("options", mode="before")
    @classmethod
    def _falsy_options(cls, value: Any) -> Any:
        return value if value else None


class CodeParams(BaseModel):
    """The parameters of a code node."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    python_code: StrictStr | None = Field(
        default=None, validation_alias=AliasChoices("pythonCode", "python_code")
    )


class PostgresValue(BaseModel):
    """A postgres field written as a plain value or as an ``{value: ...}`` object."""

    model_config = ConfigDict(extra="ignore")

    value: JsonValue = None

    @model_validator(mode="before")
    @classmethod
    def _wrap_scalar(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return data
        return {"value": data}

    def text(self, field: str, node_name: str) -> str:
        """The field's non-empty text, naming the node and field when it is absent."""
        value = self.value
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"n8n postgres node '{node_name}' missing {field}")
        return value.strip()


class WhereEntry(BaseModel):
    """One where-clause entry of a postgres node."""

    model_config = ConfigDict(extra="ignore")

    column: JsonValue = None
    operation: StrictStr | None = None
    operator: StrictStr | None = None
    condition: StrictStr | None = None
    value: JsonValue = None


class WhereClause(BaseModel):
    """The ``where`` parameter of a postgres node."""

    model_config = ConfigDict(extra="ignore")

    values: list[WhereEntry] | None = None

    @field_validator("values", mode="before")
    @classmethod
    def _list_only(cls, value: Any) -> Any:
        if value is not None and not isinstance(value, list):
            raise ValueError("must be a list")
        return value

    @property
    def entries(self) -> list[WhereEntry]:
        """The where entries, empty when the clause declares none."""
        return self.values or []


class PostgresOptions(BaseModel):
    """The options a postgres node carries."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    output_columns: list[StrictStr] | None = Field(
        default=None, validation_alias=AliasChoices("outputColumns", "output_columns")
    )


class PostgresParams(BaseModel):
    """The parameters of a postgres node."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    operation: StrictStr | None = None
    query: PostgresValue | None = None
    schema_name: PostgresValue | None = Field(default=None, validation_alias="schema")
    table: PostgresValue | None = None
    limit: JsonValue = None
    where: WhereClause | None = None
    options: PostgresOptions | None = None

    @field_validator("where", mode="before")
    @classmethod
    def _where_object(cls, value: Any) -> Any:
        if value is not None and not isinstance(value, dict):
            raise ValueError("must be an object")
        return value


class S3Options(BaseModel):
    """The options an s3 node carries."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    folder_key: StrictStr | None = Field(
        default=None, validation_alias=AliasChoices("folderKey", "folder_key")
    )


class S3Params(BaseModel):
    """The parameters of an s3 node."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    bucket_name: StrictStr | None = Field(
        default=None, validation_alias=AliasChoices("bucketName", "bucket_name")
    )
    operation: StrictStr | None = None
    options: S3Options | None = None
    lake_retrieval: StrictBool | None = Field(
        default=None, validation_alias=AliasChoices("lakeRetrieval", "lake_retrieval")
    )


class Connection(BaseModel):
    """One edge of an n8n connections object."""

    model_config = ConfigDict(extra="ignore")

    node: StrictStr | None = None
    type: StrictStr | None = None
    index: StrictInt | None = None


class Connections(BaseModel):
    """The connections object: each source's edge groups, keyed by edge type.

    A source group may be written as an empty list or ``null``; both carry no
    edges. An edge group holds one slot per output, each a list of targets, or
    ``null`` when the output is unconnected. A slot that is not a list, or a
    target that is not an object, is not an edge and is dropped.
    """

    model_config = ConfigDict(extra="ignore")

    groups: dict[str, dict[str, list[list[Connection] | None]]] = Field(
        default_factory=dict
    )

    @model_validator(mode="before")
    @classmethod
    def _read_groups(cls, value: Any) -> Any:
        if value is None:
            return {"groups": {}}
        if not isinstance(value, dict):
            raise ValueError("n8n workflow connections must be an object")
        groups: dict[str, dict[str, list[list[Connection] | None]]] = {}
        for source, edge_groups in value.items():
            if not isinstance(edge_groups, dict):
                continue
            slots: dict[str, list[list[Connection] | None]] = {}
            for edge_type, slot_list in edge_groups.items():
                if not isinstance(slot_list, list):
                    continue
                slots[str(edge_type)] = [
                    _targets(slot) if isinstance(slot, list) else None
                    for slot in slot_list
                ]
            groups[str(source)] = slots
        return {"groups": groups}

    def edges(self) -> list[tuple[str, str, list[Connection]]]:
        """Each source's connected slots, as ``(source, edge type, targets)``."""
        edges: list[tuple[str, str, list[Connection]]] = []
        for source, slots in self.groups.items():
            for edge_type, slot_list in slots.items():
                targets = [
                    target
                    for slot in slot_list
                    for target in (slot or [])
                    if target.node
                ]
                if targets:
                    edges.append((source, edge_type, targets))
        return edges


def _targets(slot: list[Any]) -> list[Connection]:
    """The targets one slot names, each read as a connection."""
    targets: list[Connection] = []
    for item in slot:
        if not isinstance(item, dict):
            continue
        try:
            target = Connection.model_validate(item)
        except ValidationError:
            continue
        targets.append(target)
    return targets


class N8nBaseNode(BaseModel):
    """The keys every n8n node carries; a node family narrows parameters and notes."""

    model_config = ConfigDict(extra="ignore")

    type: StrictStr
    name: StrictStr
    parameters: Any
    notes: N8nNotes = Field(default_factory=N8nNotes)

    @field_validator("name")
    @classmethod
    def _named(cls, value: str) -> str:
        if not value:
            raise ValueError("must be a non-empty string")
        return value

    @property
    def is_output(self) -> bool:
        return bool(self.notes.is_output)

    @property
    def output_field(self) -> str | None:
        return self.notes.output_field


class N8nChatTriggerNode(N8nBaseNode):
    """A chat-trigger input node."""

    parameters: ChatTriggerParams
    notes: ChatTriggerNotes = Field(default_factory=ChatTriggerNotes)


class N8nChainNode(N8nBaseNode):
    """A chain node; its notes select the builder."""

    parameters: ChainParams
    notes: ChainNotes = Field(default_factory=ChainNotes)


class N8nAgentNode(N8nBaseNode):
    """An agent node."""

    parameters: AgentParams
    notes: AgentNotes


class N8nCodeNode(N8nBaseNode):
    """A code node."""

    parameters: CodeParams
    notes: CodeNotes = Field(default_factory=CodeNotes)


class N8nPostgresNode(N8nBaseNode):
    """A postgres retrieval node."""

    parameters: PostgresParams
    notes: RetrievalNotes = Field(default_factory=RetrievalNotes)


class N8nS3Node(N8nBaseNode):
    """An s3 retrieval node."""

    parameters: S3Params
    notes: RetrievalNotes = Field(default_factory=RetrievalNotes)

    @property
    def is_lake_retrieval(self) -> bool:
        return bool(self.parameters.lake_retrieval)


class N8nModelNode(N8nBaseNode):
    """A model node: the text model and, when its notes declare it, a vision model."""

    parameters: ModelSpecParams
    notes: ModelSpecNotes = Field(default_factory=ModelSpecNotes)

    def to_spec(self) -> ModelSpec:
        """This node's model config and its optional vision config."""
        return ModelSpec(
            config=self.parameters.to_config(),
            vlm_config=self.notes.vision_config(),
        )


class N8nUnknownNode(N8nBaseNode):
    """A node whose type the parser does not support; the walk refuses it."""

    notes: N8nNotes = Field(default_factory=N8nNotes)


_TAG_BY_TYPE: dict[str, str] = {
    N8N_CHAT_TRIGGER: "chat_trigger",
    N8N_CHAIN_TYPE: "chain",
    N8N_AGENT_NODE: "agent",
    N8N_CODE_NODE: "code",
    N8N_POSTGRES_NODE: "postgres",
    N8N_S3_NODE: "s3",
}


def _node_tag(value: Any) -> str:
    """The union tag of a node, read from its type before it is validated."""
    node_type: Any
    if isinstance(value, N8nBaseNode):
        node_type = value.type
    elif isinstance(value, dict):
        node_type = value.get("type")
    else:
        return "unknown"
    if not isinstance(node_type, str):
        return "unknown"
    if node_type in N8N_MODEL_NODE_TYPES:
        return "model"
    return _TAG_BY_TYPE.get(node_type, "unknown")


N8nNode = Annotated[
    Annotated[N8nChatTriggerNode, Tag("chat_trigger")]
    | Annotated[N8nChainNode, Tag("chain")]
    | Annotated[N8nAgentNode, Tag("agent")]
    | Annotated[N8nCodeNode, Tag("code")]
    | Annotated[N8nPostgresNode, Tag("postgres")]
    | Annotated[N8nS3Node, Tag("s3")]
    | Annotated[N8nModelNode, Tag("model")]
    | Annotated[N8nUnknownNode, Tag("unknown")],
    Discriminator(_node_tag),
]
"""One node, already its typed model for its type."""


class NodeNames(BaseModel):
    """Every node's name, read before the nodes themselves are validated.

    A node that fails validation has no model of its own, so its name is read
    here first from the same list and used to name it in the refusal.
    """

    names: list[str | None] = Field(default_factory=list)

    @field_validator("names", mode="before")
    @classmethod
    def _present(cls, value: Any) -> Any:
        if not isinstance(value, list):
            raise ValueError("n8n workflow must contain nodes list")
        names: list[str | None] = []
        for node in value:
            if not isinstance(node, dict):
                raise ValueError("n8n nodes must be objects")
            name = node.get("name")
            names.append(name if isinstance(name, str) and name else None)
        return names


class N8nExportWorkflow(BaseModel):
    """One n8n export workflow: its typed nodes and its connections."""

    model_config = ConfigDict(extra="ignore")

    nodes: list[N8nNode]
    connections: Connections = Field(default_factory=Connections)

    @field_validator("nodes", mode="wrap")
    @classmethod
    def _named_refusal(cls, value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
        names = NodeNames.model_validate({"names": value}).names
        try:
            return handler(value)
        except ValidationError as exc:
            error = exc.errors()[0]
            node_idx, _, *path = error["loc"]
            node_name = names[int(node_idx)] or f"node {node_idx}"
            message = error["msg"].removeprefix("Value error, ")
            field = ".".join(str(part) for part in path)
            if field.rsplit(".", 1)[-1] == "where" and message == "must be an object":
                raise ValueError(
                    f"n8n node '{node_name}' where must be an object"
                ) from None
            raise ValueError(
                f"n8n node '{node_name}': {field}: {message}"
                if field
                else f"n8n node '{node_name}': {message}"
            ) from None

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        seen: set[str] = set()
        for node in self.nodes:
            if node.name in seen:
                raise ValueError(f"Duplicate node name: {node.name}")
            seen.add(node.name)
        return self

    def node_map(self) -> dict[str, N8nNode]:
        """The nodes keyed by name."""
        return {node.name: node for node in self.nodes}

    def incoming_edges(self) -> dict[str, list[Connection]]:
        """Every node's incoming edges, keyed by the destination node name."""
        incoming: dict[str, list[Connection]] = {node.name: [] for node in self.nodes}
        for src, edge_type, targets in self.connections.edges():
            for target in targets:
                incoming.setdefault(str(target.node), []).append(
                    Connection(node=src, type=edge_type)
                )
        return incoming


class N8nGraphItem(BaseModel):
    """One graph of a request: its workflow, the inputs it runs with, its name."""

    model_config = ConfigDict(extra="ignore")

    workflow: N8nExportWorkflow = Field(
        validation_alias=AliasChoices("workflow", "graph", "template")
    )
    inputs: dict[str, list[StrictStr]] = {}
    name: StrictStr | None = None
    scope: StrictStr | None = None

    @field_validator("name", "scope")
    @classmethod
    def _named(cls, value: str | None) -> str | None:
        return value or None


class N8nGraphRequest(BaseModel):
    """The n8n request envelope: the graphs it carries, validated once each."""

    model_config = ConfigDict(extra="ignore")

    graphs: list[N8nGraphItem]


_WORKFLOW_ALIASES = frozenset({"workflow", "graph", "template"})


def request_error(exc: ValidationError) -> str:
    """One n8n request refusal, in the parser's wording.

    A node refusal is already formatted against its node's name by the workflow
    model, so it is returned as it stands.
    """
    error = exc.errors()[0]
    message = error["msg"].removeprefix("Value error, ")
    loc = error["loc"]
    if not loc or loc[0] != "graphs":
        return message
    if len(loc) == 1:
        return "n8n payload must contain 'graphs' list"
    graph_idx = int(loc[1])
    if len(loc) == 2:
        return "each graph must be an object"
    is_workflow = loc[2] in _WORKFLOW_ALIASES
    if is_workflow and len(loc) == 3:
        if error["type"] in {"missing", "model_type"}:
            return f"graph {graph_idx} missing workflow json"
        return message
    if is_workflow and loc[3:4] == ("nodes",):
        if error["type"] == "missing":
            return "n8n workflow must contain nodes list"
        return message
    if loc[2] == "inputs":
        return f"graph {graph_idx} inputs must be an object"
    if error["type"] == "value_error":
        return message
    path = ".".join(str(part) for part in loc[2:])
    return f"graph {graph_idx}: {path}: {message}"
