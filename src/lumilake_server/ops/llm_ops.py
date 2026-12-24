"""The LLM op family: chat, completion, vision, image generation, embedding."""

from typing import Any, ClassVar, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_validator,
    model_validator,
)

from lumilake_server.common import GenerationConfig
from lumilake_server.data_specs import (
    ColumnTable,
    KeySeed,
    NodeColumn,
    NodeRead,
    SeedForm,
)
from lumilake_server.ops.data_ops import (
    DataOp,
    DataSpec,
    MessageOp,
    OpMessage,
    message_data,
)
from lumilake_server.ops.ops import Op, RowShape


class RowwiseMessages(BaseModel):
    """One chat-message list per row, read at a path from the op's messages column."""

    model_config = ConfigDict(extra="ignore")

    # The producer the column reads, bound from the chat op's inputs.
    node: str | None = None
    path: str | None = None

    @field_validator("path")
    @classmethod
    def _non_empty(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("RowwiseMessages path must be a non-empty string")
        return value

    def to_dict(self, node: str) -> dict[str, str]:
        payload = {"node": node}
        if self.path is not None:
            payload["path"] = self.path
        return payload


class LLMSpec(BaseModel):
    """The generation config and cache flag every LLM op declares."""

    model_config = ConfigDict(extra="ignore")

    config: GenerationConfig
    cacheable: bool = False

    @property
    def column_tables(self) -> list[ColumnTable]:
        """The node-column tables this spec declares, for input wiring."""
        return []

    @property
    def reads_whole_conversations(self) -> bool:
        """Whether the spec reads each row's whole conversation from a column."""
        return False


class TextModelSpec(LLMSpec):
    """The settings a text chat and a text completion share."""

    model_revision: StrictStr | None = Field(
        default=None,
        description="The commit of the model repository to load; unset loads `main`.",
    )


class RowwiseChatSpec(LLMSpec):
    """The chat settings a text and vision op share."""

    return_history: bool = False
    rowwise_template: str | None = None
    rowwise_columns: ColumnTable | None = None
    system_messages: list[str] | None = None

    @property
    def column_tables(self) -> list[ColumnTable]:
        """The node-column tables this spec declares, for input wiring."""
        return [self.rowwise_columns] if self.rowwise_columns is not None else []


class LLMChatSpec(RowwiseChatSpec, TextModelSpec):
    """A text chat's declared settings."""

    structural_outputs: dict[str, Any] | list[dict[str, Any]] | None = None
    aggregate_table: ColumnTable | None = None
    rowwise_messages: RowwiseMessages | None = None
    rowwise_seed: SeedForm | None = None
    condition: dict[str, str] | None = None

    @field_validator("rowwise_seed", mode="before")
    @classmethod
    def _seed_reads_the_whole_output(cls, value: Any) -> Any:
        """A key form stays as written for the lowering; a column read keeps its
        node, with a null or absent path reading the whole output."""
        if not isinstance(value, dict) or "key" in value:
            return value
        seed = {
            key: value[key] for key in ("node", "path") if value.get(key) is not None
        }
        seed.setdefault("path", "")
        return seed

    @field_validator("rowwise_seed")
    @classmethod
    def _seed_names_a_node(cls, value: KeySeed | NodeRead | None) -> Any:
        if isinstance(value, NodeRead) and not isinstance(value, KeySeed):
            if not value.node.strip():
                raise ValueError("node must be a non-empty string")
        return value

    @model_validator(mode="after")
    def _seed_fits_a_rowwise_chat(self) -> Self:
        """A per-row seed column ref fits only a rowwise chat that takes one seed."""
        seed = self.rowwise_seed
        if seed is None:
            return self
        if self.rowwise_template is None:
            raise ValueError(
                "rowwise_seed needs a rowwise_template; only a rowwise LLMChatOp seeds"
                " each row separately"
            )
        num_beams = self.config.num_beams
        if num_beams is not None and num_beams > 1:
            raise ValueError(
                "rowwise_seed is not supported with num_beams > 1: the beam path takes"
                " no per-row seed"
            )
        return self

    @property
    def column_tables(self) -> list[ColumnTable]:
        tables = [] if self.aggregate_table is None else [self.aggregate_table]
        return tables + super().column_tables

    @property
    def reads_whole_conversations(self) -> bool:
        return self.rowwise_messages is not None


class LLMCompletionSpec(TextModelSpec):
    """A completion op's declared settings."""

    @model_validator(mode="after")
    def _local_only(self) -> Self:
        """Completion renders raw prompts, so it takes no API or chat template."""
        if self.config.api is not None:
            raise ValueError("LLMCompletionOp does not support API mode")
        if self.config.chat_template_kwargs is not None:
            raise ValueError(
                "LLMCompletionOp does not apply the chat template, so it does not"
                " support chat_template_kwargs"
            )
        return self


class LLMVisionSpec(RowwiseChatSpec):
    """A vision chat's declared settings."""

    image_source: str
    image_path: str = "images"

    @field_validator("image_source")
    @classmethod
    def _image_source_named(cls, value: str) -> str:
        if not value:
            raise ValueError("LLMVisionOp requires image_source")
        return value


def _refuse_fields_beside_rowwise_messages(
    op_kind: str,
    producer: Op,
    spec: LLMChatSpec,
) -> None:
    """Refuse a field the column would make moot: the column supplies each
    row's whole conversation."""
    beside: list[tuple[str, Any]] = [
        ("aggregate_table", spec.aggregate_table),
        ("rowwise_template", spec.rowwise_template),
        ("rowwise_columns", spec.rowwise_columns),
        ("system_messages", spec.system_messages),
        ("condition", spec.condition),
        ("return_history", spec.return_history or None),
    ]
    for field, value in beside:
        if value is None:
            continue
        raise ValueError(
            f"{op_kind} combines rowwise_messages with {field};"
            f" the column '{producer.id}' supplies the whole conversation, so"
            " the field beside it would be ignored. Drop it, or drop the"
            " messages column."
        )


def _beam_count(config: GenerationConfig) -> int:
    """The beam count the sampler uses, typed or passed through the extra params."""
    if config.num_beams is not None:
        return config.num_beams
    extra = (config.extra_sampling_params or {}).get("num_beams")
    if isinstance(extra, int) and not isinstance(extra, bool):
        return extra
    return 1


def _decodes_by_sampling(config: GenerationConfig) -> bool:
    """An absent temperature draws; ``temperature: 0`` or ``num_beams > 1`` is
    deterministic."""
    if _beam_count(config) > 1:
        return False
    return config.temperature != 0


class LLMOp(Op):
    spec: LLMSpec
    validates_output: ClassVar[bool] = False

    def __init__(self, inputs: list[Op] | None, spec: LLMSpec) -> None:
        super().__init__(inputs)
        self.spec = spec
        self.model_revision = (
            spec.model_revision if isinstance(spec, TextModelSpec) else None
        )
        if spec.config.output_enforcement is not None and not self.validates_output:
            raise ValueError(
                f"{type(self).__name__} does not support config.output_enforcement;"
                " use it only on LLMChatOp."
            )

    def _serialize(self) -> dict[str, Any]:
        raise NotImplementedError()


class RowwiseChatOp(LLMOp):
    """A chat-shaped op shared by the text and vision chats."""

    spec: RowwiseChatSpec

    @property
    def messages(self) -> Op:
        return self.inputs[0]

    @property
    def rowwise_messages_op(self) -> Op | None:
        """The input the column reads each row's whole conversation from."""
        return self.inputs[1] if self.spec.reads_whole_conversations else None

    @property
    def row_shape(self) -> RowShape:
        """A row template groups a table's rows; any other chat emits one per row."""
        return RowShape.GROUPED if self.spec.rowwise_template else RowShape.PER_ROW

    def add_column_producers(self, other_ops: dict[str, Op]) -> None:
        """Add each node column's producer op to the chat's inputs."""
        for table in self.spec.column_tables:
            for column in table:
                if not isinstance(column, NodeColumn):
                    continue
                producer = other_ops.get(column.node)
                if producer is not None and producer not in self.inputs:
                    self.inputs.append(producer)


class LLMChatOp(RowwiseChatOp):
    spec: LLMChatSpec
    validates_output: ClassVar[bool] = True

    @property
    def samples(self) -> bool:
        return _decodes_by_sampling(self.spec.config)

    def __init__(
        self,
        messages: list[OpMessage] | Op,
        spec: LLMChatSpec,
        rowwise_messages_op: Op | None = None,
        rowwise_seed_op: Op | None = None,
    ) -> None:
        messages = messages if isinstance(messages, Op) else message_data(messages)
        inputs: list[Op] = [messages]
        if spec.rowwise_messages is not None:
            if rowwise_messages_op is None:
                raise ValueError(
                    f"{type(self).__name__} rowwise_messages requires the producing op"
                )
            _refuse_fields_beside_rowwise_messages(
                type(self).__name__, rowwise_messages_op, spec
            )
            if not isinstance(messages, MessageOp) or messages.spec.messages:
                raise ValueError(
                    f"{type(self).__name__} combines rowwise_messages with"
                    " messages; the column supplies each row's whole"
                    " conversation, so a message beside it would be ignored."
                )
            # Keep the column's producer in the graph traversal.
            inputs.append(rowwise_messages_op)
        seed = spec.rowwise_seed
        if seed is not None:
            if not isinstance(seed, NodeRead):
                raise ValueError(
                    f"{type(self).__name__} rowwise_seed is still a key form; it"
                    " reaches a chat only as the column the parser lowered it to"
                )
            if rowwise_seed_op is None:
                raise ValueError(
                    f"{type(self).__name__} rowwise_seed requires the producing op"
                )
            if rowwise_seed_op.id != seed.node:
                raise ValueError(
                    f"{type(self).__name__} rowwise_seed names node"
                    f" '{seed.node}' but its producing op is"
                    f" '{rowwise_seed_op.id}'"
                )
            if rowwise_seed_op not in inputs:
                # The seed's producer may feed no message, so keep it in the
                # graph the same way the messages column does.
                inputs.append(rowwise_seed_op)
        super().__init__(inputs, spec)

    def _serialize(self) -> dict[str, Any]:
        spec = self.spec
        payload: dict[str, Any] = dict(
            messages=self.messages.id,
            config=spec.config.model_dump(),
            return_history=spec.return_history,
            cacheable=spec.cacheable,
        )
        if spec.structural_outputs is not None:
            payload["structural_outputs"] = spec.structural_outputs
        if spec.aggregate_table is not None:
            payload["aggregate_table"] = [
                column.model_dump(exclude_none=True) for column in spec.aggregate_table
            ]
        if spec.rowwise_template is not None:
            payload["rowwise_template"] = spec.rowwise_template
        if spec.rowwise_columns is not None:
            payload["rowwise_columns"] = [
                column.model_dump(exclude_none=True) for column in spec.rowwise_columns
            ]
        if spec.rowwise_messages is not None:
            payload["rowwise_messages"] = spec.rowwise_messages.to_dict(
                self.inputs[1].id
            )
        if spec.rowwise_seed is not None:
            payload["rowwise_seed"] = spec.rowwise_seed.model_dump()
        if spec.system_messages is not None:
            payload["system_messages"] = spec.system_messages
        if spec.condition is not None:
            payload["condition"] = spec.condition
        return payload


def llm_chat(
    messages: list[OpMessage] | Op,
    config: GenerationConfig | None = None,
    return_history: bool = False,
    cacheable: bool = False,
    structural_outputs: dict[str, Any] | list[dict[str, Any]] | None = None,
    aggregate_table: ColumnTable | None = None,
    rowwise_template: str | None = None,
    rowwise_columns: ColumnTable | None = None,
    rowwise_messages: RowwiseMessages | None = None,
    rowwise_messages_op: Op | None = None,
    system_messages: list[str] | None = None,
    condition: dict[str, str] | None = None,
    rowwise_seed: NodeRead | None = None,
    rowwise_seed_op: Op | None = None,
    model_revision: str | None = None,
) -> LLMChatOp:
    """Build a chat op from its settings."""
    spec = LLMChatSpec(
        config=config or GenerationConfig.from_env(),
        cacheable=cacheable,
        model_revision=model_revision,
        return_history=return_history,
        structural_outputs=structural_outputs,
        aggregate_table=aggregate_table,
        rowwise_template=rowwise_template,
        rowwise_columns=rowwise_columns,
        rowwise_messages=rowwise_messages,
        rowwise_seed=rowwise_seed,
        system_messages=system_messages,
        condition=condition,
    )
    return LLMChatOp(messages, spec, rowwise_messages_op, rowwise_seed_op)


class LLMCompletionOp(LLMOp):
    """Generate from rendered string prompts without a chat template."""

    spec: LLMCompletionSpec

    @property
    def samples(self) -> bool:
        return _decodes_by_sampling(self.spec.config)

    def __init__(self, prompt: str | list[str] | Op, spec: LLMCompletionSpec) -> None:
        prompt_op = (
            prompt
            if isinstance(prompt, Op)
            else DataOp(DataSpec(data=_as_prompt_list(prompt)))
        )
        super().__init__([prompt_op], spec)

    @property
    def prompt(self) -> Op:
        return self.inputs[0]

    def _serialize(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt.id,
            "config": self.spec.config.model_dump(),
            "cacheable": self.spec.cacheable,
        }


def _as_prompt_list(prompt: str | list[str]) -> list[str]:
    values = [prompt] if isinstance(prompt, str) else list(prompt)
    if not values or not all(isinstance(value, str) and value for value in values):
        raise ValueError("LLMCompletionOp prompt must contain non-empty strings")
    return values


def llm_completion(
    prompt: str | list[str] | Op,
    config: GenerationConfig | None = None,
    cacheable: bool = False,
    model_revision: str | None = None,
) -> LLMCompletionOp:
    """Run rendered string prompts through raw local generation."""
    spec = LLMCompletionSpec(
        config=config or GenerationConfig.from_env(),
        cacheable=cacheable,
        model_revision=model_revision,
    )
    return LLMCompletionOp(prompt, spec)


class LLMVisionOp(RowwiseChatOp):
    """A chat that reads an image through its embedding."""

    spec: LLMVisionSpec

    def __init__(
        self,
        messages: list[OpMessage] | Op,
        spec: LLMVisionSpec,
        image_source_op: Op | None = None,
    ) -> None:
        message_op = messages if isinstance(messages, Op) else message_data(messages)
        inputs: list[Op] = [message_op]
        if image_source_op is not None:
            # Ensure the image source is part of the graph traversal.
            inputs.append(image_source_op)
        LLMOp.__init__(self, inputs, spec)

    def _serialize(self) -> dict[str, Any]:
        spec = self.spec
        payload: dict[str, Any] = dict(
            messages=self.messages.id,
            config=spec.config.model_dump(),
            return_history=spec.return_history,
            cacheable=spec.cacheable,
            image_source=spec.image_source,
            image_path=spec.image_path,
        )
        if spec.rowwise_template is not None:
            payload["rowwise_template"] = spec.rowwise_template
        if spec.rowwise_columns is not None:
            payload["rowwise_columns"] = [
                column.model_dump(exclude_none=True) for column in spec.rowwise_columns
            ]
        if spec.system_messages is not None:
            payload["system_messages"] = spec.system_messages
        return payload


def llm_vision(
    messages: list[OpMessage] | Op,
    image_source: str,
    image_path: str = "images",
    image_source_op: Op | None = None,
    config: GenerationConfig | None = None,
    return_history: bool = False,
    rowwise_template: str | None = None,
    rowwise_columns: ColumnTable | None = None,
    system_messages: list[str] | None = None,
    cacheable: bool = False,
) -> LLMVisionOp:
    """Build a vision chat op from its settings."""
    spec = LLMVisionSpec(
        config=config or GenerationConfig.from_env(),
        cacheable=cacheable,
        return_history=return_history,
        rowwise_template=rowwise_template,
        rowwise_columns=rowwise_columns,
        system_messages=system_messages,
        image_source=image_source,
        image_path=image_path,
    )
    return LLMVisionOp(messages, spec, image_source_op)


class ImageGenerationOp(LLMOp):
    """Op for generating images from text content."""

    spec: LLMSpec

    @property
    def samples(self) -> bool:
        """Every generation is a fresh draw of the diffusion sampler."""
        return True

    def __init__(self, content: str | Op, spec: LLMSpec) -> None:
        content_op = (
            content if isinstance(content, Op) else DataOp(DataSpec(data=[content]))
        )
        super().__init__([content_op], spec)

    @property
    def content(self) -> Op:
        return self.inputs[0]

    def _serialize(self) -> dict[str, Any]:
        return dict(
            content=self.content.id,
            config=self.spec.config.model_dump(),
            cacheable=self.spec.cacheable,
        )


def image_generation(
    content: str | Op,
    config: GenerationConfig | None = None,
    cacheable: bool = False,
) -> ImageGenerationOp:
    """Build an image generation op from its settings."""
    spec = LLMSpec(config=config or GenerationConfig.from_env(), cacheable=cacheable)
    return ImageGenerationOp(content, spec)


__all__ = [
    "LLMChatOp",
    "LLMChatSpec",
    "LLMCompletionOp",
    "LLMCompletionSpec",
    "LLMOp",
    "LLMSpec",
    "LLMVisionOp",
    "LLMVisionSpec",
    "RowwiseMessages",
    "image_generation",
    "llm_chat",
    "llm_completion",
    "llm_vision",
]
