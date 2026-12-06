"""The LLM op family: chat, completion, vision, image generation, embedding.

Each op holds its declared settings in one typed spec model; graph wiring
(message and seed producers) stays on the op.
"""

from typing import Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from lumilake_server.common import GenerationConfig
from lumilake_server.data_specs import (
    ColumnTable,
    NodeColumn,
    NodeRead,
)
from lumilake_server.ops.data_ops import (
    DataOp,
    DataSpec,
    MessageOp,
    OpMessage,
    message_data,
)
from lumilake_server.ops.ops import Op, RowShape
from lumilake_server.ops.spec_validation import validate_fields


class RowwiseMessages(BaseModel):
    """Locates one chat-message list per row at ``path`` under the chat op's
    producing ``rowwise_messages_op`` input; an absent path reads that
    producer's whole output."""

    model_config = ConfigDict(extra="ignore")

    # A serialized payload names the producer node beside the path; the op resolves that
    # node from its inputs, so the key is ignored.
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
    """Settings every LLM op declares: its generation config and cache flag.

    A serialized payload also carries the op's wiring keys (its message, prompt or
    content node), which the spec ignores: the op resolves those itself."""

    model_config = ConfigDict(extra="ignore")

    config: GenerationConfig
    cacheable: bool = False

    validates_output: ClassVar[bool] = False

    @property
    def column_tables(self) -> list[ColumnTable]:
        """The node-column tables this spec declares, for input wiring."""
        return []

    @property
    def reads_whole_conversations(self) -> bool:
        """Whether the spec reads each row's whole conversation from a column."""
        return False

    @model_validator(mode="after")
    def _no_output_enforcement(self) -> Self:
        """Only a text chat op validates its output, so only it takes the block."""
        if self.config.output_enforcement is not None and not self.validates_output:
            raise ValueError(
                "does not support config.output_enforcement; use it only on LLMChatOp."
            )
        return self


class RowwiseChatSpec(LLMSpec):
    """The settings a text or vision chat shares: history, the row template and
    its columns, and the system messages."""

    return_history: bool = False
    rowwise_template: str | None = None
    rowwise_columns: ColumnTable | None = None
    system_messages: list[str] | None = None


class LLMChatSpec(RowwiseChatSpec):
    """A text chat's declared settings: the shared chat fields plus structured
    output, the aggregate table, the messages column, the seed and a
    condition."""

    validates_output: ClassVar[bool] = True

    structural_outputs: dict[str, Any] | list[dict[str, Any]] | None = None
    aggregate_table: ColumnTable | None = None
    rowwise_messages: RowwiseMessages | None = None
    rowwise_seed: NodeRead | None = None
    condition: dict[str, str] | None = None

    @field_validator("rowwise_seed", mode="before")
    @classmethod
    def _seed_reads_the_whole_output(cls, value: Any) -> Any:
        """A null seed path reads the producer's whole output."""
        if isinstance(value, dict):
            return {
                key: item for key, item in value.items() if key in ("node", "path")
            } | {"path": value.get("path") or ""}
        return value

    @model_validator(mode="after")
    def _seed_fits_a_rowwise_chat(self) -> Self:
        """A per-row seed column ref only fits a rowwise chat op on a backend
        that accepts one seed per prompt."""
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
        if self.config.api is not None:
            raise ValueError(
                "rowwise_seed is available only for local vLLM generation, not API"
                " mode, which takes no per-row seed"
            )
        return self

    @property
    def column_tables(self) -> list[ColumnTable]:
        return [
            table
            for table in (self.aggregate_table, self.rowwise_columns)
            if table is not None
        ]

    @property
    def reads_whole_conversations(self) -> bool:
        return self.rowwise_messages is not None


class LLMCompletionSpec(LLMSpec):
    """A completion op's declared settings."""

    @model_validator(mode="after")
    def _local_only(self) -> Self:
        """Completion renders raw prompts, so it takes neither the API route
        nor the chat template."""
        if self.config.api is not None:
            raise ValueError("LLMCompletionOp does not support API mode")
        if self.config.chat_template_kwargs is not None:
            raise ValueError(
                "LLMCompletionOp does not apply the chat template, so it does not"
                " support chat_template_kwargs"
            )
        return self


class LLMVisionSpec(RowwiseChatSpec):
    """A vision chat's declared settings: the shared chat fields plus the image
    it reads."""

    validates_output: ClassVar[bool] = False

    image_source: str
    image_path: str = "images"

    @property
    def column_tables(self) -> list[ColumnTable]:
        return [self.rowwise_columns] if self.rowwise_columns is not None else []

    @field_validator("image_source")
    @classmethod
    def _image_source_named(cls, value: str) -> str:
        if not value:
            raise ValueError("LLMVisionOp requires image_source")
        return value


class ImageGenerationSpec(LLMSpec):
    """An image generation op's declared settings."""


def build_chat_spec(fields: dict[str, Any], where: str) -> LLMChatSpec:
    """Validate one chat op entry, naming the op and field in the error."""
    return validate_fields(LLMChatSpec, fields, where)


def build_completion_spec(fields: dict[str, Any], where: str) -> LLMCompletionSpec:
    """Validate one completion op entry, naming the op and field in the error."""
    return validate_fields(LLMCompletionSpec, fields, where)


def build_vision_spec(fields: dict[str, Any], where: str) -> LLMVisionSpec:
    """Validate one vision chat entry, naming the op and field in the error."""
    return validate_fields(LLMVisionSpec, fields, where)


def build_image_generation_spec(
    fields: dict[str, Any], where: str
) -> ImageGenerationSpec:
    """Validate one image generation entry, naming the op and field."""
    return validate_fields(ImageGenerationSpec, fields, where)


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


def _decodes_by_sampling(config: GenerationConfig) -> bool:
    """An absent temperature draws; ``temperature: 0`` or ``num_beams > 1`` is
    deterministic."""
    if config.num_beams is not None and config.num_beams > 1:
        return False
    return config.temperature != 0


class LLMOp(Op):
    spec: LLMSpec
    # Whether this op validates its own output; only a text LLMChatOp does.
    validates_output: ClassVar[bool] = False

    def __init__(self, inputs: list[Op] | None, spec: LLMSpec) -> None:
        super().__init__(inputs)
        self.spec = spec

    def _serialize(self) -> dict[str, Any]:
        raise NotImplementedError()

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        raise NotImplementedError()


class RowwiseChatOp(LLMOp):
    """A chat-shaped op: a message list, optional rowwise columns and a row
    template, shared by the text and vision chats."""

    validates_output: ClassVar[bool] = True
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
        """A row template groups a table's rows into one item; any other chat
        emits one value per row."""
        return RowShape.GROUPED if self.spec.rowwise_template else RowShape.PER_ROW

    def _add_column_producers(self, other_ops: dict[str, Op]) -> None:
        """Add each node column's producer op to the chat's inputs."""
        for table in self.spec.column_tables:
            for column in table:
                if not isinstance(column, NodeColumn):
                    continue
                producer = other_ops.get(column.node)
                if producer is not None and producer not in self.inputs:
                    self.inputs.append(producer)


@Op.registry.register("LLMChatOp")
class LLMChatOp(RowwiseChatOp):
    spec: LLMChatSpec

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
        if spec.rowwise_seed is not None:
            if rowwise_seed_op is None:
                raise ValueError(
                    f"{type(self).__name__} rowwise_seed requires the producing op"
                )
            if rowwise_seed_op.id != spec.rowwise_seed.node:
                raise ValueError(
                    f"{type(self).__name__} rowwise_seed names node"
                    f" '{spec.rowwise_seed.node}' but its producing op is"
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
            config=spec.config.to_dict(),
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

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        where = f"LLMChatOp '{data['_id']}'"
        spec = build_chat_spec(data, where)
        message = other_ops[data["messages"]]
        rowwise_messages_op: Op | None = None
        if spec.rowwise_messages is not None:
            row_node = data["rowwise_messages"]["node"]
            rowwise_messages_op = _built_before(other_ops, row_node, "rowwise_messages")
        seed_op: Op | None = None
        if spec.rowwise_seed is not None:
            if not spec.rowwise_seed.node.strip():
                raise ValueError(
                    "LLMChatOp rowwise_seed node must be a non-empty string"
                )
            seed_op = _built_before(other_ops, spec.rowwise_seed.node, "rowwise_seed")
        op = cls(message, spec, rowwise_messages_op, seed_op)
        op._add_column_producers(other_ops)
        return op


def _built_before(other_ops: dict[str, Op], op_id: str, role: str) -> Op:
    """The op a chat reads, from the ops the payload already built."""
    op = other_ops.get(op_id)
    if op is None:
        raise ValueError(
            f"LLMChatOp {role} references '{op_id}', which is not built before it; list"
            " it in the op's inputs"
        )
    return op


def llm_chat(
    messages: list[OpMessage] | Op,
    config: GenerationConfig | None = None,
    return_history: bool = False,
    structural_outputs: dict[str, Any] | list[dict[str, Any]] | None = None,
    aggregate_table: ColumnTable | None = None,
    rowwise_template: str | None = None,
    rowwise_columns: ColumnTable | None = None,
    rowwise_messages: RowwiseMessages | None = None,
    rowwise_messages_op: Op | None = None,
    system_messages: list[str] | None = None,
    cacheable: bool = False,
    condition: dict[str, str] | None = None,
    rowwise_seed: NodeRead | None = None,
    rowwise_seed_op: Op | None = None,
) -> LLMChatOp:
    """Build a chat op from its settings; the seed and column producers stay
    wiring arguments."""
    spec = LLMChatSpec(
        config=config or GenerationConfig.from_env(),
        cacheable=cacheable,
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


@Op.registry.register("LLMCompletionOp")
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
            "config": self.spec.config.to_dict(),
            "cacheable": self.spec.cacheable,
        }

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        where = f"LLMCompletionOp '{data['_id']}'"
        spec = build_completion_spec(data, where)
        return cls(other_ops[data["prompt"]], spec)


def _as_prompt_list(prompt: str | list[str]) -> list[str]:
    values = [prompt] if isinstance(prompt, str) else list(prompt)
    if not values or not all(isinstance(value, str) and value for value in values):
        raise ValueError("LLMCompletionOp prompt must contain non-empty strings")
    return values


def llm_completion(
    prompt: str | list[str] | Op,
    config: GenerationConfig | None = None,
    cacheable: bool = False,
) -> LLMCompletionOp:
    """Run rendered string prompts through raw local generation."""
    spec = LLMCompletionSpec(
        config=config or GenerationConfig.from_env(), cacheable=cacheable
    )
    return LLMCompletionOp(prompt, spec)


@Op.registry.register("LLMVisionOp")
class LLMVisionOp(RowwiseChatOp):
    """A chat that reads an image through its embedding."""

    validates_output: ClassVar[bool] = False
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
            config=spec.config.to_dict(),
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

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        where = f"LLMVisionOp '{data['_id']}'"
        spec = build_vision_spec(data, where)
        message = other_ops[data["messages"]]
        image_source_op = other_ops.get(spec.image_source)
        op = cls(message, spec, image_source_op)
        op._add_column_producers(other_ops)
        return op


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


@Op.registry.register("ImageGenerationOp")
class ImageGenerationOp(LLMOp):
    """Op for generating images from text content."""

    spec: ImageGenerationSpec

    @property
    def samples(self) -> bool:
        """Every generation is a fresh draw of the diffusion sampler."""
        return True

    def __init__(self, content: str | Op, spec: ImageGenerationSpec) -> None:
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
            config=self.spec.config.to_dict(),
            cacheable=self.spec.cacheable,
        )

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        where = f"ImageGenerationOp '{data['_id']}'"
        spec = build_image_generation_spec(data, where)
        return cls(other_ops[data["content"]], spec)


def image_generation(
    content: str | Op,
    config: GenerationConfig | None = None,
    cacheable: bool = False,
) -> ImageGenerationOp:
    """Build an image generation op from its settings."""
    spec = ImageGenerationSpec(
        config=config or GenerationConfig.from_env(), cacheable=cacheable
    )
    return ImageGenerationOp(content, spec)


__all__ = [
    "ImageGenerationSpec",
    "LLMChatOp",
    "LLMChatSpec",
    "LLMCompletionOp",
    "LLMCompletionSpec",
    "LLMOp",
    "LLMSpec",
    "LLMVisionOp",
    "LLMVisionSpec",
    "RowwiseMessages",
    "build_chat_spec",
    "build_completion_spec",
    "build_image_generation_spec",
    "build_vision_spec",
    "image_generation",
    "llm_chat",
    "llm_completion",
    "llm_vision",
]
