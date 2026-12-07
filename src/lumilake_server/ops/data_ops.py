from collections.abc import Sequence
from typing import Any, Self, cast

from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator

from lumilake_server.data_specs import Message
from lumilake_server.ops.ops import Op
from lumilake_server.ops.spec_validation import validate_fields
from lumilake_server.utils.retrieval_key import retrieval_key_problem
from lumilake_server.utils.retrieval_spec import RetrievalSpec
from lumilake_server.utils.utils import check_and_cast_list


class DataSpec(BaseModel):
    """A literal row list an op emits as input."""

    # The parser's wiring keys ride along in the payload.
    model_config = ConfigDict(extra="ignore")

    data: list[StrictStr]


class MessageEntry(BaseModel):
    """One message: a role with literal text or the index of its input op."""

    model_config = ConfigDict(extra="forbid")

    role: StrictStr
    text: StrictStr | None = None
    input: int | None = None

    @model_validator(mode="after")
    def _one_content_source(self) -> Self:
        if (self.text is None) == (self.input is None):
            raise ValueError("needs exactly one of text or input")
        return self

    def content(self, inputs: list[Op]) -> str | Op:
        """This message's literal text, or the input its index names."""
        if isinstance(self.input, int):
            return inputs[self.input]
        if self.text is None:
            raise ValueError("message entry declares no content")
        return self.text


class MessagePayload(BaseModel):
    """One serialized message: its role and its literal text or input op id."""

    model_config = ConfigDict(extra="ignore")

    role: str
    content: str


class MessagePayloadList(BaseModel):
    """A MessageOp payload's serialized message list."""

    model_config = ConfigDict(extra="ignore")

    messages: list[MessagePayload]


class MessageSpec(BaseModel):
    """A chat op's message list, in order."""

    messages: list[MessageEntry] = Field(default_factory=list)


class InputSpec(BaseModel):
    """A workflow input placeholder by name."""

    # The parser's wiring keys ride along in the payload.
    model_config = ConfigDict(extra="ignore")

    name: StrictStr


class OutputSpec(BaseModel):
    """A workflow output: its name and the result path it reads."""

    # The parser's wiring keys ride along in the payload.
    model_config = ConfigDict(extra="ignore")

    name: StrictStr
    path: StrictStr | None = None


class OpMessage:
    role: str
    content: str | Op

    def __init__(self, role: str, content: str | list[str] | Op) -> None:
        self.role = role
        self.content = (
            DataOp(DataSpec(data=content)) if isinstance(content, list) else content
        )

    def content_or_id(self) -> str:
        return self.content.id if isinstance(self.content, Op) else self.content


@Op.registry.register("DataOp")
class DataOp(Op):
    spec: DataSpec

    def __init__(self, spec: DataSpec) -> None:
        super().__init__()
        self.spec = spec

    def _serialize(self) -> dict[str, Any]:
        return dict(data=self.spec.data)

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        return cls(validate_fields(DataSpec, data, f"DataOp '{data['_id']}'"))


@Op.registry.register("DataRetrievalOp")
class DataRetrievalOp(Op):
    spec: RetrievalSpec

    def __init__(self, spec: RetrievalSpec, inputs: list[Op] | None = None) -> None:
        super().__init__(inputs or [])
        self.spec = spec

    @property
    def profilable(self) -> bool:
        return self.spec.mode in {"sql", "s3"}

    def _serialize(self) -> dict[str, Any]:
        return {"data_spec": self.spec.model_dump(exclude_none=True)}

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        inputs = [other_ops[op_id] for op_id in data.get("_inputs", [])]
        problem = retrieval_key_problem(data["data_spec"])
        if problem is not None:
            raise ValueError(f"DataRetrievalOp '{data['_id']}' {problem}")
        spec = RetrievalSpec.load(
            data["data_spec"], f"DataRetrievalOp '{data['_id']}' data_spec"
        )
        return cls(spec, inputs)


@Op.registry.register("MessageOp")
class MessageOp(Op):
    spec: MessageSpec

    def __init__(self, spec: MessageSpec, inputs: list[Op] | None = None) -> None:
        super().__init__(inputs or [])
        self.spec = spec

    def resolved(self) -> list[OpMessage]:
        """The messages as values, each input index resolved to its input op."""
        return [
            OpMessage(role=entry.role, content=entry.content(self.inputs))
            for entry in self.spec.messages
        ]

    def _serialize(self) -> dict[str, Any]:
        return {
            "messages": [
                {
                    "role": message.role,
                    "content": message.content_or_id(),
                }
                for message in self.resolved()
            ]
        }

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        where = f"MessageOp '{data['_id']}'"
        payload = validate_fields(MessagePayloadList, data, where)
        entries: list[MessageEntry] = []
        inputs: list[Op] = []
        for message in payload.messages:
            source = other_ops.get(message.content)
            if source is None:
                entries.append(MessageEntry(role=message.role, text=message.content))
                continue
            try:
                index = inputs.index(source)
            except ValueError:
                index = len(inputs)
                inputs.append(source)
            entries.append(MessageEntry(role=message.role, input=index))
        return cls(MessageSpec(messages=entries), inputs)


def message_data(data: Sequence[Message | OpMessage]) -> MessageOp:
    entries: list[MessageEntry] = []
    inputs: list[Op] = []
    for msg in data:
        role = msg.role if isinstance(msg, OpMessage) else "user"
        content = msg.content
        if isinstance(content, Op):
            try:
                index = inputs.index(content)
            except ValueError:
                index = len(inputs)
                inputs.append(content)
            entries.append(MessageEntry(role=role, input=index))
        else:
            entries.append(MessageEntry(role=role, text=content))
    return MessageOp(MessageSpec(messages=entries), inputs)


@Op.registry.register("InputOp")
class InputOp(Op):
    spec: InputSpec

    def __init__(self, spec: InputSpec) -> None:
        super().__init__()
        self.spec = spec

    def _serialize(self) -> dict[str, Any]:
        return dict(name=self.spec.name)

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        return cls(validate_fields(InputSpec, data, f"InputOp '{data['_id']}'"))


def input_placeholder(name: str) -> InputOp:
    return InputOp(InputSpec(name=name))


@Op.registry.register("OutputOp")
class OutputOp(Op):
    spec: OutputSpec

    def __init__(self, spec: OutputSpec, output: list[str] | Op) -> None:
        inp = output if isinstance(output, Op) else DataOp(DataSpec(data=output))
        super().__init__([inp])
        self.spec = spec

    @property
    def op(self) -> Op:
        return self.inputs[0]

    def _serialize(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"name": self.spec.name}
        if self.spec.path is not None:
            payload["path"] = self.spec.path
        return payload

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        spec = validate_fields(OutputSpec, data, f"OutputOp '{data['_id']}'")
        input_ids = data["_inputs"]
        if len(input_ids) != 1:
            raise ValueError("OutputOp must have exactly one input")
        return cls(spec, other_ops[input_ids[0]])


def as_output(name: str, output: list[str] | Op, path: str | None = None) -> OutputOp:
    return OutputOp(OutputSpec(name=name, path=path), output)


def data(
    data: str | list[str] | list[Message | OpMessage],
) -> DataOp | MessageOp:
    if isinstance(data, str):
        return DataOp(DataSpec(data=[data]))
    if len(data) == 0:
        return DataOp(DataSpec(data=cast(list, data)))
    if isinstance(data[0], str):
        return DataOp(DataSpec(data=check_and_cast_list(str, data)))
    return message_data(cast(list[Message | OpMessage], data))
