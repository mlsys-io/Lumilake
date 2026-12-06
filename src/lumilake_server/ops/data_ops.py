from collections.abc import Sequence
from typing import Any, Self, cast

from pydantic import BaseModel, ConfigDict, Field, StrictStr

from lumilake_server.data_specs import Message
from lumilake_server.ops.ops import Op
from lumilake_server.ops.spec_validation import validate_fields
from lumilake_server.utils.retrieval_spec import RetrievalSpec
from lumilake_server.utils.utils import check_and_cast_list


class DataSpec(BaseModel):
    """A literal row list an op emits as input."""

    # A serialized payload also carries the parser's wiring keys (_id, _op, _inputs
    # and the rest), which the op resolves itself.
    model_config = ConfigDict(extra="ignore")

    data: list[StrictStr]


class MessageEntry(BaseModel):
    """One serialized chat message: its role and literal content, or the input
    that supplies the content."""

    # A serialized payload also carries the parser's wiring keys (_id, _op, _inputs
    # and the rest), which the op resolves itself.
    model_config = ConfigDict(extra="ignore")

    role: StrictStr
    content: StrictStr


class MessageSpec(BaseModel):
    """A chat op's message list, in order."""

    # A serialized payload also carries the parser's wiring keys (_id, _op, _inputs
    # and the rest), which the op resolves itself.
    model_config = ConfigDict(extra="ignore")

    messages: list[MessageEntry] = Field(default_factory=list)


class InputSpec(BaseModel):
    """A workflow input placeholder by name."""

    # A serialized payload also carries the parser's wiring keys (_id, _op, _inputs
    # and the rest), which the op resolves itself.
    model_config = ConfigDict(extra="ignore")

    name: StrictStr


class OutputSpec(BaseModel):
    """A workflow output: its name and the result path it reads."""

    # A serialized payload also carries the parser's wiring keys (_id, _op, _inputs
    # and the rest), which the op resolves itself.
    model_config = ConfigDict(extra="ignore")

    name: StrictStr
    path: StrictStr | None = None


def build_data_spec(fields: dict[str, Any], where: str) -> DataSpec:
    """Validate one `DataOp` entry, naming the op and field in the error."""
    return validate_fields(DataSpec, fields, where)


def build_message_spec(fields: dict[str, Any], where: str) -> MessageSpec:
    """Validate one `MessageOp` entry, naming the op and field in the error."""
    return validate_fields(MessageSpec, fields, where)


def build_input_spec(fields: dict[str, Any], where: str) -> InputSpec:
    """Validate one `InputOp` entry, naming the op and field in the error."""
    return validate_fields(InputSpec, fields, where)


def build_output_spec(fields: dict[str, Any], where: str) -> OutputSpec:
    """Validate one `OutputOp` entry, naming the op and field in the error."""
    return validate_fields(OutputSpec, fields, where)


class OpMessage:
    role: str
    content: str | Op

    def __init__(self, role: str, content: str | list[str] | Op) -> None:
        self.role = role
        self.content = DataOp(content) if isinstance(content, list) else content

    def content_or_id(self) -> str:
        return self.content.id if isinstance(self.content, Op) else self.content


@Op.registry.register("DataOp")
class DataOp(Op):
    spec: DataSpec

    def __init__(self, spec: DataSpec | list[str]) -> None:
        super().__init__()
        self.spec = spec if isinstance(spec, DataSpec) else DataSpec(data=spec)

    def _serialize(self) -> dict[str, Any]:
        return dict(data=self.spec.data)

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        return cls(build_data_spec(data, f"DataOp '{data['_id']}'"))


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
        spec = RetrievalSpec.load(
            data["data_spec"], f"DataRetrievalOp '{data['_id']}' data_spec"
        )
        return cls(spec, inputs)


@Op.registry.register("MessageOp")
class MessageOp(Op):
    spec: MessageSpec

    def __init__(self, messages: list[OpMessage]) -> None:
        inputs: list[Op] = []
        message_refs: list[int | str] = []
        for msg in messages:
            if isinstance(msg.content, str):
                message_refs.append(msg.content)
            else:
                try:
                    i = inputs.index(msg.content)
                    message_refs.append(i)
                except ValueError:
                    message_refs.append(len(inputs))
                    inputs.append(msg.content)
        super().__init__(inputs)
        self.spec = MessageSpec(
            messages=[
                MessageEntry(role=msg.role, content=str(msg.content))
                for msg in messages
                if isinstance(msg.content, str)
            ]
        )
        self._message_refs = message_refs
        self._roles = [msg.role for msg in messages]

    @property
    def messages(self) -> list[OpMessage]:
        return [
            OpMessage(
                role=role, content=self.inputs[ref] if isinstance(ref, int) else ref
            )
            for role, ref in zip(self._roles, self._message_refs)
        ]

    @property
    def roles(self) -> list[str]:
        return self._roles

    @property
    def message_refs(self) -> list[int | str]:
        return self._message_refs

    def _serialize(self) -> dict[str, Any]:
        return dict(
            messages=[
                {"role": message.role, "content": message.content_or_id()}
                for message in self.messages
            ]
        )

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        def get_content(content_or_id: str) -> str | Op:
            if content_or_id in other_ops:
                return other_ops[content_or_id]
            return content_or_id

        messages = [
            OpMessage(role=message["role"], content=get_content(message["content"]))
            for message in data["messages"]
        ]
        return cls(messages)


def message_data(data: Sequence[Message | OpMessage]) -> MessageOp:
    return MessageOp(
        [
            (
                msg
                if isinstance(msg, OpMessage)
                else OpMessage(role="user", content=msg.content)
            )
            for msg in data
        ]
    )


@Op.registry.register("InputOp")
class InputOp(Op):
    spec: InputSpec

    def __init__(self, spec: InputSpec | str) -> None:
        super().__init__()
        self.spec = spec if isinstance(spec, InputSpec) else InputSpec(name=spec)

    def _serialize(self) -> dict[str, Any]:
        return dict(name=self.spec.name)

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        return cls(build_input_spec(data, f"InputOp '{data['_id']}'"))


def input_placeholder(name: str) -> InputOp:
    return InputOp(name)


@Op.registry.register("OutputOp")
class OutputOp(Op):
    spec: OutputSpec

    def __init__(
        self,
        name: str,
        output: list[str] | Op,
        path: str | None = None,
    ) -> None:
        inp = output if isinstance(output, Op) else DataOp(output)
        super().__init__([inp])
        self.spec = OutputSpec(name=name, path=path)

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
        spec = build_output_spec(data, f"OutputOp '{data['_id']}'")
        input_ids = data["_inputs"]
        if len(input_ids) != 1:
            raise ValueError("OutputOp must have exactly one input")
        op = cls(spec.name, other_ops[input_ids[0]], path=spec.path)
        return op


def as_output(name: str, output: list[str] | Op, path: str | None = None) -> OutputOp:
    return OutputOp(name, output, path=path)


def data(
    data: str | list[str] | list[Message | OpMessage],
) -> DataOp | MessageOp:
    if isinstance(data, str):
        return DataOp([data])
    if len(data) == 0:
        return DataOp(cast(list, data))
    if isinstance(data[0], str):
        return DataOp(check_and_cast_list(str, data))
    return message_data(cast(list[Message | OpMessage], data))
