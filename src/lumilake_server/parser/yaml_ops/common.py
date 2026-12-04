"""Shared types for the YAML op emitters, which fill in one entry's op-specific
fields and may queue implicit upstream ops."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from lumilake_server.common import GenerationConfig

_GENERATION_CONFIG_FIELDS: frozenset[str] = frozenset(
    f.name for f in fields(GenerationConfig)
)


class OpEntry(BaseModel):
    """One YAML op entry: its id, op, inputs, iteration cap and used functions,
    with the op's own fields held as validated extras."""

    model_config = ConfigDict(extra="allow")

    id: StrictStr
    op: StrictStr
    inputs: list[StrictStr] = Field(default_factory=list)
    max_iter: StrictInt | None = None
    uses: list[StrictStr] = Field(default_factory=list)
    code: str | None = None

    @field_validator("id", "op")
    @classmethod
    def _named(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip()

    @field_validator("inputs", "uses", mode="before")
    @classmethod
    def _none_as_empty(cls, value: Any) -> Any:
        return [] if value is None else value

    @model_validator(mode="after")
    def _uses_on_a_lambda(self) -> Self:
        if not self.uses:
            return self
        if self.op != "LambdaOp":
            raise ValueError("declares 'uses', which only a LambdaOp accepts")
        if self.code is not None and self.code.strip().startswith("lambda"):
            raise ValueError(
                "cannot combine 'uses' with lambda-expression code; write the function "
                "as a 'def'"
            )
        for name in self.uses:
            if self.uses.count(name) > 1:
                raise ValueError(f"names the function {name!r} more than once")
        return self

    @property
    def fields(self) -> dict[str, Any]:
        """Every key the user wrote beyond the entry's own, ``code`` included."""
        entry_fields = (self.model_extra or {}).copy()
        if self.code is not None:
            entry_fields["code"] = self.code
        return entry_fields

    @classmethod
    def from_entry(
        cls, id: str, op: str, inputs: list[str], fields: dict[str, Any]
    ) -> Self:
        """One entry the server itself queues, with its op fields as written."""
        return cls(
            id=id,
            op=op,
            inputs=inputs,
            **{
                key: value
                for key, value in fields.items()
                if key not in cls.model_fields
            },
        )


@dataclass
class EmitContext:
    entry: OpEntry
    user_id_to_internal: Mapping[str, str]
    scope: str
    graph_ops: dict[str, dict[str, Any]]


Emitter = Callable[[dict[str, Any], EmitContext], None]


@dataclass(frozen=True)
class OpEmitter:
    prefix: str
    emit: Emitter


def validate_op_config(
    config_cls: type[Any], config: dict[str, Any], entry_id: str, op_kind: str
) -> None:
    """Run the op's own config validation here, where the user-facing op id is
    known: the op constructor raises the same errors without an id."""
    known = (
        set(config_cls.model_fields)
        if issubclass(config_cls, BaseModel)
        else {f.name for f in fields(config_cls)}
    )
    unknown = set(config) - known
    if unknown:
        raise ValueError(
            f"{op_kind} '{entry_id}' config has unknown fields: {sorted(unknown)}"
        )
    try:
        config_cls(**config)
    except ValueError as exc:
        detail = str(exc).removeprefix(f"{op_kind} ")
        raise ValueError(f"{op_kind} '{entry_id}' {detail}") from exc


def build_generation_config(
    config: dict[str, Any], entry_id: str, op_kind: str = "LLMChatOp"
) -> dict[str, Any]:
    unknown = set(config) - _GENERATION_CONFIG_FIELDS
    if unknown:
        raise ValueError(
            f"{op_kind} '{entry_id}' config has unknown fields: {sorted(unknown)}. "
            "Use 'extra_sampling_params' for keys not on GenerationConfig."
        )
    return dict(config)
