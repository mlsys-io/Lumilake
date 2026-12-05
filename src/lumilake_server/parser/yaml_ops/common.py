"""Shared types for the YAML op emitters, which fill in one entry's op-specific
fields and may queue implicit upstream ops."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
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

from lumilake_server.common import ApiConfig, GenerationConfig
from lumilake_server.ops.spec_validation import validate_fields
from lumilake_server.parser import keyed_seed
from lumilake_server.parser.repeat import CopyIdentity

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


@dataclass
class EmitContext:
    entry: OpEntry
    user_id_to_internal: Mapping[str, str]
    scope: str
    graph_ops: dict[str, dict[str, Any]]
    job_seed: int = 0
    round_number: int | None = None
    template_ids: dict[str, str] = field(default_factory=dict)
    copies: dict[str, CopyIdentity] = field(default_factory=dict)

    def template_id(self, op_id: str) -> str:
        """The id a template body wrote for ``op_id``, or ``op_id`` itself."""
        return self.template_ids[op_id] if op_id in self.template_ids else op_id

    def copy_of(self, op_id: str) -> CopyIdentity | None:
        """The repeat copy ``op_id`` is, or None when it is no copy."""
        return self.copies[op_id] if op_id in self.copies else None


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
    api = config.get("api")
    if api is not None:
        validate_fields(ApiConfig, api, f"{op_kind} '{entry_id}' config.api")
    return dict(config)


def seed_input_id(op_id: str, node_ref: str, ctx: EmitContext, op_kind: str) -> str:
    """The internal id of a node a keyed seed reads, checked to be an input."""
    if node_ref not in ctx.user_id_to_internal:
        raise ValueError(f"{op_kind} '{op_id}' seed references unknown id '{node_ref}'")
    node_id = ctx.user_id_to_internal[node_ref]
    producer = ctx.graph_ops.get(node_id)
    is_workflow_input = producer is not None and producer.get("_op") == "InputOp"
    if node_ref not in ctx.entry.inputs and not is_workflow_input:
        raise ValueError(
            f"{op_kind} '{op_id}' seed reads '{node_ref}', which is not listed in the"
            " op's inputs; add it there so the seed's producer is built before it"
        )
    return node_id


def emit_keyed_seed(
    op_dict: dict[str, Any],
    ctx: EmitContext,
    seed: keyed_seed.KeySeed,
    field: str,
    op_kind: str,
) -> None:
    """Queue a row function over the key column and bind the op to it."""
    entry = ctx.entry
    target = keyed_seed.key_target(
        entry.id,
        seed,
        op_kind,
        entry.fields.get("rowwise_template"),
        entry.fields.get("config", {}),
    )
    node_id = seed_input_id(entry.id, target.node, ctx, op_kind)
    template_id = ctx.template_id(entry.id)
    round_number = ctx.round_number
    copy = ctx.copy_of(entry.id)
    if copy is not None:
        if round_number is None:
            template_id, round_number = copy.body_id, copy.iteration
        else:
            repeat_id = ctx.template_id(copy.repeat_id)
            template_id = f"{repeat_id}.{copy.iteration}.{copy.body_id}"
    if target.samples > 1:
        seed_dict = keyed_seed.rewire_sample_fan_out(
            op_dict,
            keyed_seed.FanOut(
                op_id=entry.id,
                op_kind=op_kind,
                key_node=node_id,
                key_path=target.path,
                samples=target.samples,
                job_seed=ctx.job_seed,
                round_number=round_number,
                template_id=template_id,
                scope=ctx.scope,
                pairing=target.pairing,
            ),
            field,
        )
        op_dict.setdefault("__implicit_ops__", []).append(seed_dict)
        return
    seed_dict = keyed_seed.seed_op(
        entry.id,
        node_id,
        target.path,
        ctx.job_seed,
        round_number,
        op_kind,
        template_id=template_id,
        scope=ctx.scope,
        pairing=target.pairing,
    )
    op_dict.setdefault("__implicit_ops__", []).append(seed_dict)
    op_dict[field] = {"node": seed_dict["_id"], "path": "items.output"}
    if seed_dict["_id"] not in op_dict["_inputs"]:
        op_dict["_inputs"].append(seed_dict["_id"])
