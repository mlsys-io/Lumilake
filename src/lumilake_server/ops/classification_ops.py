from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from lumilake_server.ops.data_ops import DataOp, DataSpec
from lumilake_server.ops.ops import Op
from lumilake_server.ops.spec_validation import validate_fields


class ClassificationBackend(StrEnum):
    """The executor a classification task runs on."""

    VLLM = "vllm"
    TRANSFORMERS = "transformers"


class ClassificationConfig(BaseModel):
    """Model and backend settings for a FlowMesh classification task."""

    model_config = ConfigDict(frozen=True)

    model: str
    backend: ClassificationBackend = ClassificationBackend.VLLM
    vllm: dict[str, Any] = Field(default_factory=dict)

    @field_validator("model")
    @classmethod
    def _model_named(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("ClassificationOp config.model must be a non-empty string")
        return value

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend,
            "vllm": self.vllm.copy(),
        }


class ClassificationPair(BaseModel):
    """One cross-encoder query/candidate pair."""

    model_config = ConfigDict(frozen=True)

    query: str
    candidate: str

    @field_validator("query", "candidate")
    @classmethod
    def _non_empty(cls, value: str, info: ValidationInfo) -> str:
        if not value.strip():
            raise ValueError(
                f"ClassificationOp {info.field_name} must be a non-empty string"
            )
        return value


class ClassificationSpec(BaseModel):
    """One ``ClassificationOp`` entry's declared settings: the model and
    backend it runs on."""

    model_config = ConfigDict(extra="ignore")

    config: ClassificationConfig


def build_classification_spec(fields: dict[str, Any], where: str) -> ClassificationSpec:
    """Validate one `ClassificationOp` entry, naming the op and field."""
    return validate_fields(ClassificationSpec, fields, where)


def _as_values(value: str | list[str], name: str) -> list[str]:
    values = [value] if isinstance(value, str) else value
    if not values or not all(isinstance(item, str) and item.strip() for item in values):
        raise ValueError(f"ClassificationOp requires non-empty {name} input")
    return values


def literal_pairs(
    query: list[str], candidates: list[str], *, op_id: str | None = None
) -> list[ClassificationPair]:
    """Validate and broadcast literal query and candidate lists. ``op_id``
    names the op in the error once it has one; construction has no id yet."""
    if len(query) == 1:
        queries = query * len(candidates)
    elif len(query) == len(candidates):
        queries = query
    else:
        where = "ClassificationOp" if op_id is None else f"ClassificationOp '{op_id}'"
        raise ValueError(f"{where} query and candidates must have equal lengths")
    return [
        ClassificationPair(query=query_value, candidate=candidate)
        for query_value, candidate in zip(queries, candidates)
    ]


@Op.registry.register("ClassificationOp")
class ClassificationOp(Op):
    """Classify query/candidate pairs with a FlowMesh classification task.

    The classification task returns the classifier's output for each pair, the
    cross-encoder label probability unless ``config.vllm.apply_sigmoid`` is
    disabled."""

    spec: ClassificationSpec

    def __init__(
        self,
        query: str | list[str] | Op,
        candidates: str | list[str] | Op,
        spec: ClassificationSpec,
    ) -> None:
        self.spec = spec
        query_op = (
            query
            if isinstance(query, Op)
            else DataOp(DataSpec(data=_as_values(query, "query")))
        )
        candidates_op = (
            candidates
            if isinstance(candidates, Op)
            else DataOp(DataSpec(data=_as_values(candidates, "candidate")))
        )
        if isinstance(query_op, DataOp) and isinstance(candidates_op, DataOp):
            literal_pairs(query_op.spec.data, candidates_op.spec.data)
        super().__init__([query_op, candidates_op])

    @property
    def query(self) -> Op:
        return self.inputs[0]

    @property
    def candidates(self) -> Op:
        return self.inputs[1]

    result_path = "items"

    @property
    def row_source(self) -> Op:
        return self.candidates

    def _serialize(self) -> dict[str, Any]:
        return {
            "query": self.query.id,
            "candidates": self.candidates.id,
            "config": self.spec.config.to_dict(),
        }

    @classmethod
    def _from_json(cls, data: dict[str, Any], other_ops: dict[str, Op]) -> Self:
        spec = build_classification_spec(data, f"ClassificationOp '{data['_id']}'")
        return cls(other_ops[data["query"]], other_ops[data["candidates"]], spec)


def classify(
    query: str | list[str] | Op,
    candidates: str | list[str] | Op,
    config: ClassificationConfig,
) -> ClassificationOp:
    """Classify query/candidate pairs with a FlowMesh classification task."""
    return ClassificationOp(query, candidates, ClassificationSpec(config=config))
