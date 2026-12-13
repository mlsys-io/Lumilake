"""The record-store flags a workflow sets at its top level."""

from enum import StrEnum
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    model_validator,
)
from pydantic_core import PydanticCustomError


class DecisionState(StrEnum):
    """Whether the store answered a record, or the reason it ran."""

    HIT = "hit"
    MISS = "miss"


class RecordFlags(BaseModel):
    """Whether a workflow stores its records and whether it reuses stored ones."""

    model_config = ConfigDict(extra="ignore")

    store: StrictBool = False
    """Whether the workflow writes its records to the per-record store."""
    reuse: StrictBool = False
    """Whether the workflow keeps the records an earlier storing run computed."""

    @model_validator(mode="after")
    def _reuse_needs_store(self) -> Self:
        if self.reuse and not self.store:
            raise PydanticCustomError(
                "reuse_needs_store", "'reuse' requires 'store: true'"
            )
        return self


class RecordOutcome(BaseModel):
    """One record's decision: served by the store, or the reason it ran."""

    model_config = ConfigDict(extra="forbid")

    record: str | None = None
    """The record key; ``None`` for an op whose rows carry no logical key."""
    decision: DecisionState
    reason: str | None = None


class OpDecision(BaseModel):
    """One op's reported decision, without the internal planned node."""

    model_config = ConfigDict(extra="forbid")

    op: str
    decision: DecisionState
    reason: str | None = None
    records: int = 0
    outcomes: list[RecordOutcome] = Field(default_factory=list)
    """One row per record, each served or missed on its own, so a revision that
    touched one key names that key."""


class StoreRefusal(BaseModel):
    """Why a job's record write was refused, so the job's results stand but the
    store and its lineage hold nothing for it."""

    model_config = ConfigDict(extra="forbid")

    op: str
    """The op whose records clashed."""
    record: str
    """The record key the clash named."""
    round: int
    """The round both records sat at."""
    reason: str
    """The refusal's own text, naming the op, the key and the round."""
