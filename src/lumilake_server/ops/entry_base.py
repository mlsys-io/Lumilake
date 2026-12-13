"""The wiring every op entry carries, shared by the entries and the op base."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator

from lumilake_server.ops.ops import RecordKey, record_key

CLOSED = ConfigDict(extra="forbid", populate_by_name=True)


class OpEntry(BaseModel):
    """The wiring every op entry carries: its ids, its inputs and its loop cap."""

    model_config = CLOSED

    id: StrictStr
    op: StrictStr
    inputs: list[StrictStr] = Field(default_factory=list)
    max_iter: StrictInt | None = None
    declared_id: StrictStr | None = None
    """The id the workflow declared for this op, surviving its internal id."""
    key: RecordKey | None = None
    """A declared record key: the node carrying row keys and the path into it."""

    @field_validator("key", mode="before")
    @classmethod
    def _key_named(cls, value: Any) -> Any:
        """A declared key names its node; an invalid one raises naming the field."""
        return value if value is None else record_key(value, "")

    @field_validator("id", "op")
    @classmethod
    def _named(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value.strip()

    @field_validator("inputs", mode="before")
    @classmethod
    def _none_as_empty(cls, value: Any) -> Any:
        return [] if value is None else value
