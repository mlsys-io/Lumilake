"""The wiring every op entry carries, shared by the entries and the op base."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator

CLOSED = ConfigDict(extra="forbid", populate_by_name=True)


class OpEntry(BaseModel):
    """The wiring every op entry carries: its ids, its inputs and its loop cap."""

    model_config = CLOSED

    id: StrictStr
    op: StrictStr
    inputs: list[StrictStr] = Field(default_factory=list)
    max_iter: StrictInt | None = None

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

    def payload(self) -> dict[str, Any]:
        """This entry as the JSON-shaped payload its op serializes to."""
        fields = {
            key: value
            for key, value in self.model_dump(exclude_none=True).items()
            if key not in {"id", "op", "inputs", "max_iter"}
        }
        fields["_id"] = self.id
        fields["_op"] = self.op
        fields["_inputs"] = self.inputs
        fields["_max_iter"] = self.max_iter
        return fields
