from enum import StrEnum
from typing import Annotated, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, field_validator


class LocationType(StrEnum):
    """The store an output location names."""

    DB = "db"
    S3 = "s3"


class _Location(BaseModel):
    """A location whose ``type`` pins the one member it can carry."""

    model_config = ConfigDict(extra="forbid")

    _discriminator: ClassVar[LocationType | None] = None

    type: LocationType

    @field_validator("type")
    @classmethod
    def _pin_discriminator(cls, value: LocationType) -> LocationType:
        expected = cls._discriminator
        if expected is not None and value is not expected:
            raise ValueError(f"expected {expected.value!r}, got {value.value!r}")
        return value


class DBLocation(_Location):
    _discriminator: ClassVar[LocationType | None] = LocationType.DB

    type: LocationType = Field(
        default=LocationType.DB,
        description="Location type. Always `db` for database table/column targets.",
    )
    table: str = Field(description="Table name (optionally schema-qualified).")
    column: str = Field(description="Column name.")


class S3Location(_Location):
    _discriminator: ClassVar[LocationType | None] = LocationType.S3

    type: LocationType = Field(
        default=LocationType.S3,
        description="Location type. Always `s3` for object storage prefixes.",
    )
    prefix: str = Field(
        description=(
            "S3 object key prefix used as a logical key prefix in lumid-data-app's "
            "store. Use a trailing slash to denote a folder prefix."
        )
    )


def _location_kind(value: dict[str, Any] | _Location) -> Any:
    """The ``type`` a location names, so the union picks one member.

    Pydantic reads the tag from the raw payload, and from a model instance when
    a caller passes one.
    """
    return value["type"] if isinstance(value, dict) else value.type


IOLocation = Annotated[
    Annotated[DBLocation, Tag(LocationType.DB)]
    | Annotated[S3Location, Tag(LocationType.S3)],
    Discriminator(_location_kind),
]
