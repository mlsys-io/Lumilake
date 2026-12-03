from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag


class LocationType(StrEnum):
    """The store an output location names."""

    DB = "db"
    S3 = "s3"


class DBLocation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: LocationType = Field(
        description="Location type. Always `db` for database table/column targets."
    )
    table: str = Field(description="Table name (optionally schema-qualified).")
    column: str = Field(description="Column name.")


class S3Location(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: LocationType = Field(
        description="Location type. Always `s3` for object storage prefixes."
    )
    prefix: str = Field(
        description=(
            "S3 object key prefix used as a logical key prefix in lumid-data-app's "
            "store. Use a trailing slash to denote a folder prefix."
        )
    )


def _location_kind(value: Any) -> Any:
    """The tag a location's ``type`` names, so the union picks one member."""
    if isinstance(value, dict):
        return value.get("type")
    return getattr(value, "type", None)


IOLocation = Annotated[
    Annotated[DBLocation, Tag(LocationType.DB)]
    | Annotated[S3Location, Tag(LocationType.S3)],
    Discriminator(_location_kind),
]
