"""The two shapes a user-supplied seed takes: a column, or a per-row key."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, StrictStr


class Pairing(StrEnum):
    """Whether rows of one key share a seed or the key form refuses the repeat."""

    UNIQUE = "unique"
    SHARED = "shared"


class SeedKey(BaseModel):
    """The column a key form reads each row's key from."""

    model_config = ConfigDict(extra="forbid")

    node: StrictStr
    path: StrictStr


class ColumnSeed(BaseModel):
    """A seed read from a column at ``path``, an empty path taking its value."""

    model_config = ConfigDict(extra="ignore")

    node: StrictStr
    path: StrictStr = ""


class KeySeed(BaseModel):
    """A seed derived from each row's key, shared or one per key."""

    model_config = ConfigDict(extra="forbid")

    key: SeedKey
    pairing: Pairing = Pairing.UNIQUE
