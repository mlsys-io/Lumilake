"""The envelope every JSON route answers with."""

from pydantic import BaseModel, Field


class OkResponse[DataT](BaseModel):
    """A successful answer: the ``ok`` flag and one typed payload."""

    ok: bool = Field(description="Whether the request succeeded.")
    data: DataT = Field(description="Response payload.")
