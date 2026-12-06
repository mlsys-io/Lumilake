"""Validating one user-supplied op entry with its Pydantic model."""

from typing import Any

from pydantic import BaseModel, ConfigDict, StrictStr, TypeAdapter, ValidationError
from pydantic_core import ErrorDetails


class OpEntryHead(BaseModel):
    """The fields every user op entry shares, read before its op's own model."""

    model_config = ConfigDict(extra="ignore")

    id: StrictStr | None = None
    op: StrictStr | None = None


def read_entry_head(entry: Any, where: str = "op entry") -> OpEntryHead | None:
    """One op entry's shared fields, or None when the entry is not a mapping."""
    if not isinstance(entry, dict):
        return None
    return validate_fields(OpEntryHead, entry, where)


def _format(errors: list[ErrorDetails], names: dict[str, str] | None) -> str:
    """Errors as one message, each naming its field."""
    parts: list[str] = []
    for error in errors:
        message = error["msg"].removeprefix("Value error, ")
        field = ".".join(str(loc) for loc in error["loc"])
        field = names[field] if names is not None and field in names else field
        parts.append(f"{field}: {message}" if field else message)
    return "; ".join(parts)


def _best_branch(errors: list[ErrorDetails]) -> list[ErrorDetails]:
    """The one union branch that fits best, as errors rooted at the user's field.

    A ``TypeAdapter`` union puts the branch class in ``loc[0]``; the branch with
    the fewest errors is the one the input meant, so only its errors are kept,
    with the class dropped so each names the field the user wrote. Errors
    without a branch tag stay as they are.
    """
    grouped: dict[str, list[ErrorDetails]] = {}
    for error in errors:
        if not error["loc"]:
            return errors
        grouped.setdefault(str(error["loc"][0]), []).append(error)
    if len(grouped) <= 1:
        return errors
    best = min(grouped.values(), key=len)
    return [{**error, "loc": error["loc"][1:]} for error in best]


def validate_fields[SpecT: BaseModel](
    model: type[SpecT],
    fields: dict[str, Any],
    where: str,
    names: dict[str, str] | None = None,
) -> SpecT:
    """Validate one op entry, naming the op and field in the error."""
    try:
        return model.model_validate(fields)
    except ValidationError as exc:
        raise ValueError(f"{where}: {_format(exc.errors(), names)}") from exc


def validate_union[SpecT](
    adapter: TypeAdapter[SpecT],
    fields: Any,
    where: str,
    names: dict[str, str] | None = None,
) -> SpecT:
    """Validate one op entry against a union of models, naming the op and field."""
    if not isinstance(fields, dict):
        raise ValueError(f"{where}: Input should be a valid dictionary")
    try:
        return adapter.validate_python(fields)
    except ValidationError as exc:
        raise ValueError(
            f"{where}: {_format(_best_branch(exc.errors()), names)}"
        ) from exc
