"""Validating one user-supplied op entry with its Pydantic model."""

from typing import Any

from pydantic import BaseModel, TypeAdapter, ValidationError
from pydantic_core import ErrorDetails


def _best_branch(errors: list[ErrorDetails]) -> list[ErrorDetails]:
    """The errors of the union branch that fits best, or all when not a union."""
    grouped: dict[str, list[ErrorDetails]] = {}
    for error in errors:
        if not error["loc"]:
            return errors
        grouped.setdefault(str(error["loc"][0]), []).append(error)
    if len(grouped) <= 1:
        return errors
    best = min(grouped.values(), key=len)
    return [{**error, "loc": error["loc"][1:] or error["loc"]} for error in best]


def _refusal(exc: ValidationError, where: str, names: dict[str, str] | None) -> str:
    """One validation's errors as a single message naming each field."""
    parts: list[str] = []
    for error in _best_branch(exc.errors()):
        message = error["msg"].removeprefix("Value error, ")
        field = ".".join(str(loc) for loc in error["loc"])
        field = names[field] if names is not None and field in names else field
        parts.append(f"{field}: {message}" if field else message)
    return f"{where}: {'; '.join(parts)}"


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
        raise ValueError(_refusal(exc, where, names)) from exc


def validate_union[SpecT](
    adapter: TypeAdapter[SpecT],
    fields: dict[str, Any],
    where: str,
    names: dict[str, str] | None = None,
) -> SpecT:
    """Validate one op entry against a union of models, naming the op and field."""
    try:
        return adapter.validate_python(fields)
    except ValidationError as exc:
        raise ValueError(_refusal(exc, where, names)) from exc
