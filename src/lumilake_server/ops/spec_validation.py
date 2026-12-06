"""Validating one user-supplied op entry with its Pydantic model."""

from typing import Any

from pydantic import BaseModel, ValidationError


def describe_errors(
    exc: ValidationError,
    names: dict[str, str] | None = None,
    prefix: str = "",
) -> str:
    """Each validation error as ``field: message``, joined; ``names`` renames
    a field in the message."""
    parts: list[str] = []
    for error in exc.errors():
        message = error["msg"].removeprefix("Value error, ")
        if prefix and message.startswith(prefix):
            message = message[len(prefix) :]
        field = ".".join(str(loc) for loc in error["loc"])
        field = names[field] if names is not None and field in names else field
        parts.append(f"{field}: {message}" if field else message)
    return "; ".join(parts)


def validate_fields[SpecT: BaseModel](
    model: type[SpecT],
    fields: dict[str, Any],
    where: str,
    names: dict[str, str] | None = None,
) -> SpecT:
    """Validate one op entry, naming the op and field in the parser's error."""
    try:
        return model.model_validate(fields)
    except ValidationError as exc:
        raise ValueError(f"{where}: {describe_errors(exc, names)}") from exc
