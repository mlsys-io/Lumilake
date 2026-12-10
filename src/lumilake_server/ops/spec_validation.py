"""Validating one user-supplied op entry with its Pydantic model."""

from typing import Any

from pydantic import BaseModel, ValidationError

from lumilake_server.data_specs import SEED_FORM_TAGS


def describe_errors(
    exc: ValidationError,
    names: dict[str, str] | None = None,
) -> str:
    """Each validation error as ``field: message``; ``names`` renames a field."""
    parts: list[str] = []
    for error in exc.errors():
        message = error["msg"].removeprefix("Value error, ")
        loc = [str(part) for part in error["loc"] if str(part) not in SEED_FORM_TAGS]
        field = ".".join(loc)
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


def entry_where(raw: Any, index: int) -> str:
    """Name an op entry by the id it wrote, or by its index before."""
    user_id = raw.get("id") if isinstance(raw, dict) else None
    if isinstance(user_id, str) and user_id.strip():
        return f"op '{user_id.strip()}'"
    return f"op entry at index {index}"
