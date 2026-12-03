"""Validating one user-supplied op entry with its Pydantic model."""

from typing import Any

from pydantic import BaseModel, ConfigDict, StrictStr, ValidationError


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
        parts: list[str] = []
        for error in exc.errors():
            message = error["msg"].removeprefix("Value error, ")
            field = ".".join(str(loc) for loc in error["loc"])
            field = names[field] if names is not None and field in names else field
            parts.append(f"{field}: {message}" if field else message)
        raise ValueError(f"{where}: {'; '.join(parts)}") from exc
