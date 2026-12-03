"""Fill a generated-source template's quoted ``__NAME__`` slots."""

from collections.abc import Mapping
from typing import Any


def render(template: str, slots: Mapping[str, Any]) -> str:
    """Replace each ``'__NAME__'`` slot with ``repr`` of its value."""
    rendered = template
    for name, value in slots.items():
        token = f"'{name}'"
        if token not in rendered:
            raise ValueError(f"template has no slot {name!r}")
        rendered = rendered.replace(token, repr(value))
    return rendered
