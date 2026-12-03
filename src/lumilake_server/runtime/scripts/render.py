"""Fill a generated-source template's quoted ``__NAME__`` slots."""

import re
from collections.abc import Mapping
from typing import Any

_SLOT = re.compile(r"""["'](__[A-Z_]+__)["']""")


def render(template: str, slots: Mapping[str, Any]) -> str:
    """Replace each ``'__NAME__'`` slot with ``repr`` of its value in one pass."""
    used: set[str] = set()

    def fill(match: re.Match[str]) -> str:
        name = match.group(1)
        used.add(name)
        return repr(slots[name])

    rendered = _SLOT.sub(fill, template)
    unused = set(slots) - used
    if unused:
        raise ValueError(f"template has no slot(s) {sorted(unused)!r}")
    return rendered
