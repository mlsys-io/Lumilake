"""Fill a generated-source program's quoted ``__NAME__`` slots.

Each program is a real module in this package, linted and type-checked like any
other: its functions are annotated so mypy checks their bodies. The server never
imports one; :func:`program` reads its text and splices the shared
runtime-mount preamble in place of the ``.preamble`` import, so the emitted task
source is one standalone script.
"""

import re
from collections.abc import Mapping
from importlib.resources import files
from typing import Any

_SLOT = re.compile(r"(['\"])(__[A-Z_]+__)\1")
_PREAMBLE_IMPORT = re.compile(
    r"^from \.preamble import (?:\([^)]*\)|\w+)\n", re.MULTILINE
)


def _read(name: str) -> str:
    return files(__package__).joinpath(f"{name}.py").read_text(encoding="utf-8")


def program(name: str) -> str:
    """One program's source, with the shared preamble spliced in."""
    preamble = _read("preamble") + "\n"
    return _PREAMBLE_IMPORT.sub(lambda _: preamble, _read(name), count=1)


def render(template: str, slots: Mapping[str, Any]) -> str:
    """Replace each ``'__NAME__'`` slot with ``repr`` of its value, in one pass."""
    used: set[str] = set()

    def fill(match: re.Match[str]) -> str:
        name = match.group(2)
        if name not in slots:
            raise ValueError(f"template slot {name!r} has no value")
        used.add(name)
        return repr(slots[name])

    rendered = _SLOT.sub(fill, template)
    unused = set(slots) - used
    if unused:
        raise ValueError(f"template has no slot {sorted(unused)!r}")
    return rendered
