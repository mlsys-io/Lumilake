"""Generated task programs, kept as source files rather than string literals.

A generated task's source is its program file with each ``_NAME = <default>``
slot line replaced by the real value. The files are ordinary modules the hooks
lint and type-check, and the server reads their text back instead of importing
them, so no task code lives in a string constant.
"""

import re
from collections.abc import Mapping
from importlib import resources
from typing import Any

_SLOT = re.compile(r"^(_[A-Z_]+)(?:: [^=\n]+)? = .*$", re.MULTILINE)


def program_text(name: str, slots: Mapping[str, Any]) -> str:
    """One program's source with its ``_NAME = <default>`` slot lines filled in."""
    text = (
        resources.files(__name__)
        .joinpath(f"{name}_program.py")
        .read_text(encoding="utf-8")
    )
    filled = _SLOT.sub(
        lambda match: (
            f"{match.group(1)} = {slots[match.group(1)]!r}"
            if match.group(1) in slots
            else match.group(0)
        ),
        text,
    )
    return filled[filled.index("import ") :]
