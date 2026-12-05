"""Generated-source programs for standalone python tasks.

Each task program is a real module in this package. The python-step programs
carry quoted ``__NAME__`` slots that :func:`render` fills; the seed and sample
programs carry ``_NAME = <default>`` slot lines that :func:`program_text` fills,
so the defaults keep them valid, typed Python. The server never imports one:
:func:`~lumilake_server.runtime.scripts.render.program` reads a program's text
and splices in the shared runtime-mount preamble, so the emitted task source is
one standalone script.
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
