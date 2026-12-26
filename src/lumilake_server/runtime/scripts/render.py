"""Fill a generated-source program's quoted ``__NAME__`` slots.

Each program is a real module in this package, linted and type-checked like any
other: its functions are annotated so mypy checks their bodies. The server never
imports one; :func:`program` reads its text and splices the shared
runtime-mount preamble in place of the ``.preamble`` import, and any helper
module in place of the ``.module`` import it names, so the emitted task source
is one standalone script.
"""

import ast
import re
from collections.abc import Mapping
from importlib.resources import files
from typing import Any

_SLOT = re.compile(r"(['\"])(__[A-Z_]+__)\1")
_PREAMBLE_IMPORT = re.compile(
    r"^from \.preamble import (?:\([^)]*\)|\w+(?:, \w+)*)\n", re.MULTILINE
)
_LOCAL_IMPORT = re.compile(
    r"^from \.(\w+) import (?:\([^)]*\)|\w+(?:, \w+)*)\n", re.MULTILINE
)


def _read(name: str) -> str:
    return files(__package__).joinpath(f"{name}.py").read_text(encoding="utf-8")


def _import_lines(text: str) -> set[str]:
    """The exact source lines of a module's top-level imports."""
    tree = ast.parse(text)
    return {
        line
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for line in text.splitlines(keepends=True)[node.lineno - 1 : node.end_lineno]
    }


def _body(name: str, program_text: str) -> str:
    """A helper module's imports and functions, with its module docstring out.

    A helper import the program already carries at its top is left to the
    program, so the emitted task does not import the same name twice.
    """
    text = _read(name)
    tree = ast.parse(text)
    first = next(
        node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
    )
    last = max(
        node.end_lineno or node.lineno
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
    )
    repeated = _import_lines(program_text)
    lines = text.splitlines(keepends=True)[first.lineno - 1 : last]
    return "".join(line for line in lines if line not in repeated)


_WHOLE_CALL = frozenset(
    "wrapper_list wrapper_aligned wrapper_expand wrapper_reduce join_task"
    " parse_task pairs_task flatten_task flatten_step_task regroup_task".split()
)


def program(name: str) -> str:
    """One program's source, with its local imports spliced in as their text."""
    text = _PREAMBLE_IMPORT.sub(lambda _: _read("preamble") + "\n", _read(name), 1)
    spliced = _LOCAL_IMPORT.sub(
        lambda match: _body(match.group(1), text), text, count=1
    )
    if name in _WHOLE_CALL:
        wrapper = _body("whole_call", spliced)
        spliced += "\n" + wrapper + "\nmain = wrap(Memo, _PLAN, main)\n"
    return spliced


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
