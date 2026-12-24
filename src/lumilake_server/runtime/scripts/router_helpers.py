"""Helpers the generated ``RouterOp`` branch and partition programs share.

Each program is read back as text and rendered into a task, and this module is
spliced into it in place of the ``.router_helpers`` import, so the emitted task
is one standalone script and the helpers are type-checked here.
"""

import json
from typing import Any

_FAIL_KEY = "_fail"

MATCH_CONTAINS = "contains"
MATCH_EQUALS = "equals"
MATCH_EMPTY = "empty"


def router_is_marked(row: Any) -> bool:
    """Whether a row is a failure marker: an object whose only key is ``_fail``."""
    return isinstance(row, dict) and list(row) == [_FAIL_KEY]


def router_rows(items: list[Any], label: str) -> list[Any]:
    """The routed rows from a list-mode step's decoded ``items`` argument."""
    rows: list[Any] = []
    for value in items[0] if items else []:
        if isinstance(value, dict):
            rows.append(value)
        elif isinstance(value, list) and all(isinstance(row, dict) for row in value):
            rows.extend(value)
        else:
            raise ValueError(label + " expected a row list or object")
    return rows


def router_value(row: dict[str, Any], path: list[str], label: str) -> tuple[Any, str]:
    """A row's tested value and its JSON text; ``path`` drills to the value."""
    value: Any = row
    for part in path:
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"{label} row has no {part!r}")
        value = value[part]
    if path and isinstance(value, str):
        return value, value
    return value, json.dumps(value, ensure_ascii=False)


def router_matches(rule: tuple[str, str | None], value: Any, text: str) -> bool:
    """Whether one rule matches a row's tested value and JSON text."""
    match, expected = rule
    if match == MATCH_EMPTY:
        return value is None or value == "" or value == [] or value == {}
    if match == MATCH_CONTAINS:
        return expected is not None and expected in text
    return text == expected
