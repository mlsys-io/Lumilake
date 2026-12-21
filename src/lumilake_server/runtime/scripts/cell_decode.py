"""The ordinary cell decoder the join programs share.

``lambda_task_helpers`` re-exports these functions for the mounted runtime, and
``row_join_task`` imports them so ``render.program`` splices this text into the
generated singleton join, one copy of the decoder for both joins.
"""

import json
from typing import Any

FAIL_KEY = "_fail"


def _decoded_cell(value: Any) -> Any:
    """JSON object or array text becomes the value it holds; anything else passes."""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            return value
        if isinstance(decoded, (dict, list)):
            return decoded
    return value


def _is_index(key: str) -> bool:
    """Whether ``key`` is a plain integer spelling, which sorts as an index."""
    digits = key[1:] if key[:1] in "+-" else key
    return digits.isdecimal()


def table_rows(table: dict[str, Any]) -> list[dict[str, Any]]:
    """A column-major table as one dict per row index, in index order."""
    rows: dict[str, dict[str, Any]] = {}
    for name, column in table.items():
        if not isinstance(column, dict):
            continue
        for index, value in column.items():
            rows.setdefault(index, {})[name] = value
    if all(_is_index(index) for index in rows):
        return [rows[index] for index in sorted(rows, key=int)]
    return [rows[index] for index in rows]


def _decoded_rows(value: Any, where: str) -> list[Any]:
    """The rows a decoded cell holds: a table's rows, a row, or a list of these."""
    if (
        isinstance(value, dict)
        and list(value) == ["df"]
        and isinstance(value["df"], str)
    ):
        try:
            table = json.loads(value["df"])
        except ValueError:
            raise ValueError(f"{where}: table is not JSON")
        if not isinstance(table, dict):
            raise ValueError(f"{where}: table is not a column table")
        return table_rows(table)
    if isinstance(value, list):
        rows: list[Any] = []
        for item in value:
            rows.extend(_decoded_rows(_decoded_cell(item), where))
        return rows
    return [value]


def _is_marker(value: Any) -> bool:
    """Whether a decoded value is a marker, an object whose only key is ``_fail``."""
    return isinstance(value, dict) and list(value) == [FAIL_KEY]


def failure_of(value: Any) -> dict[str, Any] | None:
    """The marker a value carries, or ``None`` when its record is ok."""
    if _is_marker(value):
        return value
    if isinstance(value, str) and FAIL_KEY in value:
        try:
            decoded = json.loads(value)
        except ValueError:
            return None
        if _is_marker(decoded):
            return decoded
    return None
