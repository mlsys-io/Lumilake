"""The value decode for code inlined into an LLM task's FlowMesh step.

``lambda_runtime.inline_lambda_source`` embeds the source of this module's
functions in the generated wrapper, which the FlowMesh worker evaluates in its
inline namespace. That namespace binds no exception classes, so each ``except``
here names none.

The functions decode the same way as ``lambda_task_helpers.decode``; a test
pins the two to agree.
"""

import json


def _serialized_table(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if (
        isinstance(value, dict)
        and list(value) == ["df"]
        and isinstance(value["df"], str)
    ):
        try:
            table = json.loads(value["df"])
        except json.JSONDecodeError:
            return None
        if isinstance(table, dict):
            return table
    return None


def _is_index(key):
    digits = key[1:] if key[:1] in "+-" else key
    return digits.isdecimal()


def _table_rows(table):
    rows = {}
    for name, column in table.items():
        if isinstance(column, dict):
            for index, value in column.items():
                rows.setdefault(index, {})[name] = value
    if all(_is_index(index) for index in rows):
        return [rows[index] for index in sorted(rows, key=int)]
    return [rows[index] for index in rows]


def _decode(value):
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return value
        if isinstance(decoded, (dict, list)):
            return _decode(decoded)
        return value
    if isinstance(value, dict):
        table = _serialized_table(value)
        if table is None and "table" in value:
            table = _serialized_table(value["table"])
        if table is not None:
            return _table_rows(table)
    return value
