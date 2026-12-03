"""The value decode for code inlined into an LLM task's FlowMesh step.

``lambda_runtime.inline_lambda_source`` embeds the source of this module's
functions in the generated wrapper, which the FlowMesh worker evaluates in its
inline namespace. That namespace binds no exception classes, so each ``except``
here names none.

The functions decode the same way as ``lambda_task_helpers.decode``; a test
pins the two to agree.
"""

import json

# ruff: noqa: E722 - the inline namespace binds no exception classes


def _serialized_table(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except:
            return None
    if (
        isinstance(value, dict)
        and list(value) == ["df"]
        and isinstance(value["df"], str)
    ):
        try:
            table = json.loads(value["df"])
        except:
            return None
        if isinstance(table, dict):
            return table
    return None


def _table_rows(table):
    rows = {}
    for name, column in table.items():
        if isinstance(column, dict):
            for index, value in column.items():
                rows.setdefault(index, {})[name] = value
    try:
        indexes = sorted(rows, key=int)
    except:
        indexes = list(rows)
    return [rows[index] for index in indexes]


def _decode(value):
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except:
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
