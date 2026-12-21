"""Standalone join step: merge row columns and 1:1 outputs onto keyed rows.

The task source is ``scripts/join_task.py``, read back as text so lint and type
checks cover the program the worker runs.
"""

import json
from collections.abc import Sequence

from lumilake_server.data_specs import ColumnPlanEntry, JoinDescription
from lumilake_server.runtime.scripts.render import program, render


def join_source(
    op_id: str,
    description: JoinDescription,
    plan: list[ColumnPlanEntry],
    runtime_mount: str,
) -> str:
    """The python-task code for one lowered join."""
    return render(
        program("join_task"),
        {
            "__OP_ID__": op_id,
            "__MODULE__": "lumilake_runtime",
            "__MOUNT__": runtime_mount,
            "__JOIN__": json.dumps(description.model_dump(), ensure_ascii=False),
            "__PLAN__": json.dumps(
                [entry.model_dump(exclude_none=True) for entry in plan],
                ensure_ascii=False,
            ),
        },
    )


SINGLETON_JOIN_FN = "join_singleton"
"""The fixed function name of every generated singleton join step."""


def join_singleton_code(
    node_id: str,
    by: str,
    inputs: Sequence[str],
    columns: Sequence[str],
    attach: Sequence[tuple[str, str, str]],
) -> str:
    """The generated list-Lambda source of one lowered singleton join."""
    body = render(
        program("row_join_task"),
        {
            "__NODE__": node_id,
            "__BY__": by,
            "__INPUTS__": list(inputs),
            "__COLUMNS__": list(columns),
            "__ATTACH__": [tuple(item) for item in attach],
        },
    )
    return (
        body.rstrip()
        + "\n\n\ndef "
        + SINGLETON_JOIN_FN
        + "(inputs):\n    return _join_singleton(inputs)\n"
    )
