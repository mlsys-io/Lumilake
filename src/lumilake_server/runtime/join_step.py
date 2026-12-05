"""Standalone join step: merge row columns and 1:1 outputs onto keyed rows.

The task source is ``scripts/join_task.py``, read back as text so lint and type
checks cover the program the worker runs.
"""

import json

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
