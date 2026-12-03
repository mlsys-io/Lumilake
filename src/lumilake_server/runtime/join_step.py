"""Standalone join step: merge row columns and 1:1 outputs onto keyed rows.

The task source is ``scripts/join_task.py``, read back as text so lint and type
checks cover the program the worker runs.
"""

import json
from functools import cache
from importlib.resources import files

from lumilake_server.data_specs import ColumnPlanEntry, JoinDescription
from lumilake_server.runtime.scripts.render import render


@cache
def join_program() -> str:
    """The join task template, read from its module without importing it."""
    return files("lumilake_server.runtime.scripts").joinpath("join_task.py").read_text()


def join_source(
    op_id: str,
    description: JoinDescription,
    plan: list[ColumnPlanEntry],
    runtime_mount: str,
) -> str:
    """The python-task code for one lowered join."""
    return render(
        join_program(),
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
