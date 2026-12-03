"""Standalone join step: merge row columns and 1:1 outputs onto keyed rows.

The whole description rides in ``_JOIN``, so its source holds no user code.
"""

import json

from lumilake_server.data_specs import (
    ColumnPlanEntry,
    JoinCardinality,
    JoinDescription,
    JoinHow,
    OnMissing,
)
from lumilake_server.runtime.scripts.join_program import JOIN_PROGRAM
from lumilake_server.runtime.scripts.render import render


def join_source(
    op_id: str,
    description: JoinDescription,
    plan: list[ColumnPlanEntry],
    runtime_mount: str,
) -> str:
    """The python-task code for one lowered join."""
    return render(
        JOIN_PROGRAM,
        {
            "__OP_ID__": op_id,
            "__MODULE__": "lumilake_runtime",
            "__MOUNT__": runtime_mount,
            "__JOIN__": json.dumps(description.model_dump(), ensure_ascii=False),
            "__PLAN__": json.dumps(
                [entry.model_dump(exclude_none=True) for entry in plan],
                ensure_ascii=False,
            ),
            "__INNER__": JoinHow.INNER.value,
            "__FULL__": JoinHow.FULL.value,
            "__ONE_TO_ONE__": JoinCardinality.ONE_TO_ONE.value,
            "__MANY_TO_MANY__": JoinCardinality.MANY_TO_MANY.value,
            "__FAIL_ROW__": OnMissing.FAIL_ROW.value,
        },
    )
