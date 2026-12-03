"""Generated python-task source is stable: the scripts templates render it.

The programs live in ``runtime/scripts`` and are rendered by ``render``; this
pins the exact bytes for one task of each kind so a refactor of the templates
or render cannot silently change what a worker runs.
"""

import hashlib

from lumilake_server.data_specs import (
    ColumnPlanEntry,
    JoinDescription,
    JoinHow,
    OnMissing,
    PlanKind,
    PythonMode,
)
from lumilake_server.runtime import join_step, python_step

_PLAN = [
    ColumnPlanEntry(kind=PlanKind.STAGE, node="a", path="items.output.x"),
    ColumnPlanEntry(kind=PlanKind.LITERAL, values=["1", "2"], label="c"),
]


def _digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()[:12]


def test_each_generated_task_source_is_stable() -> None:
    join = join_step.join_source(
        "J",
        JoinDescription(
            node="J",
            by=["k"],
            inputs=[0, 1],
            attach=[],
            how=JoinHow.LEFT,
            require_match=False,
            on_missing=OnMissing.NULL_FILL,
        ),
        _PLAN,
        "/mnt/x.py",
    )
    rows = "def fn(row):\n    return row\n"
    wrapper = {
        mode: _digest(
            python_step.wrapper_source(
                "W",
                "fn",
                rows,
                _PLAN,
                mode,
                by="k" if mode is PythonMode.REDUCE else None,
            )
        )
        for mode in (
            PythonMode.ROW,
            PythonMode.LIST,
            PythonMode.ALIGNED,
            PythonMode.EXPAND,
            PythonMode.REDUCE,
        )
    }

    assert _digest(join) == "8c1b56549478"
    assert wrapper[PythonMode.ROW] == "12e8e5477772"
    assert wrapper[PythonMode.REDUCE] == "2bb8f73fd962"
