"""Generated python-task source is what the worker runs: pin every program.

Each program lives in ``runtime/scripts`` as a real module and is rendered by
``render``; this renders all eleven from one fixed input and compares each with
the checked-in golden text, so a change to a program or the renderer shows up as
a readable diff rather than a hash mismatch.
"""

from pathlib import Path

import pytest

from lumilake_server.data_specs import (
    ColumnPlanEntry,
    JoinDescription,
    JoinHow,
    OnMissing,
    ParseDescription,
    ParseFormat,
    ParseOnFail,
    PlanKind,
    PythonMode,
)
from lumilake_server.runtime import join_step, python_step

GOLDEN = Path(__file__).parent / "fixtures" / "generated"

_PLAN = [
    ColumnPlanEntry(kind=PlanKind.STAGE, node="a", path="items.output.x"),
    ColumnPlanEntry(kind=PlanKind.LITERAL, values=["1", "2"], label="c"),
]
_CODE = "def fn(row):\n    return row\n"
_MOUNT = "/mnt/blobs/lumilake-runtime.py"

SOURCES = {
    "join": lambda: join_step.join_source(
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
        _MOUNT,
    ),
    "flatten": lambda: python_step.flatten_source("W", _PLAN, "{x} {c}"),
    "flatten_step": lambda: python_step.flatten_step_source("W", _PLAN),
    "pairs": lambda: python_step.pairs_source("W", _PLAN),
    "regroup": lambda: python_step.regroup_source("W", _PLAN),
    "parse": lambda: python_step.parse_source(
        "W",
        _PLAN,
        ParseDescription(format=ParseFormat.JSON, on_fail=ParseOnFail.MARKER),
    ),
    "wrapper_row": lambda: python_step.wrapper_source(
        "W", "fn", _CODE, _PLAN, PythonMode.ROW
    ),
    "wrapper_list": lambda: python_step.wrapper_source(
        "W", "fn", _CODE, _PLAN, PythonMode.LIST
    ),
    "wrapper_aligned": lambda: python_step.wrapper_source(
        "W", "fn", _CODE, _PLAN, PythonMode.ALIGNED
    ),
    "wrapper_expand": lambda: python_step.wrapper_source(
        "W", "fn", _CODE, _PLAN, PythonMode.EXPAND
    ),
    "wrapper_reduce": lambda: python_step.wrapper_source(
        "W", "fn", _CODE, _PLAN, PythonMode.REDUCE, by="k"
    ),
}


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_generated_source_matches_golden(name: str) -> None:
    expected = (GOLDEN / f"{name}.txt").read_text(encoding="utf-8")
    assert SOURCES[name]() == expected
