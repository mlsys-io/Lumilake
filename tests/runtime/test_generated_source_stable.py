"""Generated python-task source is what the worker runs: pin every program.

Each program lives in ``runtime/scripts`` as a real module and is rendered by
``render``; this renders all eleven from one fixed input and pins each one's
digest, so a change to a program or the renderer shows up as a failure naming
the program.
"""

import ast
import hashlib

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

DIGESTS = {
    "join": "924f89669ce3f93b4a93",
    "flatten": "5abf30ccb339ebe3da1e",
    "flatten_step": "d2fbef9244546ae0f97e",
    "pairs": "9c7adfe3b0d0de1a5b71",
    "regroup": "26d6bacf6533e7ebb740",
    "parse": "e985f45d0b238d02e567",
    "wrapper_row": "1527a7776f0e6461b3e8",
    "wrapper_list": "7fb6376d114b54c7a3e6",
    "wrapper_aligned": "beb7f32023d672587bf8",
    "wrapper_expand": "e96161cc7806443eee81",
    "wrapper_reduce": "edd5c6b773b698e74efe",
}


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_generated_source_matches_its_digest(name: str) -> None:
    source = SOURCES[name]()
    compile(source, name, "exec")
    assert hashlib.sha256(source.encode()).hexdigest()[:20] == DIGESTS[name]


def test_a_slot_token_in_a_filled_value_is_left_alone() -> None:
    """Every slot is filled in one pass, so user text that spells a later slot
    token is not rewritten by it."""
    user_code = "def fn(row):\n    return '__PLAN__'\n"
    source = python_step.wrapper_source("W", "fn", user_code, _PLAN, PythonMode.ROW)
    assigned = {
        node.targets[0].id: node.value.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    assert assigned["_USER_CODE"] == user_code
