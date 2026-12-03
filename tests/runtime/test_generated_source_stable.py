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
    "join": "78303c8615ec85c8effb",
    "flatten": "e9a0c1846cf0883ff35d",
    "flatten_step": "a02b01f666409533e4de",
    "pairs": "7a92b0c4be7e17feed1d",
    "regroup": "950fbed1af062219eb5a",
    "parse": "c3488239060bff176666",
    "wrapper_row": "55e52cf9e44d30c16eab",
    "wrapper_list": "14d62885ae71ed9b1d5b",
    "wrapper_aligned": "265d83e3c73e41014e56",
    "wrapper_expand": "8451effdbc5f85e9125a",
    "wrapper_reduce": "0710870ea3cbd84bb4d2",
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
