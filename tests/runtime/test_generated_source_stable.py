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
    ExpandOnEmpty,
    JoinDescription,
    JoinHow,
    OnMissing,
    ParseDescription,
    ParseFormat,
    ParseOnFail,
    PlanKind,
    PythonMode,
    ReduceOnFail,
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
        "W", "fn", _CODE, _PLAN, ReduceOnFail.FAIL_GROUP, ExpandOnEmpty.DROP
    ),
    "wrapper_list": lambda: python_step.wrapper_source(
        "W",
        "fn",
        _CODE,
        _PLAN,
        ReduceOnFail.FAIL_GROUP,
        ExpandOnEmpty.DROP,
        PythonMode.LIST,
    ),
    "wrapper_aligned": lambda: python_step.wrapper_source(
        "W",
        "fn",
        _CODE,
        _PLAN,
        ReduceOnFail.FAIL_GROUP,
        ExpandOnEmpty.DROP,
        PythonMode.ALIGNED,
    ),
    "wrapper_expand": lambda: python_step.wrapper_source(
        "W",
        "fn",
        _CODE,
        _PLAN,
        ReduceOnFail.FAIL_GROUP,
        ExpandOnEmpty.DROP,
        PythonMode.EXPAND,
    ),
    "wrapper_reduce": lambda: python_step.wrapper_source(
        "W",
        "fn",
        _CODE,
        _PLAN,
        ReduceOnFail.FAIL_GROUP,
        ExpandOnEmpty.DROP,
        PythonMode.REDUCE,
        by="k",
    ),
}

DIGESTS = {
    "join": "aa7786265ea7e6873179",
    "flatten": "d01b5a93b3db387c6a01",
    "flatten_step": "9f1af2e8a1368bd20a11",
    "pairs": "e50efabd8bfdcb7f1881",
    "regroup": "09b35f07b01333a9c48d",
    "parse": "421ebe150f355db9bb84",
    "wrapper_row": "e151927a0246e97ee189",
    "wrapper_list": "ec26e269e842ef2624dd",
    "wrapper_aligned": "6cd42dd4238206ed0e9e",
    "wrapper_expand": "41dfb5cf472716a81d4c",
    "wrapper_reduce": "e649eae1a5ce642ba067",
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
    source = python_step.wrapper_source(
        "W",
        "fn",
        user_code,
        _PLAN,
        ReduceOnFail.FAIL_GROUP,
        ExpandOnEmpty.DROP,
        PythonMode.ROW,
    )
    assigned = {
        node.targets[0].id: node.value.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    assert assigned["_USER_CODE"] == user_code
