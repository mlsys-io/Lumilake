"""Generated python-task source is what the worker runs: every program compiles.

Each program lives in ``runtime/scripts`` as a real module and is rendered by
``render``; this renders all of them from one fixed input, so a program or the
renderer that stops producing valid source fails here.
"""

import ast

import pytest

from lumilake_server.data_specs import (
    ColumnPlanEntry,
    ExpandOnEmpty,
    JoinCardinality,
    JoinDescription,
    JoinHow,
    OnMissing,
    ParseFormat,
    ParseOnFail,
    ParseSpec,
    PlanKind,
    PythonMode,
    ReduceOnFail,
)
from lumilake_server.ops.router_ops import RouterSpec
from lumilake_server.runtime import join_step, python_step, router_step

_PLAN = [
    ColumnPlanEntry(kind=PlanKind.STAGE, node="a", path="items.output.x"),
    ColumnPlanEntry(kind=PlanKind.LITERAL, values=["1", "2"], label="c"),
]
_CODE = "def fn(row):\n    return row\n"
_MOUNT = "/mnt/blobs/lumilake-runtime.py"
_ROUTER = RouterSpec.model_validate(
    {
        "id": "route",
        "inputs": ["rows"],
        "path": "text",
        "default_branch": "other",
        "rules": [
            {"branch": "empty", "match": "empty"},
            {"branch": "has", "match": "contains", "value": "x"},
        ],
        "error_branch": True,
    }
)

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
    "join_row_key": lambda: join_step.join_source(
        "J",
        JoinDescription(
            node="J",
            by=["k"],
            row_key=["k", "r"],
            inputs=[0, 1],
            attach=[("v", 0, 1, True)],
            how=JoinHow.LEFT,
            require_match=False,
            cardinality=JoinCardinality.ONE_TO_MANY,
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
        ParseSpec(format=ParseFormat.JSON, on_fail=ParseOnFail.MARKER),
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
    "route_branch": lambda: router_step.branch_source(_ROUTER, _ROUTER.default_branch),
    "route_branch_error": lambda: router_step.branch_source(_ROUTER, "error"),
    "route_partition": lambda: router_step.partition_source(_ROUTER),
}


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_generated_source_compiles(name: str) -> None:
    compile(SOURCES[name](), name, "exec")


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
