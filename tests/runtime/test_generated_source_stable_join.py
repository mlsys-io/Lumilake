"""The generated join task source is the checked-in program, rendered.

The program lives in ``runtime/scripts/join_task.py``, read back as text and
filled by ``render``. The golden text pins what a worker runs, and the rendered
output must parse and leave no slot behind.
"""

import ast
import re
from pathlib import Path

from lumilake_server.data_specs import (
    ColumnPlanEntry,
    JoinCardinality,
    JoinDescription,
    JoinHow,
    OnMissing,
)
from lumilake_server.runtime import join_step

_FIXTURES = Path(__file__).parent / "fixtures"
_SLOT = re.compile(r"""["'](__[A-Z_]+__)["']""")
_PLAN = [
    ColumnPlanEntry(kind="stage", node="a", path="items.output.x"),
    ColumnPlanEntry(kind="literal", values=["1", "2"], label="c"),
]
_BASE = {
    "node": "J",
    "by": ["k"],
    "inputs": [0, 1],
    "attach": [],
    "how": JoinHow.LEFT,
    "require_match": False,
    "on_missing": OnMissing.NULL_FILL,
}


def _source(**fields: object) -> str:
    description = JoinDescription.model_validate({**_BASE, **fields})
    return join_step.join_source("J", description, _PLAN, "/mnt/x.py")


def _golden(name: str) -> str:
    return (_FIXTURES / name).read_text()


def test_a_plain_join_renders_the_checked_in_task() -> None:
    assert _source() == _golden("join_task_plain.golden.txt")


def test_a_row_key_join_renders_the_checked_in_task() -> None:
    source = _source(
        row_key=["k", "r"],
        cardinality=JoinCardinality.ONE_TO_MANY,
        attach=[("v", 0, 1, True)],
    )
    assert source == _golden("join_task_row_key.golden.txt")


def test_the_rendered_task_parses_and_leaves_no_slot() -> None:
    for fields in ({}, {"row_key": ["k", "r"], "cardinality": "one_to_many"}):
        source = _source(**fields)
        ast.parse(source)
        assert not _SLOT.search(source)
