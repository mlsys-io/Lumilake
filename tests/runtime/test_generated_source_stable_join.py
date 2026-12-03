"""The generated join task source is the checked-in program, rendered.

The program lives in ``runtime/scripts/join_task.py``, read back as text and
filled by ``render``. The digests pin what a worker runs, and the rendered
output must parse and leave no slot behind.
"""

import ast
import hashlib
import re

from lumilake_server.data_specs import (
    ColumnPlanEntry,
    JoinCardinality,
    JoinDescription,
    JoinHow,
    OnMissing,
)
from lumilake_server.runtime import join_step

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
_SLOT = re.compile(r"""["'](__[A-Z_]+__)["']""")


def _source(**fields: object) -> str:
    description = JoinDescription.model_validate({**_BASE, **fields})
    return join_step.join_source("J", description, _PLAN, "/mnt/x.py")


def _digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()


def test_a_plain_join_renders_the_pinned_task() -> None:
    expected = "e229e3891364211d6bffec5abc4923c86a4efb43b81ce08d0adcd181f4535633"
    assert _digest(_source()) == expected


def test_a_row_key_join_renders_the_pinned_task() -> None:
    source = _source(
        row_key=["k", "r"],
        cardinality=JoinCardinality.ONE_TO_MANY,
        attach=[("v", 0, 1, True)],
    )
    expected = "2738c23662c067964a50d508589d2b2b5e6c7755e0265da1220181378c9c3bdd"
    assert _digest(source) == expected


def test_the_rendered_task_parses_and_leaves_no_slot() -> None:
    for fields in ({}, {"row_key": ["k", "r"], "cardinality": "one_to_many"}):
        source = _source(**fields)
        ast.parse(source)
        assert not _SLOT.search(source)
