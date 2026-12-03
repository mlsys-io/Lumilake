"""Generated python-task source is stable: the scripts templates render it.

The join program lives in ``runtime/scripts`` and is rendered by ``render``; this
pins the exact bytes so a refactor of the template or render cannot silently
change what a worker runs.
"""

import hashlib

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


def _digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()[:12]


def test_the_generated_join_source_is_stable() -> None:
    def source(**fields: object) -> str:
        base: dict[str, object] = {
            "node": "J",
            "by": ["k"],
            "inputs": [0, 1],
            "attach": [],
            "how": JoinHow.LEFT,
            "require_match": False,
            "on_missing": OnMissing.NULL_FILL,
        }
        return join_step.join_source(
            "J",
            JoinDescription.model_validate({**base, **fields}),
            _PLAN,
            "/mnt/x.py",
        )

    assert _digest(source()) == "4ee008b4a997"
    assert (
        _digest(
            source(
                row_key=["k", "r"],
                cardinality=JoinCardinality.ONE_TO_MANY,
                attach=[("v", 0, 1, True)],
            )
        )
        == "2fb6ca4f2dba"
    )
