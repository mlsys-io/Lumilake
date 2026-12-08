"""What a native graph submission refuses, through the production entry point."""

import pytest

from tests.support.graphs import graph_from_dict


def _data(op_id: str = "rows") -> dict[str, object]:
    return {"_id": op_id, "_op": "DataOp", "_inputs": [], "data": ["a"]}


@pytest.mark.parametrize(
    ("graph", "message"),
    [
        (
            {"rows": {**_data(), "_id": "other"}},
            "op 'rows' carries the id 'other'",
        ),
        (
            {"rows": {**_data(), "bogus": 1}},
            "bogus: Extra inputs are not permitted",
        ),
        (
            {
                "get": {
                    "_id": "get",
                    "_op": "DataRetrievalOp",
                    "_inputs": [],
                    "data_spec": 3,
                }
            },
            "data_spec: Input should be a valid dictionary",
        ),
        (
            {
                "ask": {
                    "_id": "ask",
                    "_op": "FormatOp",
                    "_inputs": ["missing"],
                    "template": "{ref0}",
                }
            },
            r"graph ops reference unknown ids: \['missing'\]",
        ),
        (
            {
                "a": {
                    "_id": "a",
                    "_op": "FormatOp",
                    "_inputs": ["b"],
                    "template": "{ref0}",
                },
                "b": {
                    "_id": "b",
                    "_op": "FormatOp",
                    "_inputs": ["a"],
                    "template": "{ref0}",
                },
            },
            "cycle detected in graph ops",
        ),
    ],
    ids=["id-mismatch", "unknown-key", "spec-not-a-mapping", "unknown-input", "cycle"],
)
def test_a_native_submission_is_refused(graph: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        graph_from_dict(graph)
