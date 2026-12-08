"""What a native graph submission refuses, through the production entry point."""

import pytest

from lumilake_server.parser.entry import parse_workflow
from lumilake_server.parser.native import read_native_graph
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
                "rows": {
                    "id": "rows",
                    "op": "DataOp",
                    "inputs": [],
                    "data": ["a"],
                }
            },
            "_id: Field required",
        ),
        (
            {"rows": {**_data(), "authored_id": "x"}},
            "authored_id: Extra inputs are not permitted",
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
    ids=[
        "id-mismatch",
        "unknown-key",
        "plain-spelled-id",
        "authored-id-key",
        "spec-not-a-mapping",
        "unknown-input",
        "cycle",
    ],
)
def test_a_native_submission_is_refused(graph: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        graph_from_dict(graph)


def test_a_document_level_error_names_its_field_not_an_op() -> None:
    with pytest.raises(
        ValueError, match=r"workflow: inputs\.x: Input should be a valid"
    ):
        read_native_graph({"graph": {"rows": _data()}, "inputs": {"x": "notalist"}})


def test_the_route_ignores_a_wrapped_bodys_inputs_sibling() -> None:
    # The submit route supplies the resolved inputs; a wrapped body's own
    # `inputs` key is not an op and is not read, as on main.
    (parsed,) = parse_workflow(
        "native",
        {"graph": {"rows": _data()}, "inputs": {"x": "notalist"}},
        {"Symbols": ["NVDA"]},
        "g",
        0,
        None,
    ).values()
    assert parsed.inputs == {"Symbols": ["NVDA"]}


def test_an_envelope_sibling_beside_the_graph_is_accepted() -> None:
    # A submission wraps its graph under "graph" and may carry its own keys
    # beside it: a seed or a note belongs to the entry, not to an op.
    graph = {"rows": _data()}
    (parsed,) = parse_workflow(
        "native",
        {"graph": graph, "seed": 42, "note": "x"},
        {"Symbols": ["NVDA"]},
        "g",
        0,
        None,
    ).values()
    assert set(parsed.ops) == {"rows"}
