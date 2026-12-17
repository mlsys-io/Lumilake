"""What a native graph submission refuses, through the production entry point."""

from typing import cast

import pytest

from lumilake_server.parser.entry import parse_workflow
from lumilake_server.parser.native import read_native_graph, read_native_payload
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
            "'_op' must be one of",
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
        ValueError, match=r"workflow: inputs\.y: Input should be a valid"
    ):
        read_native_graph(
            read_native_payload({"graph": {"rows": _data()}}, "workflow"),
            cast(dict[str, list[str]], {"x": ["ok"], "y": "notalist"}),
        )


def test_the_route_ignores_a_wrapped_bodys_inputs_sibling() -> None:
    # The submit route supplies the resolved inputs; a wrapped body's own
    # `inputs` key is not an op and is not read.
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


def test_a_native_seed_is_read_on_the_wrapped_and_bare_forms() -> None:
    """The job seed is a field of the native payload, on either form."""
    graph = {"rows": _data()}
    wrapped = read_native_payload({"graph": graph, "seed": 42}, "workflow")
    bare = read_native_payload({"rows": _data(), "seed": 42}, "workflow")
    assert (wrapped.seed, bare.seed) == (42, 42)
    assert set(bare.graph) == {"rows"}
    assert read_native_payload({"graph": graph}, "workflow").seed == 0


def test_a_native_seed_that_is_not_an_integer_names_the_seed() -> None:
    with pytest.raises(ValueError, match="workflow: seed: Input should be a valid"):
        read_native_payload({"graph": {"rows": _data()}, "seed": "seven"}, "workflow")


def test_a_bare_op_named_fuse_python_steps_and_wrapped_option() -> None:
    op = {"_id": "fuse_python_steps", "_op": "DataOp", "_inputs": [], "data": ["a"]}
    bare = read_native_payload({"fuse_python_steps": op}, "workflow")
    assert set(bare.graph) == {"fuse_python_steps"}
    assert bare.fuse_python_steps is False
    wrapped = read_native_payload(
        {"graph": {"rows": _data()}, "fuse_python_steps": True}, "workflow"
    )
    assert wrapped.fuse_python_steps is True
    assert wrapped.batch_python_steps is False
    batched = read_native_payload(
        {"graph": {"rows": _data()}, "batch_python_steps": True}, "workflow"
    )
    assert batched.batch_python_steps is True
    bare_batch = read_native_payload(
        {"batch_python_steps": {"_id": "batch_python_steps", **_data()}},
        "workflow",
    )
    assert set(bare_batch.graph) == {"batch_python_steps"}
    assert bare_batch.batch_python_steps is False
