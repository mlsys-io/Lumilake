"""The typed ``data_spec`` each task type carries, and its wire shape."""

import json

import pytest

import lumilake_server.ops.ops as ops_module
from lumilake import envs
from lumilake_server.data_specs import (
    ColumnPlanEntry,
    PlanKind,
    PythonData,
    PythonMode,
    RetrievalData,
    parse_data_spec,
    remap_model,
)

_LUMID_URL = "http://lumid-data"
_LUMID_TOKEN = "test-token"


@pytest.fixture(autouse=True)
def _lumid_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(envs, "LUMID_DATA_URL", _LUMID_URL)
    monkeypatch.setattr(envs, "LUMID_DATA_TOKEN", _LUMID_TOKEN)
    monkeypatch.setattr(envs, "RUNTIME_TOKEN", "test-token")
    monkeypatch.setattr(ops_module, "unique_id", lambda: "node0001")


def test_a_python_step_wire_keeps_literal_values_structured() -> None:
    """A literal column reaches the worker as the values it holds: an object
    stays an object, so the wrapper's decode is what the function relies on."""
    spec = PythonData(
        fn_name="read",
        code="def read(row):\n    return row[0]\n",
        mode=PythonMode.ROW,
        plan=[
            ColumnPlanEntry(
                kind=PlanKind.LITERAL, values=[{"id": 1, "name": "a"}, {"id": 2}]
            )
        ],
    )

    wire = json.loads(spec.model_dump_json(exclude_none=True))

    assert wire["mode"] == "row"
    assert wire["plan"] == [
        {"kind": "literal", "values": [{"id": 1, "name": "a"}, {"id": 2}]}
    ]


def test_unknown_task_type_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown task type"):
        parse_data_spec("query", {"type": "list", "items": []})


def test_unknown_data_spec_key_is_refused() -> None:
    with pytest.raises(ValueError, match="invalid data_spec"):
        parse_data_spec("python", {"plan": [], "bogus": 1})


def test_remap_model_renames_refs_placeholders_and_extras() -> None:
    """A remap renames mapped node refs, ``${node.path}`` placeholders and the
    ``node`` keys inside literal items, including inside a model's extra key."""
    spec = parse_data_spec(
        "data_retrieval",
        {
            "type": "lumid",
            "mode": "sql",
            "template": "SELECT ${src.col} FROM t",
            "params": [
                {
                    "label": "p",
                    "data": {"type": "list", "items": [{"node": "src"}]},
                    "worker_key": {"node": "src", "path": "items.id"},
                },
                {"label": "q", "node": "src", "path": "items.id"},
            ],
        },
    )

    remapped = remap_model(spec, {"src": "src_1"})

    assert isinstance(remapped, RetrievalData)
    first, second = remapped.params
    assert first.data is not None and first.data.items == [{"node": "src_1"}]
    assert first.model_extra == {"worker_key": {"node": "src_1", "path": "items.id"}}
    assert second.node == "src_1"
    assert remapped.template == "SELECT ${src_1.col} FROM t"
