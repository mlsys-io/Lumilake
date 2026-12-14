"""A retrieval's declared record key: YAML -> graph -> runtime check."""

import json
from typing import Any

import pytest
from flowmesh.models.result import DataRetrievalItem

from lumilake import envs
from lumilake_server.data_specs import RetrievalData, RetrievalKey
from lumilake_server.graphs import Graph
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from lumilake_server.runtime.runtime_manager import retrieval_key_problem

_WORKFLOW = """\
name: k
ops:
  - id: Cases
    op: DataRetrievalOp
    data_spec:
      type: lumid
      mode: {mode}
      template: {template}
{key}
outputs:
  - {{name: cases, ref: Cases}}
"""


def _df(columns: dict[str, Any]) -> dict[str, Any]:
    return {"table": {"df": json.dumps(columns)}}


def _spec(
    monkeypatch: pytest.MonkeyPatch, key: str | None = None, mode: str = "sql"
) -> RetrievalData:
    """One retrieval workflow's runtime data_spec, through parser and builder."""
    monkeypatch.setattr(envs, "LUMID_DATA_URL", "http://lumid-data")
    monkeypatch.setattr(envs, "LUMID_DATA_TOKEN", "t")
    template = "SELECT case_id FROM cases ORDER BY case_id" if mode == "sql" else mode
    line = "" if key is None else f"      key: {{column: {key!r}}}"
    text = _WORKFLOW.format(mode=mode, template=template, key=line)
    parsed_spec = parse_yaml_payload(text)["k"]
    runtime = RuntimeGraphBuilder().build(
        Graph.from_entries(parsed_spec).compile(**parsed_spec.inputs)
    )
    (node,) = runtime.nodes.values()
    assert isinstance(node.data_spec, RetrievalData)
    return node.data_spec


def test_a_declared_key_reaches_the_node_and_a_bad_one_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _spec(monkeypatch, None).key is None
    assert _spec(monkeypatch, "case_id").key == RetrievalKey(column="case_id")
    with pytest.raises(ValueError, match="DataRetrievalOp 'Cases'"):
        _spec(monkeypatch, "case_id", "s3")


@pytest.mark.parametrize(
    ("items", "problem"),
    [
        ([_df({"case_id": {"0": "a"}}), _df({"case_id": {"0": "c"}})], None),
        ([_df({"case_id": {"0": "1", "1": 1}})], None),
        (
            [_df({"case_id": {"0": "a", "1": "a"}})],
            "repeated at row 0 of item 0 and row 1 of item 0 of this batch",
        ),
        (
            [_df({"case_id": {"0": "a"}}), _df({"case_id": {"0": "a"}})],
            "repeated at row 0 of item 0 and row 0 of item 1 of this batch",
        ),
        ([_df({"case_id": {"0": None}})], "row 0 of item 0 of this batch has no key"),
        ([_df({"other": {"0": "a"}})], "row 0 of item 0 of this batch has no key"),
        ([{"table": {"df": "not json"}}], "has no readable column table"),
    ],
)
def test_a_keyed_result_is_checked_when_it_arrives(
    items: list[dict[str, Any]], problem: str | None
) -> None:
    typed = [DataRetrievalItem.model_validate(item) for item in items]
    found = retrieval_key_problem(typed, "case_id")
    if problem is None:
        assert found is None
    else:
        assert found is not None and problem in found
