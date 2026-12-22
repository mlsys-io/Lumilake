import pytest
from flowmesh.models.result import ResultEnvelope

from lumilake_server.runtime.task_usage import (
    TaskUsageRegistry,
    UnknownTaskUsage,
    WorkflowUsage,
    selected_usage,
    task_usage_record,
)
from tests.runtime.runtime_manager.conftest import api_result, python_result


def _inference(usage: dict, children: dict | None = None):
    payload: dict = {"task_type": "inference", "usage": usage}
    if children:
        payload["children"] = children
    return ResultEnvelope.model_validate({"task_id": "t", "result": payload}).result


def _gen(prompt: int, completion: int, calls: int, latency: float) -> dict:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "num_requests": calls,
        "latency_sec": latency,
    }


@pytest.mark.parametrize("case", ["missing", "unknown"])
def test_registry_falls_back_on_missing_or_unknown(case: str) -> None:
    registry = TaskUsageRegistry()
    if case == "unknown":
        registry.record("wf-1", "t1", api_result())
    assert registry.workflow_usage("wf-1", ["t1"]) is None


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("lead-alone", (70, 150, 3, 10.0)),
        ("child-alone", (30, 50, 1, 8.0)),
        ("child-first", (100, 200, 4, 10.0)),
        ("skipped-only", (0, 0, 0, 0.0)),
        ("unknown", None),
    ],
)
def test_selected_usage_sums_and_zeroes_embedded_wall(
    case: str, expected: tuple[int, int, int, float] | None
) -> None:
    lead = _inference(
        _gen(100, 200, 4, 10.0),
        children={"c1": {"task_type": "inference", "usage": _gen(30, 50, 1, 8.0)}},
    )
    child = _inference(_gen(30, 50, 1, 8.0))
    lead_record = ("lead", task_usage_record(lead))
    child_record = ("c1", task_usage_record(child))
    cases = {
        "lead-alone": [lead_record],
        "child-alone": [child_record],
        "child-first": [child_record, lead_record],
        "skipped-only": [("skip", task_usage_record(python_result("x")))],
        "unknown": [("u", task_usage_record(api_result()))],
    }
    total = selected_usage(cases[case])
    if expected is None:
        assert isinstance(total, UnknownTaskUsage)
        return
    assert isinstance(total, WorkflowUsage)
    assert (
        total.prompt_tokens,
        total.completion_tokens,
        total.calls,
        total.wall_sec,
    ) == expected


def test_registry_hit_keeps_superseded_lead_separate() -> None:
    registry = TaskUsageRegistry()
    lead = _inference(
        _gen(100, 200, 4, 10.0),
        children={"c1": {"task_type": "inference", "usage": _gen(30, 50, 1, 8.0)}},
    )
    registry.record("wf-1", "lead", lead)
    registry.record("wf-1", "c1", _inference(_gen(30, 50, 1, 8.0)))
    registry.observe_attempt("wf-1", "lead", 1)
    assert registry.workflow_usage("wf-1", ["lead", "c1"]) is None
    registry.record(
        "wf-1",
        "lead",
        _inference(
            _gen(60, 130, 2, 10.0),
            children={"c3": {"task_type": "inference", "usage": _gen(5, 5, 1, 8.0)}},
        ),
    )
    registry.record("wf-1", "c3", _inference(_gen(5, 5, 1, 8.0)))
    new_total = registry.workflow_usage("wf-1", ["lead", "c3"])
    assert isinstance(new_total, WorkflowUsage)
    assert (new_total.prompt_tokens, new_total.wall_sec) == (60, 10.0)
