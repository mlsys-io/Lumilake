import pytest
from flowmesh.models.result import ResultEnvelope

from lumilake_server.runtime.task_usage import (
    TaskUsageRegistry,
    UnknownTaskUsage,
    selected_usage,
    sum_usage,
    task_usage_record,
)
from tests.runtime.runtime_manager.conftest import api_result, python_result

_API_WITH_USAGE = api_result(
    usage_summary=dict(
        prompt_tokens=4,
        completion_tokens=2,
        reasoning_tokens=0,
        calls=1,
        retries=0,
        truncated_calls=0,
        wall_sec=0.5,
    )
)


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


def test_usage_mapping_and_zero_based_attempts() -> None:
    registry = TaskUsageRegistry()
    registry.record("wf-1", "t1", _API_WITH_USAGE)
    registry.observe_attempt("wf-1", "t1", 1)  # attempt 0 is now stale
    assert registry.workflow_usage("wf-1", ["t1"]) is None
    registry.record("wf-1", "t1", _API_WITH_USAGE)
    assert registry.workflow_usage("wf-1", ["t1"]) is not None


@pytest.mark.parametrize("case", ["missing", "unknown"])
def test_registry_falls_back_on_missing_or_unknown(case: str) -> None:
    registry = TaskUsageRegistry()
    if case == "unknown":
        registry.record("wf-1", "t1", api_result())
    assert registry.workflow_usage("wf-1", ["t1"]) is None


def test_selected_usage_zeroes_only_embedded_members_without_changing_tokens() -> None:
    lead = _inference(
        _gen(100, 200, 4, 10.0),
        children={
            "c1": {"task_type": "inference", "usage": _gen(30, 50, 1, 8.0)},
            "c2": {"task_type": "inference", "usage": _gen(10, 20, 1, 8.0)},
        },
    )
    child1 = _inference(_gen(30, 50, 1, 8.0))
    child2 = _inference(_gen(10, 20, 1, 8.0))
    selected = [
        ("lead", task_usage_record(lead)),
        ("c1", task_usage_record(child1)),
        ("c2", task_usage_record(child2)),
        ("skip", task_usage_record(python_result("x"))),
    ]
    total = selected_usage(selected)
    assert total is not None
    assert (total.prompt_tokens, total.completion_tokens, total.calls) == (100, 200, 4)
    assert total.wall_sec == 10.0
    alone = selected_usage([("lead", task_usage_record(lead))])
    assert alone is not None and (alone.wall_sec, alone.calls) == (10.0, 2)
    first = selected_usage([("c1", task_usage_record(child1))])
    assert first is not None and (first.wall_sec, first.calls) == (8.0, 1)
    child_first = selected_usage(
        [("c1", task_usage_record(child1)), ("lead", task_usage_record(lead))]
    )
    assert child_first is not None and child_first.wall_sec == 10.0
    assert isinstance(
        selected_usage([("u", task_usage_record(api_result()))]), UnknownTaskUsage
    )
    only_skip = selected_usage([("skip", task_usage_record(python_result("x")))])
    assert only_skip == sum_usage([])


def test_registry_hit_zeroes_embedded_members_and_keeps_stale_attempt_separate() -> (
    None
):
    registry = TaskUsageRegistry()
    lead = _inference(
        _gen(100, 200, 4, 10.0),
        children={
            "c1": {"task_type": "inference", "usage": _gen(30, 50, 1, 8.0)},
            "c2": {"task_type": "inference", "usage": _gen(10, 20, 1, 8.0)},
        },
    )
    registry.record("wf-1", "lead", lead)
    registry.record("wf-1", "c1", _inference(_gen(30, 50, 1, 8.0)))
    registry.record("wf-1", "c2", _inference(_gen(10, 20, 1, 8.0)))
    total = registry.workflow_usage("wf-1", ["lead", "c1", "c2"])
    assert total is not None and total.wall_sec == 10.0
    # A superseded lead is a different attempt; its new children don't leak.
    registry.observe_attempt("wf-1", "lead", 1)
    assert registry.workflow_usage("wf-1", ["lead", "c1", "c2"]) is None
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
    assert new_total is not None and (new_total.prompt_tokens, new_total.wall_sec) == (
        60,
        10.0,
    )
