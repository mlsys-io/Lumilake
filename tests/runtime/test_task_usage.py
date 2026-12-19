import pytest

from lumilake import WorkflowUsage
from lumilake_server.runtime.task_usage import (
    TaskUsageRegistry,
    UnknownTaskUsage,
    task_usage_from_result,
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


def test_usage_mapping_and_zero_based_attempts() -> None:
    assert isinstance(task_usage_from_result(_API_WITH_USAGE), WorkflowUsage)
    assert isinstance(task_usage_from_result(api_result()), UnknownTaskUsage)
    registry = TaskUsageRegistry()
    for task_id, result in (
        ("t1", _API_WITH_USAGE),
        ("t2", _API_WITH_USAGE),
        ("t3", python_result("x")),
    ):
        registry.record("wf-1", task_id, 0, result)
    total = registry.workflow_usage("wf-1", ["t1", "t2", "t3"])
    assert total is not None and (total.prompt_tokens, total.calls) == (8, 2)
    registry.observe_attempt("wf-1", "t1", 1)  # attempt 0 is now stale
    assert registry.workflow_usage("wf-1", ["t1"]) is None
    registry.record("wf-1", "t1", 1, _API_WITH_USAGE)
    assert registry.workflow_usage("wf-1", ["t1"]) is not None


@pytest.mark.parametrize("case", ["missing", "unknown", "stale"])
def test_registry_falls_back_on_missing_unknown_or_stale(case: str) -> None:
    registry = TaskUsageRegistry()
    if case == "unknown":
        registry.record("wf-1", "t1", 0, api_result())
    elif case == "stale":
        registry.record("wf-1", "t1", 0, _API_WITH_USAGE)
        registry.observe_attempt("wf-1", "t1", 1)
    assert registry.workflow_usage("wf-1", ["t1"]) is None
