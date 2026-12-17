import pytest
from flowmesh.models.result import AnyExecutorResult
from pydantic import TypeAdapter

from lumilake import WorkflowUsage
from lumilake_server.runtime.task_usage import (
    TaskUsageRegistry,
    UnknownTaskUsage,
    task_usage_from_result,
)
from tests.runtime.runtime_manager.conftest import api_result

_API_USAGE = {
    "prompt_tokens": 4,
    "completion_tokens": 2,
    "reasoning_tokens": 0,
    "calls": 1,
    "retries": 0,
    "truncated_calls": 0,
    "wall_sec": 0.5,
}


def test_result_usage_mapping() -> None:
    mapped = task_usage_from_result(api_result(usage_summary=_API_USAGE))
    assert isinstance(mapped, WorkflowUsage) and mapped.prompt_tokens == 4
    assert isinstance(task_usage_from_result(api_result()), UnknownTaskUsage)
    python = TypeAdapter(AnyExecutorResult).validate_python(
        {"task_type": "python", "exit_code": 0}
    )
    assert task_usage_from_result(python) is None


def test_registry_sums_owned_tasks_within_attempt() -> None:
    registry = TaskUsageRegistry()
    registry.record("wf-1", "t1", 1, api_result(usage_summary=_API_USAGE))
    registry.record("wf-1", "t2", 1, api_result(usage_summary=_API_USAGE))
    total = registry.workflow_usage("wf-1", ["t1", "t2"])
    assert total is not None and total.model_dump() == {
        "prompt_tokens": 8,
        "completion_tokens": 4,
        "reasoning_tokens": 0,
        "calls": 2,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 1.0,
    }


@pytest.mark.parametrize("case", ["missing", "unknown", "stale"])
def test_registry_falls_back_on_missing_unknown_or_stale(case: str) -> None:
    registry = TaskUsageRegistry()
    if case == "unknown":
        registry.record("wf-1", "t1", 1, api_result())
    elif case == "stale":
        registry.record("wf-1", "t1", 1, api_result(usage_summary=_API_USAGE))
        registry.observe_attempt("wf-1", "t1", 2)
    assert registry.workflow_usage("wf-1", ["t1"]) is None
