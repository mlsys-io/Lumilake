import pytest
from flowmesh.models.result import AnyExecutorResult
from pydantic import TypeAdapter

from lumilake_server.runtime.task_usage import (
    TaskUsageRegistry,
    UnknownTaskUsage,
    sum_usage,
    task_usage_from_result,
)
from tests.runtime.runtime_manager.conftest import api_result

_RESULT_ADAPTER: TypeAdapter[AnyExecutorResult] = TypeAdapter(AnyExecutorResult)


def test_api_result_with_usage_is_collected() -> None:
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "reasoning_tokens": 1,
        "calls": 2,
        "retries": 1,
        "truncated_calls": 0,
        "wall_sec": 1.5,
    }
    result = api_result(usage_summary=usage)

    mapped = task_usage_from_result(result)

    assert mapped is not None
    assert not isinstance(mapped, UnknownTaskUsage)
    assert mapped.prompt_tokens == 10
    assert mapped.calls == 2


def test_api_result_without_usage_is_unknown() -> None:
    assert isinstance(task_usage_from_result(api_result()), UnknownTaskUsage)


def test_python_result_is_no_usage() -> None:
    result = _RESULT_ADAPTER.validate_python({"task_type": "python", "exit_code": 0})
    assert task_usage_from_result(result) is None


def test_registry_sums_collected_tasks_for_a_workflow() -> None:
    registry = TaskUsageRegistry()
    usage = {
        "prompt_tokens": 4,
        "completion_tokens": 2,
        "reasoning_tokens": 0,
        "calls": 1,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 0.5,
    }
    registry.record("wf-1", "t1", 1, api_result(usage_summary=usage))
    registry.record("wf-1", "t2", 1, api_result(usage_summary=usage))

    total = registry.workflow_usage("wf-1", ["t1", "t2"])

    assert total is not None
    assert total.model_dump() == {
        "prompt_tokens": 8,
        "completion_tokens": 4,
        "reasoning_tokens": 0,
        "calls": 2,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 1.0,
    }


@pytest.mark.parametrize("case", ["missing", "unknown", "stale"])
def test_registry_returns_none_on_missing_unknown_or_stale(case: str) -> None:
    registry = TaskUsageRegistry()
    usage = {
        "prompt_tokens": 4,
        "completion_tokens": 2,
        "reasoning_tokens": 0,
        "calls": 1,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 0.5,
    }
    if case == "unknown":
        registry.record("wf-1", "t1", 1, api_result())
    elif case == "stale":
        registry.record("wf-1", "t1", 1, api_result(usage_summary=usage))
        registry.observe_attempt("wf-1", "t1", 2)

    assert registry.workflow_usage("wf-1", ["t1"]) is None


def test_registry_keeps_attempts_distinct() -> None:
    registry = TaskUsageRegistry()
    usage = {
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "reasoning_tokens": 0,
        "calls": 1,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 0.1,
    }
    registry.record("wf-1", "t1", 1, api_result(usage_summary=usage))
    registry.record("wf-1", "t1", 2, api_result(usage_summary=usage))
    registry.observe_attempt("wf-1", "t1", 2)
    assert registry.workflow_usage("wf-1", ["t1"]) == sum_usage(
        [task_usage_from_result(api_result(usage_summary=usage))]  # type: ignore[list-item]
    )
