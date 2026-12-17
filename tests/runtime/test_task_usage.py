import pytest

from lumilake import WorkflowUsage
from lumilake_server.runtime.task_usage import (
    TaskUsageRegistry,
    UnknownTaskUsage,
    task_usage_from_result,
)
from tests.runtime.runtime_manager.conftest import api_result

_USAGE = dict(
    prompt_tokens=4,
    completion_tokens=2,
    reasoning_tokens=0,
    calls=1,
    retries=0,
    truncated_calls=0,
    wall_sec=0.5,
)


def test_usage_mapping_and_registry() -> None:
    mapped = task_usage_from_result(api_result(usage_summary=_USAGE))
    assert isinstance(mapped, WorkflowUsage) and mapped.prompt_tokens == 4
    assert isinstance(task_usage_from_result(api_result()), UnknownTaskUsage)
    registry = TaskUsageRegistry()
    registry.record("wf-1", "t1", 1, api_result(usage_summary=_USAGE))
    registry.record("wf-1", "t2", 1, api_result(usage_summary=_USAGE))
    total = registry.workflow_usage("wf-1", ["t1", "t2"])
    assert total is not None and (total.prompt_tokens, total.calls) == (8, 2)


@pytest.mark.parametrize("case", ["missing", "unknown", "stale"])
def test_registry_falls_back_on_missing_unknown_or_stale(case: str) -> None:
    registry = TaskUsageRegistry()
    if case == "unknown":
        registry.record("wf-1", "t1", 1, api_result())
    elif case == "stale":
        registry.record("wf-1", "t1", 1, api_result(usage_summary=_USAGE))
        registry.observe_attempt("wf-1", "t1", 2)
    assert registry.workflow_usage("wf-1", ["t1"]) is None
