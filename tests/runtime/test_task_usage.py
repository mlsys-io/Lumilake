import pytest

from lumilake import WorkflowUsage
from lumilake_server.runtime import task_usage as tu
from tests.runtime.runtime_manager.conftest import api_result, python_result

_U = api_result(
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
    assert isinstance(tu.task_usage_from_result(_U), WorkflowUsage)
    assert isinstance(tu.task_usage_from_result(api_result()), tu.UnknownTaskUsage)
    reg = tu.TaskUsageRegistry()
    for tid, res in (("t1", _U), ("t2", _U), ("t3", python_result("x"))):
        reg.record("wf-1", tid, 0, res)
    total = reg.workflow_usage("wf-1", ["t1", "t2", "t3"])
    assert total is not None and (total.prompt_tokens, total.calls) == (8, 2)
    reg.observe_attempt("wf-1", "t1", 1)  # attempt 0 is now stale
    assert reg.workflow_usage("wf-1", ["t1"]) is None
    reg.record("wf-1", "t1", 1, _U)
    assert reg.workflow_usage("wf-1", ["t1"]) is not None


@pytest.mark.parametrize("case", ["missing", "unknown", "stale"])
def test_registry_falls_back_on_missing_unknown_or_stale(case: str) -> None:
    reg = tu.TaskUsageRegistry()
    if case == "unknown":
        reg.record("wf-1", "t1", 0, api_result())
    elif case == "stale":
        reg.record("wf-1", "t1", 0, _U)
        reg.observe_attempt("wf-1", "t1", 1)
    assert reg.workflow_usage("wf-1", ["t1"]) is None
