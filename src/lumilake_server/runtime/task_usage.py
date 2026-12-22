"""Per-task usage collected from archived executor results, keyed by workflow,
task and attempt."""

from collections.abc import Sequence
from dataclasses import dataclass

from flowmesh.models.result import (
    AnyExecutorResult,
    APIResult,
    BaseExecutorResult,
    ClassificationResult,
    DataProfilingResult,
    DataRetrievalResult,
    EchoResult,
    GenerationUsage,
    InferenceResult,
    PythonResult,
    ServeResult,
    SSHResult,
)

from lumilake import WorkflowUsage

_NO_USAGE_RESULT_TYPES: tuple[type[AnyExecutorResult], ...] = (
    EchoResult,
    SSHResult,
    ServeResult,
    DataProfilingResult,
    DataRetrievalResult,
    PythonResult,
)


class UnknownTaskUsage:
    pass


UNKNOWN_USAGE = UnknownTaskUsage()


def task_usage_from_result(
    result: AnyExecutorResult,
) -> WorkflowUsage | None | UnknownTaskUsage:
    """Map one task result to its usage, ``None`` when it made no model call."""
    if isinstance(result, APIResult):
        if result.usage_summary is None:
            return UNKNOWN_USAGE
        return WorkflowUsage(
            prompt_tokens=result.usage_summary.prompt_tokens,
            completion_tokens=result.usage_summary.completion_tokens,
            reasoning_tokens=result.usage_summary.reasoning_tokens,
            calls=result.usage_summary.calls,
            retries=result.usage_summary.retries,
            truncated_calls=result.usage_summary.truncated_calls,
            wall_sec=result.usage_summary.wall_sec,
        )
    if isinstance(result, InferenceResult):
        if not isinstance(result.usage, GenerationUsage):
            return UNKNOWN_USAGE
        return _inference_usage(result)
    if isinstance(result, ClassificationResult):
        return _classification_usage(result)
    if isinstance(result, _NO_USAGE_RESULT_TYPES):
        return None
    if _is_skipped_task(result):
        return None
    return UNKNOWN_USAGE


def _classification_usage(
    result: ClassificationResult,
) -> WorkflowUsage | UnknownTaskUsage:
    """Map a classification result's pooling usage; the pass generates no
    completion tokens."""
    usage = result.usage
    if usage is None:
        return UNKNOWN_USAGE
    return WorkflowUsage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=0,
        reasoning_tokens=0,
        calls=usage.num_requests,
        retries=0,
        truncated_calls=0,
        wall_sec=usage.latency_sec,
    )


def _is_skipped_task(result: AnyExecutorResult) -> bool:
    """Whether a result is a condition-skipped task's bare executor result,
    the only skip signal ``GET /results/{id}`` exposes."""
    return type(result) is BaseExecutorResult and not (result.__pydantic_extra__ or {})


def _inference_usage(result: InferenceResult) -> WorkflowUsage:
    """Map an inference result; a merged parent's usage is the batch total, so
    subtract each valid embedded child's tokens and calls. The batch dispatch
    runs over one shared interval, so its latency stays on the parent alone."""
    usage = result.usage
    prompt = usage.prompt_tokens
    completion = usage.completion_tokens
    calls = usage.num_requests
    for child in result.children.values():
        if not isinstance(child, InferenceResult):
            continue
        child_usage = child.usage
        if not isinstance(child_usage, GenerationUsage):
            continue
        prompt -= child_usage.prompt_tokens
        completion -= child_usage.completion_tokens
        calls -= child_usage.num_requests
    return WorkflowUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        reasoning_tokens=0,
        calls=calls,
        retries=0,
        truncated_calls=0,
        wall_sec=usage.latency_sec,
    )


@dataclass(frozen=True, slots=True)
class TaskUsageRecord:
    """One task's mapped usage and its embedded inference child task ids."""

    usage: WorkflowUsage | None | UnknownTaskUsage
    embedded_ids: frozenset[str] = frozenset()


def task_usage_record(result: AnyExecutorResult) -> TaskUsageRecord:
    """Map one task result and keep the child task ids it embeds."""
    embedded = (
        frozenset(result.children)
        if isinstance(result, InferenceResult)
        else frozenset()
    )
    return TaskUsageRecord(task_usage_from_result(result), embedded)


def selected_usage(
    selected: Sequence[tuple[str, TaskUsageRecord]],
) -> WorkflowUsage | None | UnknownTaskUsage:
    """Sum the selected task records; an embedded member in the selection has
    its own wall time zeroed, keeping its tokens and calls. ``UNKNOWN_USAGE``
    when any selected record is unknown."""
    embedded = {child_id for _, record in selected for child_id in record.embedded_ids}
    contributions: list[WorkflowUsage] = []
    for task_id, record in selected:
        if isinstance(record.usage, UnknownTaskUsage):
            return UNKNOWN_USAGE
        if record.usage is None:
            continue
        contribution = record.usage
        if task_id in embedded:
            contribution = contribution.model_copy(update={"wall_sec": 0.0})
        contributions.append(contribution)
    return sum_usage(contributions)


def sum_usage(usages: list[WorkflowUsage]) -> WorkflowUsage:
    return WorkflowUsage(
        prompt_tokens=sum(u.prompt_tokens for u in usages),
        completion_tokens=sum(u.completion_tokens for u in usages),
        reasoning_tokens=sum(u.reasoning_tokens for u in usages),
        calls=sum(u.calls for u in usages),
        retries=sum(u.retries for u in usages),
        truncated_calls=sum(u.truncated_calls for u in usages),
        wall_sec=sum(u.wall_sec for u in usages),
    )


class TaskUsageRegistry:
    """Collected per-task usage keyed by workflow, task and attempt."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str, int], TaskUsageRecord] = {}
        self._observed_attempts: dict[tuple[str, str], int] = {}

    def record(
        self,
        workflow_id: str,
        task_id: str,
        result: AnyExecutorResult,
    ) -> None:
        """Store a task's usage under the attempt the status feed observed."""
        attempt = self._observed_attempts.get((workflow_id, task_id), 0)
        self._records[(workflow_id, task_id, attempt)] = task_usage_record(result)

    def observe_attempt(self, workflow_id: str, task_id: str, attempt: int) -> None:
        """Record the attempt the status feed reports for this task."""
        key = (workflow_id, task_id)
        observed = self._observed_attempts.get(key, 0)
        self._observed_attempts[key] = max(observed, attempt)

    def workflow_usage(
        self, workflow_id: str, task_ids: list[str]
    ) -> WorkflowUsage | None:
        """Sum the collected usage for ``task_ids``; ``None`` on any missing,
        unknown or stale (superseded-attempt) record."""
        selected: list[tuple[str, TaskUsageRecord]] = []
        for task_id in task_ids:
            attempt = self._observed_attempts.get((workflow_id, task_id), 0)
            key = (workflow_id, task_id, attempt)
            record = self._records.get(key)
            if record is None:
                return None
            selected.append((task_id, record))
        total = selected_usage(selected)
        if isinstance(total, UnknownTaskUsage):
            return None
        return total

    def forget(self, workflow_id: str) -> None:
        """Drop a released workflow's records and observed attempts."""
        for record_key in [key for key in self._records if key[0] == workflow_id]:
            del self._records[record_key]
        for task_key in [
            key for key in self._observed_attempts if key[0] == workflow_id
        ]:
            del self._observed_attempts[task_key]


_usage_registry = TaskUsageRegistry()


def task_usage_registry() -> TaskUsageRegistry:
    return _usage_registry
