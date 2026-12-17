"""Per-task usage accounting shared by the runtime manager and the job routes.

A task's usage is read from the executor result the runtime manager already
retrieved to archive it, keyed by workflow, task and attempt, so the terminal
usage can sum collected entries without re-fetching results.
"""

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
from pydantic import BaseModel, ConfigDict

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


class TaskUsageKey(BaseModel):
    """Identifies one task attempt whose usage was collected."""

    model_config = ConfigDict(frozen=True)

    workflow_id: str
    task_id: str
    attempt: int = 1


class TaskUsageRecord(BaseModel):
    """The usage one task attempt reported, or that it is unavailable."""

    key: TaskUsageKey
    usage: WorkflowUsage | None = None
    unknown: bool = False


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
    if is_skipped_task(result):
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


def is_skipped_task(result: AnyExecutorResult) -> bool:
    """Whether a result is a condition-skipped task's bare executor result,
    the only skip signal ``GET /results/{id}`` exposes."""
    return type(result) is BaseExecutorResult and not (result.__pydantic_extra__ or {})


def _inference_usage(result: InferenceResult) -> WorkflowUsage:
    """Map an inference result; a merged parent's usage is the batch total, so
    subtract the children's shares, which are fetched on their own."""
    usage = result.usage
    prompt = usage.prompt_tokens
    completion = usage.completion_tokens
    calls = usage.num_requests
    wall_sec = usage.latency_sec
    for child in result.children.values():
        if not isinstance(child, InferenceResult):
            continue
        child_usage = child.usage
        if not isinstance(child_usage, GenerationUsage):
            continue
        prompt -= child_usage.prompt_tokens
        completion -= child_usage.completion_tokens
        calls -= child_usage.num_requests
        wall_sec -= child_usage.latency_sec
    return WorkflowUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        reasoning_tokens=0,
        calls=calls,
        retries=0,
        truncated_calls=0,
        wall_sec=wall_sec,
    )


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
        self._records: dict[TaskUsageKey, TaskUsageRecord] = {}
        self._observed_attempts: dict[tuple[str, str], int] = {}

    def record(
        self,
        workflow_id: str,
        task_id: str,
        attempt: int,
        result: AnyExecutorResult,
    ) -> TaskUsageRecord:
        key = TaskUsageKey(workflow_id=workflow_id, task_id=task_id, attempt=attempt)
        contribution = task_usage_from_result(result)
        record = TaskUsageRecord(
            key=key,
            usage=contribution if isinstance(contribution, WorkflowUsage) else None,
            unknown=isinstance(contribution, UnknownTaskUsage),
        )
        self._records[key] = record
        observed = self._observed_attempts.get((workflow_id, task_id), 1)
        self._observed_attempts[(workflow_id, task_id)] = max(observed, attempt)
        return record

    def observe_attempt(self, workflow_id: str, task_id: str, attempt: int) -> None:
        """Record the attempt the status feed reports for this task."""
        key = (workflow_id, task_id)
        observed = self._observed_attempts.get(key, 1)
        self._observed_attempts[key] = max(observed, attempt)

    def get(
        self, workflow_id: str, task_id: str, attempt: int
    ) -> TaskUsageRecord | None:
        return self._records.get(
            TaskUsageKey(workflow_id=workflow_id, task_id=task_id, attempt=attempt)
        )

    def workflow_usage(
        self, workflow_id: str, task_ids: list[str]
    ) -> WorkflowUsage | None:
        """Sum the collected usage for ``task_ids``; ``None`` on any missing,
        unknown or stale (superseded-attempt) record."""
        contributions: list[WorkflowUsage] = []
        for task_id in task_ids:
            attempt = self._observed_attempts.get((workflow_id, task_id), 1)
            record = self.get(workflow_id, task_id, attempt)
            if record is None or record.unknown:
                return None
            if record.usage is not None:
                contributions.append(record.usage)
        return sum_usage(contributions)

    def clear(self) -> None:
        self._records.clear()
        self._observed_attempts.clear()


_usage_registry = TaskUsageRegistry()


def task_usage_registry() -> TaskUsageRegistry:
    return _usage_registry
