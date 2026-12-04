"""Message models for job workflow and log payloads, shared by the server and
the SDK: the server answers with these models and the SDK parses them back."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class LogEvent(BaseModel):
    """Structured log event fields."""

    model_config = ConfigDict(from_attributes=True)

    ts: str | None = None
    workflow_id: str | None = None
    task_id: str | None = None
    worker_id: str | None = None
    node_id: str | None = None
    level: str | None = None
    stream: str | None = None
    source: str | None = None
    message: str | None = None
    fields: dict[str, Any] | None = None


class LogEntry(BaseModel):
    """One log line plus the cursor it advances past."""

    cursor: str = Field(description="Opaque pagination cursor for this entry.")
    event: LogEvent = Field(description="Structured log event fields.")


class LogQueryResponse(BaseModel):
    """A single page of workflow logs, oldest-first."""

    job_id: str = Field(description="Job identifier.")
    workflow_id: str = Field(description="FlowMesh workflow identifier.")
    entries: list[LogEntry] = Field(
        default_factory=list,
        description="Log entries returned for this page, oldest-first.",
    )
    next_cursor: str | None = Field(
        default=None,
        description="Cursor to pass as ``after`` to fetch newer entries.",
    )
    prev_cursor: str | None = Field(
        default=None,
        description="Cursor to pass as ``before`` to fetch older entries.",
    )


class WorkflowUsage(BaseModel):
    """Token usage summed over a workflow's task results."""

    prompt_tokens: int = Field(description="Prompt token count.")
    completion_tokens: int = Field(description="Completion token count.")
    reasoning_tokens: int = Field(description="Reasoning token count.")
    calls: int = Field(description="Number of model calls.")
    retries: int = Field(description="Number of retried calls.")
    truncated_calls: int = Field(description="Number of truncated calls.")
    wall_sec: float = Field(description="Wall-clock seconds.")


class JobWorkflowInfo(BaseModel):
    """Summary of one FlowMesh workflow associated with a job."""

    workflow_id: str = Field(description="FlowMesh workflow identifier.")
    status: str = Field(description="FlowMesh workflow status.")
    submitted_at: str | None = Field(
        default=None, description="ISO timestamp when the workflow was submitted."
    )
    task_count: int | None = Field(
        default=None, description="Total number of tasks in the workflow."
    )
    succeeded_count: int | None = Field(
        default=None, description="Number of succeeded tasks."
    )
    failed_count: int | None = Field(
        default=None, description="Number of failed tasks."
    )
    usage: WorkflowUsage | None = Field(
        default=None, description="Token usage summed over the workflow's task results."
    )
