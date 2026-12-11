"""The stored shape of a job: its record, its lifecycle status and its summary."""

import datetime as dt
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from lumilake_server.runtime.protocol import LumilakeResponse
from lumilake_server.schemas.dispatch import WorkflowDispatch
from lumilake_server.schemas.io import IOLocation
from lumilake_server.schemas.progress import JobProgress


class JobStatus(StrEnum):
    """A job's lifecycle status."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


JOB_STATUS_DESCRIPTION = (
    "Job lifecycle status: `pending` (queued), `running` (executing), "
    "`completed` (finished successfully), `failed` (finished with error), "
    "`cancelled` (cancelled before completion)."
)


class JobRefPayload(BaseModel):
    job_id: str = Field(description="Job identifier.")
    status: JobStatus = Field(description=JOB_STATUS_DESCRIPTION)


class JobListItem(JobRefPayload):
    """The job fields a listing row, a stored summary and a status answer share."""

    submitted_at: dt.datetime = Field(description="Submission timestamp.")
    started_at: dt.datetime | None = Field(default=None, description="Start timestamp.")
    finished_at: dt.datetime | None = Field(
        default=None, description="Finish timestamp."
    )
    optimization_seconds: float | None = Field(
        default=None,
        description="Accumulated optimizer scheduling time in seconds.",
    )
    selection_seconds: float | None = Field(
        default=None,
        description=(
            "Accumulated job-manager batch-selection time in seconds, excluding"
            " the substep reported in clustering_seconds."
        ),
    )
    clustering_seconds: float | None = Field(
        default=None,
        description=(
            "Accumulated time in seconds spent in the policy's batch selection"
            " when no candidate is starved, and in the starvation path's"
            " affinity clustering when one is, attributed to this request as"
            " its share of the batches it participated in."
        ),
    )
    error: str | None = Field(
        default=None,
        description="Error message, if any.",
    )


TERMINAL_JOB_STATUSES: frozenset[JobStatus] = frozenset(
    {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}
)

IO_LOCATION_ADAPTER: TypeAdapter[IOLocation] = TypeAdapter(IOLocation)


class JobRecord(BaseModel):
    """One job's stored fields, each already its parsed type."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: JobStatus
    submitted_at: str
    inputs: dict[str, dict[str, list[str]]]
    output_location: dict[str, IOLocation]
    org_id: str = "default"
    user_id: str = "local"
    seed: int = 0
    started_at: str | None = None
    finished_at: str | None = None
    optimization_seconds: float | None = None
    selection_seconds: float | None = None
    clustering_seconds: float | None = None
    error: str | None = None
    progress: JobProgress = Field(default_factory=JobProgress)
    terminal_usage_finalized: bool = False
    result: LumilakeResponse | None = None
    folder_inputs: dict[str, str] = Field(default_factory=dict)
    trace_ids: list[str] = Field(default_factory=list)
    job_task_ids: dict[str, list[str]] = Field(default_factory=dict)
    workflow_dispatches: list[WorkflowDispatch] = Field(default_factory=list)
    parent_job_id: str | None = None
    child_job_ids: list[str] = Field(default_factory=list)
    lumid_job_id: str | None = None

    @field_validator("output_location")
    @classmethod
    def _has_a_location(cls, value: dict[str, IOLocation]) -> dict[str, IOLocation]:
        if not value:
            raise ValueError("output_location is required")
        return value


class JobSummary(JobListItem):
    """One listing row as storage keeps it, with its owner and parent."""

    org_id: str
    user_id: str
    parent_job_id: str | None = None

    model_config = ConfigDict(extra="forbid")
