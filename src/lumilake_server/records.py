"""The stored shape of a job: its record, its lifecycle status and its summary."""

import datetime as dt
from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from lumilake_server.runtime.protocol import LumilakeResponse
from lumilake_server.schemas.dispatch import WorkflowDispatch
from lumilake_server.schemas.io import IOLocation
from lumilake_server.schemas.progress import JobProgress
from lumilake_server.schemas.record import OpDecision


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


@dataclass
class JobRecord:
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
    progress: JobProgress = field(default_factory=JobProgress)
    terminal_usage_finalized: bool = False
    result: LumilakeResponse | None = None
    folder_inputs: dict[str, str] = field(default_factory=dict)
    trace_ids: list[str] = field(default_factory=list)
    job_task_ids: dict[str, list[str]] = field(default_factory=dict)
    workflow_dispatches: list[WorkflowDispatch] = field(default_factory=list)
    parent_job_id: str | None = None
    child_job_ids: list[str] = field(default_factory=list)
    lumid_job_id: str | None = None
    store: bool = False
    reuse: bool = False
    round: int | None = None
    """The zero-based round a standalone job names for its records; ``None``
    when it names none. A dynamic run's records take their chain round."""
    reuse_decisions: list[OpDecision] = field(default_factory=list)
    """The reuse plan's per-op decisions, empty when the job did not reuse."""

    def __post_init__(self) -> None:
        if not self.output_location:
            raise ValueError("output_location is required")
        self.progress = JobProgress.model_validate(self.progress)
        if self.result is not None:
            self.result = LumilakeResponse.model_validate(self.result)
        self.workflow_dispatches = [
            WorkflowDispatch.model_validate(row) for row in self.workflow_dispatches
        ]
        self.reuse_decisions = [
            OpDecision.model_validate(row) for row in self.reuse_decisions
        ]
        self.output_location = {
            key: IO_LOCATION_ADAPTER.validate_python(loc)
            for key, loc in self.output_location.items()
        }


class JobSummary(JobListItem):
    """One listing row as storage keeps it, with its owner and parent."""

    org_id: str
    user_id: str
    parent_job_id: str | None = None

    model_config = ConfigDict(extra="forbid")
