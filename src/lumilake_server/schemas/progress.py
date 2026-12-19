from enum import StrEnum

from flowmesh.models.common import TaskStatus
from pydantic import BaseModel, ConfigDict, Field, field_validator

from lumilake import WorkflowUsage


class ProgressDetails(BaseModel):
    succeeded: int = Field(default=0, description="Succeeded count.")
    failed: int = Field(default=0, description="Failed count.")
    pending: int = Field(default=0, description="Pending count.")
    dispatched: int = Field(default=0, description="Dispatched count.")

    @field_validator("succeeded", "failed", "pending", "dispatched", mode="before")
    @classmethod
    def _coerce_none_to_zero(cls, value: int | None) -> int:
        return 0 if value is None else value


class ProgressStep(BaseModel):
    completed: bool = Field(default=False, description="Whether the step completed.")
    details: ProgressDetails | None = Field(
        default=None, description="Optional status breakdown for the step."
    )


class BatchNodeStats(ProgressDetails):
    """A batch's node status breakdown: a step's four status counts and a total."""

    model_config = ConfigDict(extra="allow")

    total: int = Field(default=0, description="Total node count.")

    @field_validator("total", mode="before")
    @classmethod
    def _coerce_total_to_zero(cls, value: int | None) -> int:
        return 0 if value is None else value


class BatchStatus(StrEnum):
    """A batch's status as FlowMesh reports it."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class BatchProgressEntry(BaseModel):
    batch_id: str = Field(description="Batch identifier.")
    status: BatchStatus = Field(
        description=(
            "Batch status from FlowMesh: `PENDING`, `RUNNING`, `COMPLETED`, "
            "or `FAILED`."
        )
    )
    nodes: BatchNodeStats = Field(description="Node status breakdown.")
    elapsed_time: float | None = Field(
        default=None, description="Elapsed time in seconds."
    )


class ChainStatus(BaseModel):
    """One fused python chain as a grouped observation of its physical task."""

    members: list[str] = Field(description="Chain member node ids, head first.")
    status: TaskStatus = Field(description="FlowMesh status of the chain's task.")
    member_reached: str | None = Field(
        default=None, description="Chain member the task reached, when known."
    )


class OverallProgress(BaseModel):
    total_nodes: int = Field(default=0, description="Total nodes observed.")
    completed_nodes: int = Field(default=0, description="Completed node count.")
    physical_total_nodes: int = Field(
        default=0, description="Physical FlowMesh task count."
    )
    physical_completed_nodes: int = Field(
        default=0, description="Completed physical task count."
    )
    percentage: float = Field(default=0.0, description="Overall completion percent.")
    total_inputs: int = Field(default=0, description="Total input item count.")
    completed_inputs: int = Field(default=0, description="Completed input item count.")
    raw_nodes: int = Field(default=0, description="Raw runtime node count.")
    flowmesh_nodes: int = Field(default=0, description="FlowMesh node count.")
    total_nodes_runtime: int = Field(default=0, description="Total runtime nodes.")
    pending_runtime_nodes_raw: int = Field(
        default=0, description="Runtime nodes pending batch aggregation (raw)."
    )
    processing_runtime_nodes_raw: int = Field(
        default=0, description="Runtime nodes currently being processed (raw)."
    )
    processing_runtime_nodes_optimized: int = Field(
        default=0, description="Runtime nodes currently being processed (optimized)."
    )
    processed_runtime_nodes_raw: int = Field(
        default=0, description="Runtime nodes already processed (raw)."
    )
    processed_runtime_nodes_optimized: int = Field(
        default=0, description="Runtime nodes already processed (optimized)."
    )

    @field_validator(
        "total_nodes_runtime",
        "physical_total_nodes",
        "physical_completed_nodes",
        "total_inputs",
        "completed_inputs",
        "raw_nodes",
        "flowmesh_nodes",
        "pending_runtime_nodes_raw",
        "processing_runtime_nodes_raw",
        "processing_runtime_nodes_optimized",
        "processed_runtime_nodes_raw",
        "processed_runtime_nodes_optimized",
        mode="before",
    )
    @classmethod
    def _coerce_none_to_zero(cls, value: int | None) -> int:
        return 0 if value is None else value


class BatchProgress(BaseModel):
    total: int = Field(default=0, description="Total batch count.")
    completed: int = Field(default=0, description="Completed batch count.")
    running: int = Field(default=0, description="Running batch count.")
    pending: int = Field(default=0, description="Pending batch count.")
    failed: int = Field(default=0, description="Failed batch count.")
    batches: list[BatchProgressEntry] = Field(
        default_factory=list, description="Per-batch progress entries."
    )
    overall_progress: OverallProgress = Field(
        default_factory=OverallProgress, description="Overall progress aggregation."
    )
    chains: list[ChainStatus] = Field(
        default_factory=list, description="Fused python chains observed in batches."
    )
    eta_seconds: float | None = Field(
        default=None, description="Estimated time remaining in seconds."
    )


class RuntimeStatus(BaseModel):
    """The progress a request has reached in the runtime.

    A step is absent when the runtime has not reported it, so a reader applies
    only the steps that exist and keeps its own value for the rest.
    """

    data_probing: ProgressStep | None = Field(
        default=None, description="Data profiling step, when the request profiles."
    )
    execution: ProgressStep | None = Field(
        default=None, description="Execution step, when the request has batches."
    )
    outputs: ProgressStep | None = Field(
        default=None, description="Output step, when the request has batches."
    )
    batch_progress: BatchProgress | None = Field(
        default=None, description="Batch progress aggregated over the request."
    )


class JobProgress(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    queuing: ProgressStep = Field(default_factory=ProgressStep)
    query_parsing: ProgressStep = Field(
        default_factory=ProgressStep, alias="query parsing"
    )
    data_probing: ProgressStep = Field(
        default_factory=ProgressStep, alias="data probing"
    )
    execution: ProgressStep = Field(default_factory=ProgressStep)
    outputs: ProgressStep = Field(default_factory=ProgressStep)
    batch_progress: BatchProgress = Field(default_factory=BatchProgress)
    usage: WorkflowUsage | None = Field(
        default=None, description="Token usage summed over the job's task results."
    )

    def apply_status(self, status: RuntimeStatus) -> None:
        if status.data_probing is not None:
            self.data_probing = status.data_probing
        if status.execution is not None:
            self.execution = status.execution
        if status.outputs is not None:
            self.outputs = status.outputs
        if status.batch_progress is not None:
            self.batch_progress = status.batch_progress
