"""The schedule preview the runtime produces and the preview route answers."""

from pydantic import BaseModel, Field


class JobPreviewPayload(BaseModel):
    request_id: str = Field(description="Preview request identifier.")
    selected_workers: list[str] = Field(
        description="Workers selected for schedule generation."
    )
    worker_assignment: dict[str, list[str]] = Field(
        description="Generated schedule mapping of worker to node execution order."
    )
    runtime_graph_node_counts: dict[str, int] = Field(
        description="Per-graph runtime node counts before merge optimization."
    )
    merged_runtime_node_count: int = Field(
        description="Merged runtime node count used by optimizer."
    )
    selection_seconds: float = Field(
        description=(
            "Wall-clock seconds spent inside the transient job manager's"
            " batch-selection path (excluding the substep reported in"
            " clustering_seconds)."
        ),
    )
    clustering_seconds: float = Field(
        description=(
            "Wall-clock seconds spent in the policy's batch selection when no"
            " candidate is starved, and in the starvation path's affinity"
            " clustering when one is, during the transient batch selection."
        ),
    )
    optimization_seconds: float = Field(
        description="Wall-clock seconds spent in optimizer.generate_schedule.",
    )
