"""Whether a workflow submission needs a GPU worker."""

from pydantic import BaseModel, Field


class JobRequiresGpuPayload(BaseModel):
    requires_gpu: bool = Field(
        description="Whether any runtime node of the submission needs a GPU worker."
    )
    gpu_nodes: list[str] = Field(
        description="Runtime node ids that need a GPU worker, in graph order."
    )
