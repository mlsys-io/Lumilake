"""Pydantic schemas for the schedule protocol endpoint.

Field names are the canonical wire contract; remote implementations must match exactly.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, field_serializer

from lumilake_hook import DataProfileResultRow, WorkerProfile
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.sensitive import redact_sensitive


class ScheduleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph: RuntimeGraph
    worker_names: list[str]
    worker_profiles: Mapping[str, WorkerProfile]
    data_profile_results: Mapping[str, Sequence[DataProfileResultRow]] | None = None
    optimizer_type: str = "halo"

    @field_serializer("graph")
    def _redact_graph(self, graph: RuntimeGraph) -> dict[str, Any]:
        """The remote optimizer withholds credentials the placement never reads
        and internal markers its schema does not know."""
        payload = graph.model_dump(mode="json")
        for node in payload["nodes"].values():
            node.pop("reuse", None)
            if node["task_type"] != "python":
                continue
            data_spec = node["data_spec"]
            data_spec.pop("memo", None)
            data_spec.pop("timeout_omitted", None)
            data_spec.pop("partition", None)
            for entry in data_spec.get("plan", []):
                entry.pop("branch", None)
        return redact_sensitive(payload)


class ScheduleResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker_assignment: dict[str, list[str]]


class OptimizerListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    types: list[str]


__all__ = [
    "OptimizerListResponse",
    "ScheduleRequest",
    "ScheduleResponse",
]
