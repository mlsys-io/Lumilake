from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from lumilake_server.data_specs import Message


@dataclass(slots=True)
class WorkflowSliceMeta:
    public_graph_name: str
    slice_index: int
    slice_start: int
    slice_length: int
    total_length: int
    template_hash: str
    varying_input_keys: tuple[str, ...] = ()
    whole_set: bool = False
    """True when this slice holds a template round's whole input set, whose row
    count is its own answer."""


class Priority(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class HardwareRequirements(BaseModel):
    """Per-request hardware overrides for the FlowMesh task spec.

    Any field left ``None`` falls back to the matching ``HARDWARE_*`` env
    default at dispatch time, so a partial override is well-defined.
    """

    cpu: int | None = Field(default=None, gt=0, le=1024)
    """CPU cores per worker (e.g. ``8``). Capped to prevent cross-tenant
    DoS / quota bypass; any larger request returns 422."""
    memory: str | None = Field(
        default=None, max_length=6, pattern=r"^[1-9]\d{0,3}(Ki|Mi|Gi|Ti)$"
    )
    """RAM per worker (e.g. ``"16Gi"``)."""
    gpu: int | None = Field(default=None, ge=0, le=8)
    """GPU count per worker. ``0`` means "no GPU"; the server still rejects
    workflows that contain GPU ops when ``gpu == 0``."""
    gpu_memory: str | None = Field(
        default=None, max_length=6, pattern=r"^[1-9]\d{0,3}(Ki|Mi|Gi|Ti)$"
    )
    """GPU memory per worker (e.g. ``"24Gi"``)."""
    gpu_model: str | None = Field(default=None, max_length=128)
    """GPU model substring per worker (e.g. ``"RTX 5080"``). When set, a GPU
    worker matches only if the string appears case-insensitively as a substring
    of any of its GPU device names."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class LumilakeRequestConfig(BaseModel):
    """
    Configuration object associated with a Lumilake request.
    """

    priority: Priority = Priority.MEDIUM
    """Scheduling priority for the request"""
    user_id: str = Field(min_length=1)
    """User identifier used for fair scheduling across tenants"""
    org_id: str = Field(default="default", min_length=1)
    """Organization identifier for org-scoped server-side operations"""
    principal_id: str = Field(min_length=1)
    """Principal identifier; runtime dispatch partitions by this so a single
    FlowMesh submission never spans multiple principals."""
    optimizer_type: str | None = None
    """Optimizer to use for this request. Must be a name in
    ``OPTIMIZER_TYPES`` or advertised by a loaded ``OptimizerProvider``;
    ``None`` falls back to ``LUMILAKE_DEFAULT_OPTIMIZER``."""
    hardware_requirements: HardwareRequirements | None = None
    """Per-job hardware overrides. Unset fields fall back to ``HARDWARE_*``
    env defaults. Different hardware tuples land in distinct FlowMesh
    dispatches (the job manager treats hardware as part of the partition key)."""
    chain_id: str | None = None
    """Parent job id when this request is one round of a dynamic chain; ``None``
    for a standalone job. Identifies which dynamic run this round belongs to so
    the run's rounds can be traced. The ``plas`` and ``cohort_pack`` scheduling
    policies group items by it; other policies ignore it."""
    chain_round: int = Field(default=0, ge=0)
    """Zero-based round index within the chain; ``0`` for a standalone job. The
    ``cohort_pack`` scheduling policy groups items by it."""
    record_round: int | None = Field(default=None, ge=0)
    """The zero-based round a standalone job names for its records; ``None``
    when it names none, which stores at round ``0``. A dynamic chain uses
    ``chain_round`` and ignores it."""
    store: bool = False
    """Whether the job's records are written to the per-record store."""
    reuse: bool = False
    """Whether the job keeps what the store answers. Requires ``store``."""

    @property
    def semantic_round(self) -> int:
        """The round a stored record names: one-based for a round of a dynamic
        chain or a named standalone round, ``0`` for a standalone job that
        names none."""
        if self.chain_id is not None:
            return self.chain_round + 1
        if self.record_round is not None:
            return self.record_round + 1
        return 0


class LumilakeRequest(BaseModel):
    """
    Request object to be processed by the Lumilake server.
    """

    request_id: str
    query: dict[str, Any]
    """Query for the request that contains one or more compute graphs"""
    config: LumilakeRequestConfig | None = None
    """Configuration for the request"""


PrefixKey = tuple[str, str, str, str]  # (llm_service, model, base_url, api_key)
PrefixMap = dict[PrefixKey, list[str | list[Message]]]


class LumilakeResponse(BaseModel):
    """
    Response object returned by the Lumilake server.
    """

    outputs: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Outputs grouped by graph name and output name.",
    )
    """Outputs of the request"""
    static_prefix_map: PrefixMap | None = Field(
        default=None, description="Static prefix map for cached prefixes."
    )
    """Mapping from prefix key to static prefixes used in the request"""
    dynamic_prefix_map: dict[int, PrefixMap] | None = Field(
        default=None, description="Dynamic prefix map by query index."
    )
    """Mapping from query index to prefix key to dynamic prefixes used in the request"""
    error_info: list[dict[str, Any]] | None = Field(
        default=None, description="Error details encountered during processing."
    )
    """Information of errors encountered during processing the request"""
    chat_histories: dict[str, Any] | None = Field(
        default=None, description="Chat histories metadata for output nodes."
    )
    """Chat histories metadata for output nodes (history tracking)"""


class RequestCancelledError(RuntimeError):
    """Raised when a request is cancelled before completion."""
