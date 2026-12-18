from dataclasses import dataclass, field

from lumilake_server.graphs import CompiledGraph
from lumilake_server.runtime.data_profile_utils import DataProfileSource
from lumilake_server.runtime.protocol import (
    HardwareRequirements,
    LumilakeRequestConfig,
    LumilakeResponse,
    WorkflowSliceMeta,
)
from lumilake_server.runtime.python_batch import BatchPlan
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.utils.queue import TSQueue


@dataclass(slots=True)
class RequestInfo:
    request_id: str

    runtime_graphs: dict[str, RuntimeGraph]
    data_profile_graphs: dict[str, RuntimeGraph]

    data_profile_sources: dict[str, list[DataProfileSource]] = field(
        default_factory=dict
    )
    hardware_requirements: HardwareRequirements | None = None
    """Per-batch hardware override mirrored from the originating
    ``LumilakeRequestConfig``. Batched items share the same hardware tuple
    because the job manager partitions by hardware."""

    member_request_ids: set[str] = field(default_factory=set)
    """The originating job (``req-*``) ids this execution batch belongs to.
    API credentials are stored per job id, so dispatch resolves them through
    these ids rather than the synthetic ``exec-*`` request id."""

    task_owner_members: dict[str, set[str]] = field(default_factory=dict)
    """Attribution of each canonical (post-dedup) node id to the member
    request ids whose pre-dedup graphs contributed it. Used to compute
    per-job usage for jobs sharing a FlowMesh workflow."""

    gpu_worker_ids: set[str] = field(default_factory=set)
    """The selected workers whose profile has a GPU, read from the same
    profiles the optimizer scheduled with. CPU nodes offer every other
    selected worker, so an idle GPU worker never takes a CPU step."""

    fuse_python_steps: bool = False
    """True when every member of the batch opted in to python-step fusion."""
    batch_python_steps: bool = False
    """True when every member of the batch opted in to cross-question batching."""

    structural_groups: list[tuple[str, ...]] = field(default_factory=list)
    """Corresponding python node groups computed for this dispatch only."""

    python_chain_map: dict[str, str] = field(default_factory=dict)
    """Interior python node id -> its chain's tail node id for this dispatch."""

    python_batch_plan: BatchPlan | None = None
    """Cross-question python grouping planned for this dispatch, if consented."""

    python_batch_map: dict[str, tuple[str, str]] = field(default_factory=dict)
    """Batched python node id -> (batch representative, lane key)."""

    # These are to be set and modified by the optimizer and processor
    runtime_graph: RuntimeGraph = field(init=False)
    data_profile_graph: RuntimeGraph = field(init=False)
    output_node_map: dict[str, tuple[str, str]] = field(init=False)
    batch_id: str = field(init=False)


class RequestHandler:
    def __init__(
        self,
        query: dict[str, RuntimeGraph],
        data_profile_graphs: dict[str, RuntimeGraph],
        dsl_graphs: dict[str, CompiledGraph],
        workflow_slices: dict[str, WorkflowSliceMeta],
        request_id: str,
        config: LumilakeRequestConfig | None = None,
    ) -> None:
        self._request_id = request_id
        self.query = query
        self.data_profile_graphs = data_profile_graphs
        self.dsl_graphs = dsl_graphs
        self.workflow_slices = workflow_slices
        self.config = (
            LumilakeRequestConfig(user_id=request_id, principal_id=request_id)
            if config is None
            else config
        )
        self._result_queue: TSQueue[LumilakeResponse] = TSQueue()

    @property
    def request_id(self) -> str:
        return self._request_id

    async def put_result(self, result: LumilakeResponse) -> None:
        await self._result_queue.put(result)

    async def get_result(self) -> LumilakeResponse:
        return await self._result_queue.get()
