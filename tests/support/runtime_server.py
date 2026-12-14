import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from lumilake_hook import WorkerProfile
from lumilake_server.data_specs import DataSpecModel
from lumilake_server.runtime.capacity import FreeCapacity
from lumilake_server.runtime.job_manager.base import (
    BatchSelection,
    Job,
    WorkflowItem,
)
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import LumilakeRequestConfig
from lumilake_server.runtime.request import RequestHandler, WorkflowSliceMeta
from lumilake_server.runtime.runtime_ops import RuntimeOp
from lumilake_server.runtime.server import (
    LumilakeServer,
    LumilakeServerConfig,
    RequestState,
)
from lumilake_server.schemas.progress import JobProgress, RuntimeStatus
from lumilake_server.utils.job_storage import get_job_storage
from tests.support.runtime_graphs import build_dummy_runtime_graph


class FakeHandler:
    def __init__(self) -> None:
        self.results: list[Any] = []

    async def put_result(self, result: Any) -> None:
        self.results.append(result)


_RUNTIME_RESULT_DIRS: list[tempfile.TemporaryDirectory[str]] = []


def cleanup_runtime_result_dirs() -> None:
    while _RUNTIME_RESULT_DIRS:
        _RUNTIME_RESULT_DIRS.pop().cleanup()


class StoreStubs:
    """The record-store answers a fake server gives a route that finalizes a job:
    no reuse decisions, no refusals, and nothing to publish or drop."""

    def reuse_decisions_for_request(self, job_id: str) -> list[Any]:
        return []

    def store_refusals_for_request(self, request_id: str) -> list[Any]:
        return []

    async def publish_records_for_request(self, request_id: str) -> list[Any]:
        return []

    def drop_records_for_request(self, request_id: str) -> None:
        return None


class RecordingRuntimeManager:
    def __init__(
        self,
        *,
        cancelled: set[str] | None = None,
        status_by_request: dict[str, RuntimeStatus] | None = None,
    ) -> None:
        self.cancelled = set() if cancelled is None else set(cancelled)
        self.status_by_request = {} if status_by_request is None else status_by_request
        self._dispatch_tokens: dict[str, str | None] = {}
        self._batch_workflow_id: dict[tuple[str, str], list[str]] = {}
        self.cancel_calls: list[str] = []
        self.mark_calls: list[tuple[str, str, str]] = []
        self._result_dir = tempfile.TemporaryDirectory(prefix="lumilake-runtime-test-")
        _RUNTIME_RESULT_DIRS.append(self._result_dir)

    async def get_workers(self) -> list[str]:
        return ["worker-1"]

    async def get_worker_profile(self, worker_id: str) -> WorkerProfile:
        return WorkerProfile()

    def count_runtime_nodes(self, graphs: dict[str, Any]) -> int:
        return sum(graph.node_count for graph in graphs.values())

    def result_dir(self, request_info: Any) -> Path:
        return (
            Path(self._result_dir.name)
            / request_info.request_id
            / request_info.batch_id
        )

    def save_runtime_artifact(
        self,
        request_info: Any,
        filename: str,
        data: bytes,
        content_type: str,
    ) -> str:
        return get_job_storage().save_artifact(
            request_info.request_id,
            f"runtime/{request_info.batch_id}/{filename}",
            data,
            content_type,
        )

    def mark_batch_pending(
        self,
        request_id: str,
        batch_id: str,
        total_nodes: int,
        output_nodes: int,
    ) -> None:
        self.mark_calls.append(("pending", request_id, batch_id))

    def mark_batch_running(self, request_id: str, batch_id: str) -> None:
        self.mark_calls.append(("running", request_id, batch_id))

    def mark_batch_completed(self, request_id: str, batch_id: str) -> None:
        self.mark_calls.append(("completed", request_id, batch_id))

    def mark_batch_failed(self, request_id: str, batch_id: str) -> None:
        self.mark_calls.append(("failed", request_id, batch_id))

    async def process_request(
        self,
        request_info: Any,
        schedule: Schedule,
        worker_ids: list[str],
    ) -> dict[str, Any]:
        return {"flat_outputs": {}, "chat_histories": {}, "task_node_map": {}}

    async def get_request_status(self, request_id: str) -> RuntimeStatus | None:
        return self.status_by_request.get(request_id)

    async def cancel_request(self, request_id: str) -> None:
        self.cancel_calls.append(request_id)
        self.cancelled.add(request_id)

    def get_task_node_map(self, request_id: str, batch_id: str) -> dict[str, str]:
        return {}

    async def is_request_cancelled(self, request_id: str) -> bool:
        return request_id in self.cancelled

    def set_dispatch_token(self, request_id: str, token: str | None) -> None:
        self._dispatch_tokens[request_id] = token

    def get_dispatch_token(self, request_id: str) -> str | None:
        return self._dispatch_tokens.get(request_id)

    def clear_dispatch_token(self, request_id: str) -> None:
        self._dispatch_tokens.pop(request_id, None)

    def release_executions(self, execution_ids: set[str]) -> None:
        return None

    def release_request_task_ids(self, request_id: str) -> None:
        return None


class ArtifactRuntimeManager(RecordingRuntimeManager):
    async def process_request(
        self,
        request_info: Any,
        schedule: Schedule,
        worker_ids: list[str],
    ) -> dict[str, Any]:
        flat_outputs: dict[str, list[str]] = {}
        histories: dict[str, list[list[dict[str, str]]]] = {}
        storage = get_job_storage()
        for node_id in request_info.output_node_map:
            filename = f"{node_id}.bin"
            storage.save_artifact(
                request_info.request_id,
                filename,
                b"artifact-data",
                "application/octet-stream",
            )
            uri = f"memory://{request_info.request_id}/artifacts/{filename}"
            flat_outputs[node_id] = [uri]
            histories[node_id] = [[{"role": "assistant", "content": uri}]]
        return {
            "flat_outputs": flat_outputs,
            "chat_histories": histories,
            "task_node_map": {},
        }


def make_workflow(
    *,
    workflow_id: str,
    request_id: str,
    graph_name: str,
    public_graph_name: str,
    template_hash: str | None = None,
    dsl_inputs: dict[str, list[str]] | None = None,
    varying_input_keys: tuple[str, ...] = (),
    slice_index: int = 0,
    slice_start: int = 0,
    slice_length: int = 1,
    total_length: int = 1,
    dispatch_token: str | None = None,
) -> WorkflowItem:
    runtime_graph = build_dummy_runtime_graph(graph_name)
    compiled_graph = SimpleNamespace(
        graph=object(),
        inputs={"input": [request_id]} if dsl_inputs is None else dsl_inputs,
    )
    return WorkflowItem(
        workflow_id=workflow_id,
        request_id=request_id,
        graph_name=graph_name,
        public_graph_name=public_graph_name,
        slice_index=slice_index,
        slice_start=slice_start,
        slice_length=slice_length,
        total_length=total_length,
        template_hash=(
            f"template-{graph_name}" if template_hash is None else template_hash
        ),
        varying_input_keys=varying_input_keys,
        runtime_graph=runtime_graph,
        data_profile_graph=runtime_graph,
        dsl_graph=cast(Any, compiled_graph),
        config=LumilakeRequestConfig(user_id=request_id, principal_id=request_id),
        enqueued_at=time.time(),
        dispatch_token=dispatch_token,
    )


def make_workflow_slices_from_inputs(
    *,
    request_id: str,
    public_graph_name: str,
    entities: list[str],
    template_hash: str = "template-shared",
) -> list[WorkflowItem]:
    total = len(entities)
    return [
        make_workflow(
            workflow_id=f"{request_id}-{idx}",
            request_id=request_id,
            graph_name=f"{request_id}-g{idx}",
            public_graph_name=public_graph_name,
            template_hash=template_hash,
            dsl_inputs={"entity": [entity]},
            varying_input_keys=("entity",),
            slice_index=idx,
            slice_start=idx,
            slice_length=1,
            total_length=total,
        )
        for idx, entity in enumerate(entities)
    ]


def make_batch(workflows: list[WorkflowItem]) -> BatchSelection:
    return BatchSelection(
        workflows=workflows,
        runtime_graphs={item.workflow_id: item.runtime_graph for item in workflows},
        data_profile_graphs={
            item.workflow_id: item.data_profile_graph for item in workflows
        },
        config=LumilakeRequestConfig(user_id="batch-user", principal_id="batch-user"),
    )


def make_server() -> LumilakeServer:
    LumilakeServer._instance = None
    return LumilakeServer(
        config=LumilakeServerConfig(
            is_local=True,
            runtime_url="http://localhost:18080",
            batch_size=4,
            cpu_worker_group_size=1,
            gpu_worker_group_size=0,
            poll_interval_seconds=0.01,
        ),
    )


def attach_request_states(
    server: LumilakeServer, workflows: list[WorkflowItem]
) -> dict[str, FakeHandler]:
    handlers: dict[str, FakeHandler] = {}
    for workflow in workflows:
        handler = handlers.get(workflow.request_id)
        if handler is None:
            handler = FakeHandler()
            handlers[workflow.request_id] = handler
            server._requests[workflow.request_id] = RequestState(
                handler=cast(RequestHandler, handler),
                config=LumilakeRequestConfig(
                    user_id=workflow.request_id, principal_id=workflow.request_id
                ),
                pending_workflows=set(),
                workflow_lengths={workflow.public_graph_name: 1},
                pending_runtime_nodes_raw=0,
                ready=True,
            )
            server._progress[workflow.request_id] = JobProgress()
        state = server._requests[workflow.request_id]
        state.pending_workflows.add(workflow.workflow_id)
        state.pending_runtime_nodes_raw += workflow.runtime_graph.node_count
    return handlers


def make_runtime_op(node_id: str) -> RuntimeOp:
    return RuntimeOp(
        node_id=node_id,
        task_type="inference",
        backend="dummy",
        model="dummy-model",
        data_spec=DataSpecModel(),
        model_spec={},
        inference_spec={},
    )


def patch_capacity(server: Any, cpu_ids: list[str], gpu_ids: list[str]) -> None:
    """Feed the scheduler a fixed worker pool.

    Free capacity is the pool minus whatever is busy; total capacity is the
    whole pool, so the loop never reaches the runtime manager over HTTP.
    """

    async def _snapshot() -> FreeCapacity:
        reservations = server._worker_reservations
        limit = server.config.dispatch_queue_depth
        return FreeCapacity(
            cpu_worker_ids=tuple(w for w in cpu_ids if reservations.get(w, 0) < limit),
            gpu_worker_ids=tuple(w for w in gpu_ids if reservations.get(w, 0) < limit),
        )

    async def _total_snapshot() -> FreeCapacity:
        return FreeCapacity(
            cpu_worker_ids=tuple(cpu_ids),
            gpu_worker_ids=tuple(gpu_ids),
        )

    server._snapshot_free_capacity = _snapshot
    server._snapshot_total_capacity = _total_snapshot


async def enqueue_job(server: LumilakeServer, workflow: WorkflowItem) -> Any:
    """Enqueue one workflow item as a job and return the admitted job."""
    job = Job(
        request_id=workflow.request_id,
        runtime_graphs={workflow.graph_name: workflow.runtime_graph},
        data_profile_graphs={workflow.graph_name: workflow.data_profile_graph},
        dsl_graphs={workflow.graph_name: workflow.dsl_graph},
        workflow_slices={
            workflow.graph_name: WorkflowSliceMeta(
                public_graph_name=workflow.public_graph_name,
                slice_index=workflow.slice_index,
                slice_start=workflow.slice_start,
                slice_length=workflow.slice_length,
                total_length=workflow.total_length,
                template_hash=workflow.template_hash,
                varying_input_keys=workflow.varying_input_keys,
            )
        },
        config=workflow.config,
    )
    enqueued = await server.job_manager.enqueue(job)
    return enqueued[0]


def explode_fn(items: tuple[list[Any], ...]) -> list[dict[str, str]]:
    """A LambdaOp list-mode function that also carries the item's value."""
    return [{"value": v} for v in items[0]]


class StubResults:
    """FlowMesh results seam whose download writes a fixed payload."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.downloaded: list[tuple[str, str]] = []

    async def download_file(
        self, task_id: str, remote_path: str, local_path: Path
    ) -> None:
        self.downloaded.append((task_id, remote_path))
        Path(local_path).write_bytes(self._payload)


class StubFm:
    def __init__(self, payload: bytes) -> None:
        self.results = StubResults(payload)
