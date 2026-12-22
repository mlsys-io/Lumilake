import asyncio
import copy
import hashlib
import importlib
import inspect
import json
import math
import multiprocessing as mp
import queue
import time
import traceback
from collections import defaultdict
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractAsyncContextManager, contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, ClassVar, Self

import lumid_hooks
import yaml
from flowmesh.exceptions import APIError
from pydantic import BaseModel, ConfigDict, Field, model_validator

import lumilake_server.hooks as server_hooks
from lumilake import WorkflowUsage, envs
from lumilake.log import (
    Logger,
    LogLevel,
    init_child_logger,
    log_on_exception_async,
)
from lumilake_hook import DataProfileResultRow, WorkerProfile
from lumilake_server.common import InputRef, project_input_values
from lumilake_server.data_specs import (
    PYTHON_TASK_TYPE,
    DataSpecModel,
    ListData,
    LiteralColumn,
    PythonData,
    RetrievalParam,
)
from lumilake_server.graphs import CompiledGraph, Graph
from lumilake_server.hooks.security import runtime_token_var
from lumilake_server.ops import DataRetrievalOp, RowwiseChatOp
from lumilake_server.parser.common import ParsedGraph
from lumilake_server.runtime.capacity import FreeCapacity
from lumilake_server.runtime.data_profile_utils import (
    DataProfileSource,
    collect_data_profile,
)
from lumilake_server.runtime.flowmesh_client import close_current_loop_http_client
from lumilake_server.runtime.job_manager import (
    DEFAULT_QUANTUMS,
    AbortReason,
    BaseJobManager,
    BatchSelection,
    Job,
    PriorityJobManager,
    WorkflowItem,
    create_job_manager,
)
from lumilake_server.runtime.optimizer import create_optimizer
from lumilake_server.runtime.optimizer.base import BaseOptimizer, Schedule
from lumilake_server.runtime.protocol import (
    HardwareRequirements,
    LumilakeRequest,
    LumilakeRequestConfig,
    LumilakeResponse,
    Priority,
    RequestCancelledError,
)
from lumilake_server.runtime.python_step import WHOLE_RESULT_LAMBDA_WORDS
from lumilake_server.runtime.request import (
    RequestHandler,
    RequestInfo,
    WorkflowSliceMeta,
)
from lumilake_server.runtime.row_execution import (
    RowExecution,
    require_no_row_repeats,
)
from lumilake_server.runtime.row_journal import ManifestService, RowJournal
from lumilake_server.runtime.row_placement import (
    compute_row_placements,
    graph_requires_gpu,
    row_plan_gated_nodes,
    row_plan_gpu_utilizations,
)
from lumilake_server.runtime.row_services import RowServiceOwner
from lumilake_server.runtime.runtime_graph import (
    RuntimeGraph,
    RuntimeGraphBuilder,
    RuntimeOp,
    make_chunk_group_key,
)
from lumilake_server.runtime.runtime_manager import (
    DataCredential,
    FlowmeshRuntimeManager,
    _sanitize_flowmesh_api_error,
    resolve_cpu,
    resolve_memory,
)
from lumilake_server.runtime.sensitive import redact_secrets_in_text
from lumilake_server.runtime.utils.loop import AsyncEventLoop
from lumilake_server.runtime.utils.queue import TSQueue
from lumilake_server.runtime.worker_capability import (
    SessionLane,
    cpu_required_task_types,
    format_memory_bytes,
    gpu_worker_can_run,
    holds_gpu_utilizations,
    python_step_session_lane,
    python_steps_gpu_requests,
    requires_cpu_worker,
    session_limits_admit,
    session_memory_bytes,
)
from lumilake_server.schemas.dispatch import WorkflowDispatch
from lumilake_server.schemas.preview import JobPreviewPayload
from lumilake_server.schemas.progress import (
    BatchProgress,
    BatchProgressEntry,
    JobProgress,
    OverallProgress,
    ProgressDetails,
    ProgressStep,
    RuntimeStatus,
)
from lumilake_server.utils.job_storage import get_job_storage
from lumilake_server.utils.lumid_data_client import data_token_var
from lumilake_server.utils.utils import (
    async_runner,
    parse_memory_to_bytes,
    stop_async_runner,
    unique_id,
)

_ListSpecWriter = Callable[[list[Any], bool], None]


def _empty_runtime_graph() -> RuntimeGraph:
    """A node-less graph used when data profiling is disabled.

    The job manager indexes ``data_profile_graphs`` by the same keys as
    ``runtime_graphs``, so the placeholder keeps the key sets aligned while
    profiling is skipped entirely.
    """
    return RuntimeGraph(nodes={}, node_order=[], output_node_map={})


def _param_list_writer(param: RetrievalParam, data: ListData) -> _ListSpecWriter:
    """Write a rewritten list back into a retrieval param's typed spec."""

    def write(items: list[Any], grouped: bool) -> None:
        update: dict[str, Any] = {"items": items}
        if grouped:
            update["grouped"] = True
        param.data = data.model_copy(update=update)

    return write


def _column_list_writer(column: LiteralColumn, data: ListData) -> _ListSpecWriter:
    """Write a rewritten list back into a rowwise column's typed spec."""

    def write(items: list[Any], grouped: bool) -> None:
        update: dict[str, Any] = {"items": items}
        if grouped:
            update["grouped"] = True
        column.data = data.model_copy(update=update)

    return write


@dataclass(slots=True)
class PlanCacheEntry:
    data_profile_results: dict[str, list[DataProfileResultRow]]
    schedule: Schedule


@dataclass(slots=True)
class RequestState:
    handler: RequestHandler
    config: LumilakeRequestConfig
    pending_workflows: set[str]
    outputs: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    chat_histories: dict[str, dict[str, list[Any]]] = field(default_factory=dict)
    output_buffers: dict[str, dict[str, list[str | None]]] = field(default_factory=dict)
    chat_history_buffers: dict[str, dict[str, list[Any | None]]] = field(
        default_factory=dict
    )
    workflow_lengths: dict[str, int] = field(default_factory=dict)
    error_info: list[dict[str, Any]] | None = None
    task_node_map: dict[str, dict[str, str]] = field(default_factory=dict)
    plan_cache: dict[str, PlanCacheEntry] = field(default_factory=dict)
    pending_runtime_nodes_raw: int = 0
    processing_runtime_nodes_raw: int = 0
    processing_runtime_nodes_optimized: int = 0
    processed_runtime_nodes_raw: int = 0
    processed_runtime_nodes_optimized: int = 0
    optimization_seconds: float = 0.0
    selection_seconds: float = 0.0
    clustering_seconds: float = 0.0
    workflow_dispatches: list[WorkflowDispatch] = field(default_factory=list)
    batch_node_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    total_input_items: int = 0
    completed_input_items_success: int = 0
    successful_workflow_ids: set[str] = field(default_factory=set)
    list_lambda_outputs: dict[str, set[str]] = field(default_factory=dict)
    own_row_count_outputs: dict[str, set[str]] = field(default_factory=dict)
    row_chat_prompt_tokens: int = 0
    row_chat_completion_tokens: int = 0
    ready: bool = False


@dataclass(slots=True)
class ExecutionBatchContext:
    execution_request_id: str
    batch_id: str
    request_ids: tuple[str, ...]
    workflow_ids: tuple[str, ...]


_subprocess_logger = init_child_logger("OptimizerSubprocess")


async def _resolve_subprocess_install(install: Any) -> Any:
    installed = install()
    if isinstance(installed, AbstractAsyncContextManager):
        return await installed.__aenter__()
    if inspect.isawaitable(installed):
        return await installed
    return installed


def _install_plugins_sync() -> None:
    """Run each plugin's ``install()`` inside the spawned subprocess so
    optimizer types and other hook contributions are visible during scheduling.

    Supports sync, awaitable, and async-context-manager install shapes.
    ``__aexit__`` is not invoked so registrations persist for the subprocess
    lifetime.

    Returned bindings ARE now registered via ``hooks.register()``, including
    OptimizerProviders. Plugins that only mutate global registries from the
    install() body still work; bindings-return plugins also work. If
    ``install()`` returns ``None`` or a value that does not satisfy
    ``HookBindings``, the value is silently skipped (backward-compatible with
    side-effect-only plugins)."""
    for plugin_name in envs.LUMILAKE_PLUGINS:
        try:
            module = importlib.import_module(plugin_name)
        except Exception as exc:
            _subprocess_logger.error("plugin %r import failed: %s", plugin_name, exc)
            continue
        install = module.__dict__.get("install")
        if not callable(install):
            _subprocess_logger.warning(
                "plugin %r has no install(); skipping", plugin_name
            )
            continue
        try:
            bindings = asyncio.run(_resolve_subprocess_install(install))
        except Exception as exc:
            _subprocess_logger.error("plugin %r install() failed: %s", plugin_name, exc)
            continue
        if bindings is not None and isinstance(bindings, lumid_hooks.HookBindings):
            try:
                server_hooks.register(bindings)
            except Exception as exc:
                _subprocess_logger.warning(
                    "plugin %r bindings registration failed: %s", plugin_name, exc
                )
                continue
        elif bindings is not None:
            _subprocess_logger.warning(
                "plugin %r install() returned %r which does not satisfy HookBindings;"
                " skipping registration",
                plugin_name,
                type(bindings).__name__,
            )
        _subprocess_logger.info("plugin %r installed", plugin_name)


def _optimizer_subprocess_entry(
    optimizer_type: str,
    runtime_graph: Any,
    selected_workers: list[str],
    worker_profiles: dict[str, WorkerProfile],
    data_profile_results: dict[str, list[DataProfileResultRow]],
    result_queue: Any,
    bearer_token: str | None = None,
) -> None:
    try:
        if bearer_token is not None:
            runtime_token_var.set(bearer_token)
        _install_plugins_sync()
        optimizer = create_optimizer(optimizer_type=optimizer_type)
        schedule = optimizer.generate_schedule(
            runtime_graph,
            selected_workers,
            worker_profiles,
            data_profile_results,
        )
        result_queue.put(
            {
                "ok": True,
                "schedule": schedule,
            }
        )
    except Exception as exc:
        result_queue.put(
            {
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


class LumilakeServerError(Exception):
    pass


class RuntimeExecutionError(Exception):
    """The runtime backend failed while executing a batch.

    Raised only for the backend execution itself, so failures in the work
    around it (planning, result handling, bookkeeping) are told apart from
    runtime work that may be partly or fully done.
    """

    def __init__(self, cause: Exception) -> None:
        super().__init__(str(cause))
        self.cause = cause


class LumilakeServerConfig(BaseModel):
    """Configuration for Lumilake logical optimizer server."""

    model_config = ConfigDict(extra="forbid")

    server_host: str | None = Field(default=None, alias="host")
    server_port: int | None = Field(default=None, alias="port")
    is_local: bool = False
    runtime_url: str | None = None
    batch_size: int = envs.LUMILAKE_OPTIMIZER_BATCH_SIZE
    batch_accumulation_seconds: float = envs.LUMILAKE_BATCH_ACCUMULATION_SECONDS
    cpu_worker_group_size: int = Field(
        default=envs.LUMILAKE_CPU_WORKER_GROUP_SIZE, ge=0
    )
    gpu_worker_group_size: int = Field(
        default=envs.LUMILAKE_GPU_WORKER_GROUP_SIZE, ge=0
    )
    queue_quantums: dict[Priority, int] | None = None
    starvation_limit: int = envs.LUMILAKE_STARVATION_LIMIT
    poll_interval_seconds: float = envs.LUMILAKE_POLL_INTERVAL_SECONDS
    capacity_aware_selection: bool = envs.LUMILAKE_CAPACITY_AWARE_SELECTION
    dispatch_queue_depth: int = envs.LUMILAKE_DISPATCH_QUEUE_DEPTH

    @model_validator(mode="after")
    def _needs_a_worker_group(self) -> Self:
        if self.cpu_worker_group_size == 0 and self.gpu_worker_group_size == 0:
            raise ValueError(
                "At least one of cpu_worker_group_size or gpu_worker_group_size must"
                " be > 0"
            )
        return self

    @model_validator(mode="after")
    def _server_address(self) -> Self:
        if self.is_local:
            self.server_host = self.server_port = None
        else:
            self.server_host = self.server_host or envs.LUMILAKE_SERVER_HOST
            self.server_port = self.server_port or envs.LUMILAKE_SERVER_PORT
        return self

    @property
    def host(self) -> str:
        """Hostname of the Lumilake server."""
        if self.server_host is None:
            raise ValueError("Host is not set")
        return self.server_host

    @property
    def port(self) -> int:
        """Port of the Lumilake server."""
        if self.server_port is None:
            raise ValueError("Port is not set")
        return self.server_port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


class LumilakeServer:
    _instance: ClassVar[Self | None] = None

    def __init__(
        self,
        config: LumilakeServerConfig | None = None,
        logger: Logger | None = None,
        log_level: LogLevel | None = None,
    ) -> None:
        self.logger: Logger = init_child_logger("Server", logger, log_level)
        if self.__class__._instance is not None:
            self.logger.warning(
                "Server instance already exists. "
                "You may want to use LumilakeServer.get_instance() instead."
            )
        else:
            self.__class__._instance = self

        self.config = LumilakeServerConfig() if config is None else config

        boot_optimizer = create_optimizer(logger=self.logger)
        if not isinstance(boot_optimizer, BaseOptimizer):
            raise RuntimeError(
                f"LUMILAKE_DEFAULT_OPTIMIZER={envs.LUMILAKE_DEFAULT_OPTIMIZER!r} "
                "must resolve to a BaseOptimizer in OPTIMIZER_TYPES at boot; "
                f"got {type(boot_optimizer).__name__}. Provider-advertised "
                "optimizer types are per-job only."
            )
        self.optimizer: BaseOptimizer = boot_optimizer

        # Initialize job manager and runtime manager
        self.job_manager: BaseJobManager = create_job_manager(
            optimizer=self.optimizer,
            quantums=self.config.queue_quantums,
            starvation_limit=self.config.starvation_limit,
            cpu_worker_group_size=self.config.cpu_worker_group_size,
            gpu_worker_group_size=self.config.gpu_worker_group_size,
            worker_meets_hardware=self._worker_meets_hardware,
            capacity_aware_selection=self.config.capacity_aware_selection,
            logger=self.logger,
        )
        # FlowmeshRuntimeManager reads orchestrator URL + token from envs directly
        # via lumilake_server.runtime.flowmesh_client; no need to pass them here.
        self.runtime_manager: FlowmeshRuntimeManager = FlowmeshRuntimeManager(
            logger=self.logger,
        )
        self._runtime_builder = RuntimeGraphBuilder(logger=self.logger)

        self._event_loop: AsyncEventLoop[RequestHandler, None, None] | None = None
        self._scheduler_task: asyncio.Task[Any] | None = None
        self._inflight_tasks: set[asyncio.Task[Any]] = set()
        self._worker_lock = asyncio.Lock()
        self._worker_reservations: defaultdict[str, int] = defaultdict(int)
        self._capacity_changed = asyncio.Event()
        self._optimizer_lock = asyncio.Lock()

        self._requests: dict[str, RequestState] = {}
        self._execution_contexts: dict[str, ExecutionBatchContext] = {}
        self._request_execution_ids: dict[str, set[str]] = {}
        self._request_execution_history_ids: dict[str, set[str]] = {}
        self._unreleased_execution_members: dict[str, set[str]] = {}

        self._progress: dict[str, JobProgress] = {}
        self._optimizer_type = envs.LUMILAKE_DEFAULT_OPTIMIZER

    @property
    def is_started(self) -> bool:
        return self._event_loop is not None and self._event_loop.is_started()

    @property
    def busy_workers(self) -> set[str]:
        """Workers carrying at least one in-flight batch."""
        return set(self._worker_reservations)

    def start(self) -> None:
        async def inner(event_loop: AsyncEventLoop) -> None:
            self.logger.info("Starting logical optimizer server...")
            await event_loop.start()
            if self._scheduler_task is None or self._scheduler_task.done():
                self._scheduler_task = asyncio.create_task(self._scheduler_loop())
            self.logger.info("Server started.")

        if self._event_loop is not None and self._event_loop.is_started():
            self.logger.warning("Server has already been started.")
            return
        self._event_loop = AsyncEventLoop(
            handler_func=self.handle_request, in_channel=TSQueue()
        )
        async_runner().run(inner(self._event_loop))

    def close(self) -> None:
        async def inner(event_loop: AsyncEventLoop) -> None:
            # Cancel all active tasks before shutting down
            self.logger.info("Cancelling all active tasks...")

            if self._scheduler_task is not None:
                self._scheduler_task.cancel()

            for task in list(self._inflight_tasks):
                task.cancel()

            for execution_request_id in list(self._execution_contexts.keys()):
                try:
                    await self.runtime_manager.cancel_request(execution_request_id)
                except Exception:
                    self.logger.warning(
                        "Failed to cancel execution request %s",
                        execution_request_id,
                        exc_info=True,
                    )

            # Cancel tasks for all active requests
            for request_id in list(self._requests.keys()):
                try:
                    await self.runtime_manager.cancel_request(request_id)
                except Exception:
                    self.logger.warning(
                        "Failed to cancel request %s", request_id, exc_info=True
                    )
            try:
                from lumilake_server.routes import jobs as job_routes

                await job_routes.mark_running_jobs_failed("server shutdown")
            except Exception:
                self.logger.warning(
                    "Failed to mark running jobs as failed during shutdown",
                    exc_info=True,
                )

            # Drain cancelled in-flight tasks (and the scheduler) so their
            # pending httpx requests complete before the shared client is
            # torn down — otherwise they fail with "client has been closed".
            pending: list[asyncio.Task] = list(self._inflight_tasks)
            if self._scheduler_task is not None:
                pending.append(self._scheduler_task)
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

            try:
                await close_current_loop_http_client()
            except Exception:
                self.logger.warning(
                    "Failed to close runtime-loop httpx client", exc_info=True
                )

            event_loop.loop_task.cancel()
            self.logger.info("Terminating server...")
            await event_loop.stop()
            self.logger.info("Server terminated.")
            self.__class__._instance = None

        if self._event_loop is None or not self._event_loop.is_started():
            self.logger.warning("Server has not been started.")
            return
        if self._event_loop.is_stopped():
            self.logger.warning("Server is already stopped.")
            return

        async_runner().run(inner(self._event_loop))
        stop_async_runner()
        self._event_loop = None

    def __del__(self) -> None:
        if self._event_loop is not None:
            self.close()

    async def get_request_status(
        self,
        request_id: str,
    ) -> RuntimeStatus | None:
        """Get the current status of a request by its ID, ``None`` when unknown."""
        if request_id not in self._progress:
            return None
        execution_ids = sorted(
            self._request_execution_ids.get(request_id, set())
            | self._request_execution_history_ids.get(request_id, set())
        )
        runtime_statuses: list[RuntimeStatus] = []
        if execution_ids:
            for execution_id in execution_ids:
                status = await self.runtime_manager.get_request_status(execution_id)
                if status is not None:
                    runtime_statuses.append(status)
        else:
            status = await self.runtime_manager.get_request_status(request_id)
            if status is not None:
                runtime_statuses.append(status)
        status = self._merge_runtime_statuses(runtime_statuses)
        state = self._requests.get(request_id)
        if state is not None:
            batch_progress = status.batch_progress or BatchProgress()
            overall = batch_progress.overall_progress
            overall.total_nodes_runtime = (
                state.processing_runtime_nodes_optimized
                + state.processed_runtime_nodes_optimized
            )
            total_inputs = max(0, int(state.total_input_items))
            completed_inputs = max(0, int(state.completed_input_items_success))
            overall.total_inputs = total_inputs
            overall.completed_inputs = (
                min(completed_inputs, total_inputs)
                if total_inputs > 0
                else completed_inputs
            )
            overall.pending_runtime_nodes_raw = state.pending_runtime_nodes_raw
            overall.processing_runtime_nodes_raw = state.processing_runtime_nodes_raw
            overall.processing_runtime_nodes_optimized = (
                state.processing_runtime_nodes_optimized
            )
            overall.processed_runtime_nodes_raw = state.processed_runtime_nodes_raw
            overall.processed_runtime_nodes_optimized = (
                state.processed_runtime_nodes_optimized
            )
            percentage = (
                overall.completed_nodes / overall.total_nodes_runtime * 100
                if overall.total_nodes_runtime > 0
                else 0.0
            )
            overall.percentage = min(100.0, max(0.0, percentage))
            status.batch_progress = batch_progress
        return status

    @staticmethod
    def _merge_step(steps: Sequence[ProgressStep | None]) -> ProgressStep | None:
        """Fold one step's copies into one, or ``None`` when no status has it."""
        present = [step for step in steps if step is not None]
        if not present:
            return None
        merged = ProgressDetails()
        has_details = False
        for step in present:
            if step.details is None:
                continue
            has_details = True
            merged.succeeded += step.details.succeeded
            merged.failed += step.details.failed
            merged.pending += step.details.pending
            merged.dispatched += step.details.dispatched
        return ProgressStep(
            completed=all(step.completed for step in present),
            details=merged if has_details else None,
        )

    @classmethod
    def _merge_runtime_statuses(
        cls, statuses: Sequence[RuntimeStatus]
    ) -> RuntimeStatus:
        """Fold the statuses of one request's executions into one status."""
        batch_entries: list[BatchProgressEntry] = []
        batch_total = 0
        batch_completed = 0
        batch_running = 0
        batch_pending = 0
        batch_failed = 0
        total_nodes = 0
        completed_nodes = 0
        raw_nodes = 0
        flowmesh_nodes = 0
        eta_values: list[float] = []
        for status in statuses:
            if status.batch_progress is None:
                continue
            batch_total += status.batch_progress.total
            batch_completed += status.batch_progress.completed
            batch_running += status.batch_progress.running
            batch_pending += status.batch_progress.pending
            batch_failed += status.batch_progress.failed
            batch_entries.extend(status.batch_progress.batches)
            total_nodes += status.batch_progress.overall_progress.total_nodes
            completed_nodes += status.batch_progress.overall_progress.completed_nodes
            raw_nodes += status.batch_progress.overall_progress.raw_nodes
            flowmesh_nodes += status.batch_progress.overall_progress.flowmesh_nodes
            if status.batch_progress.eta_seconds is not None:
                eta_values.append(status.batch_progress.eta_seconds)

        batch_progress = None
        if batch_entries:
            batch_progress = BatchProgress(
                total=batch_total,
                completed=batch_completed,
                running=batch_running,
                pending=batch_pending,
                failed=batch_failed,
                batches=sorted(batch_entries, key=lambda entry: entry.batch_id),
                overall_progress=OverallProgress(
                    total_nodes=total_nodes,
                    completed_nodes=completed_nodes,
                    percentage=(
                        round(completed_nodes / total_nodes * 100, 1)
                        if total_nodes > 0
                        else 0.0
                    ),
                    raw_nodes=raw_nodes,
                    flowmesh_nodes=flowmesh_nodes,
                ),
                eta_seconds=max(eta_values) if eta_values else None,
            )

        return RuntimeStatus(
            data_probing=cls._merge_step([status.data_probing for status in statuses]),
            execution=cls._merge_step([status.execution for status in statuses]),
            outputs=cls._merge_step([status.outputs for status in statuses]),
            batch_progress=batch_progress,
        )

    def trace_ids_for_request(self, request_id: str) -> list[str]:
        """FlowMesh workflow ids submitted under this lumilake request.

        A lumilake request fans out into one or more execution batches —
        each ``execution_request_id`` keys an entry in the runtime manager's
        ``_batch_workflow_id`` map. Resolve through the request → execution
        index first, then collect the FM workflow ids from each execution.

        Called from the FastAPI event loop; ``runtime_manager._batch_workflow_id``
        is mutated on the runtime's ``_AsyncRunner`` thread, so snapshot via
        ``.copy()`` before iterating.
        """
        execution_ids = self._request_execution_ids.get(
            request_id, set()
        ) | self._request_execution_history_ids.get(request_id, set())
        batch_snapshot = self.runtime_manager._batch_workflow_id.copy()
        return list(
            {wf for (rid, _), wf in batch_snapshot.items() if rid in execution_ids}
        )

    def task_ids_for_request(self, request_id: str) -> dict[str, list[str]]:
        """Owned FlowMesh task ids per workflow id for this job.

        Computed at dispatch time from the dedup mapping and stored alongside
        ``_batch_workflow_id``; used to restrict per-job usage to the job's own
        tasks when several jobs share one FlowMesh workflow.
        """
        return self.runtime_manager.task_ids_for_request(request_id)

    def row_chat_usage_for_request(self, request_id: str) -> WorkflowUsage:
        """The per-row chat token totals this job's gathers charged."""
        state = self._requests.get(request_id)
        if state is None:
            return WorkflowUsage(
                prompt_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                calls=0,
                retries=0,
                truncated_calls=0,
                wall_sec=0.0,
            )
        return WorkflowUsage(
            prompt_tokens=state.row_chat_prompt_tokens,
            completion_tokens=state.row_chat_completion_tokens,
            reasoning_tokens=0,
            calls=0,
            retries=0,
            truncated_calls=0,
            wall_sec=0.0,
        )

    def release_request_workflows(self, request_id: str) -> None:
        """Drop the runtime manager's per-batch FM workflow id entries for
        this request once ``trace_ids`` have been persisted to JobStorage. An
        execution shared by several requests is dropped once all of them are
        released."""
        execution_ids = self._request_execution_ids.get(
            request_id, set()
        ) | self._request_execution_history_ids.get(request_id, set())
        released: set[str] = set()
        for execution_id in execution_ids:
            members = self._unreleased_execution_members.get(execution_id)
            if members is not None:
                members.discard(request_id)
                if members:
                    continue
                self._unreleased_execution_members.pop(execution_id)
            released.add(execution_id)
        if released:
            self.runtime_manager.release_executions(released)
        self.runtime_manager.release_request_task_ids(request_id)
        self.runtime_manager.clear_dispatch_token(request_id)

    def optimization_seconds_for_request(self, request_id: str) -> float | None:
        state = self._requests.get(request_id)
        if state is None:
            return None
        return float(state.optimization_seconds)

    def selection_seconds_for_request(self, request_id: str) -> float | None:
        state = self._requests.get(request_id)
        if state is None:
            return None
        return float(state.selection_seconds)

    def clustering_seconds_for_request(self, request_id: str) -> float | None:
        state = self._requests.get(request_id)
        if state is None:
            return None
        return state.clustering_seconds

    def workflow_dispatches_for_request(
        self, request_id: str
    ) -> list[WorkflowDispatch]:
        """Snapshot the request's dispatch rows, each with its FlowMesh id if known."""
        state = self._requests.get(request_id)
        if state is None:
            return []
        known = self.runtime_manager._batch_workflow_id.copy()
        rows: list[WorkflowDispatch] = []
        for row in state.workflow_dispatches:
            if row.flowmesh_workflow_id is None:
                workflow_id = known.get((row.execution_request_id, row.batch_id))
                if workflow_id is not None:
                    row = row.model_copy(update={"flowmesh_workflow_id": workflow_id})
            rows.append(row)
        return rows

    @staticmethod
    def _api_credential_digest(credential: str | None) -> str | None:
        """Hex digest of the caller-supplied API credential, never the secret."""
        if credential is None:
            return None
        return hashlib.sha256(credential.encode("utf-8")).hexdigest()

    @staticmethod
    def _data_credential_digest(credential: DataCredential | None) -> str | None:
        """Hex digest of a lum.id/data job credential, never the token."""
        if credential is None:
            return None
        material = f"{credential.url}\n{credential.token}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @log_on_exception_async()
    async def handle_request(self, request: RequestHandler, _) -> None:
        """
        Core request handler for workload processing with background batching.
        """
        # Initialize progress tracking for this request
        progress = JobProgress()
        progress.query_parsing.completed = True
        self._progress[request.request_id] = progress

        self.logger.info(
            "Queueing request %s with %d graphs",
            request.request_id,
            len(request.query),
        )
        self.logger.info(
            "Splitting request %s into %d workflows for queueing",
            request.request_id,
            len(request.query),
        )

        if not request.query:
            await request.put_result(
                LumilakeResponse(outputs={}, error_info=None, chat_histories={})
            )
            return

        if request.dsl_graphs is None:
            raise RuntimeError("DSL graphs are required before queueing")

        config = request.config
        pending_runtime_nodes_raw = sum(
            graph.node_count for graph in request.query.values()
        )
        workflow_lengths: dict[str, int] = {}
        for graph_name, slice_meta in request.workflow_slices.items():
            current = workflow_lengths.get(slice_meta.public_graph_name, 0)
            workflow_lengths[slice_meta.public_graph_name] = max(
                current,
                slice_meta.total_length,
            )
            if graph_name not in request.query:
                raise RuntimeError(
                    f"Missing runtime graph for workflow slice {graph_name}"
                )
        state = RequestState(
            handler=request,
            config=config,
            pending_workflows=set(),
            workflow_lengths=workflow_lengths,
            pending_runtime_nodes_raw=pending_runtime_nodes_raw,
            total_input_items=sum(
                max(0, int(length)) for length in workflow_lengths.values()
            ),
        )
        self._requests[request.request_id] = state

        data_credential = self.runtime_manager.get_data_credential(request.request_id)
        job = Job(
            request_id=request.request_id,
            runtime_graphs=request.query,
            data_profile_graphs=request.data_profile_graphs,
            dsl_graphs=request.dsl_graphs,
            workflow_slices=request.workflow_slices,
            config=config,
            dispatch_token=self.runtime_manager.get_dispatch_token(request.request_id),
            api_credential_digest=self._api_credential_digest(
                self.runtime_manager.get_api_credential(request.request_id)
            ),
            data_credential_digest=self._data_credential_digest(data_credential),
            data_token=data_credential.token if data_credential is not None else None,
            requires_gpu={
                graph_name: graph_requires_gpu(runtime_graph)
                for graph_name, runtime_graph in request.query.items()
            },
        )
        enqueued = await self.job_manager.enqueue(job)
        for item in enqueued:
            state.pending_workflows.add(item.workflow_id)

        self._progress[request.request_id].queuing.completed = True
        state.ready = True

    async def _scheduler_loop(self) -> None:
        while True:
            try:
                await self.job_manager.wait_for_work()
                self._capacity_changed.clear()
                free = await self._snapshot_free_capacity()
                if free.is_empty():
                    # No idle workers at all. `wait_for_work` above already
                    # guarantees the queue is non-empty, so waiting on new work
                    # would return instantly and spin. Wait on capacity release
                    # (edge-triggered, bounded) instead.
                    await self._wait_capacity()
                    continue
                await self._maybe_wait_for_batch_accumulation(free)
                if self.config.capacity_aware_selection:
                    total = await self._snapshot_total_capacity()
                    doomed = await self.job_manager.permanently_unsatisfiable(total)
                    if doomed:
                        await self._fail_unplaceable_batch(doomed)
                        # The queue may now be empty; loop back to wait for work
                        # or re-snapshot rather than proceeding to select.
                        continue
                select_start = time.perf_counter()
                reservation = await self.job_manager.reserve_batch(
                    self.config.batch_size,
                    capacity=free if self.config.capacity_aware_selection else None,
                )
                select_elapsed = time.perf_counter() - select_start
                if reservation is None:
                    # No eligible partition: work is queued but no capacity can
                    # run it. Wait on capacity release (bounded), not on the
                    # non-empty queue, so the loop does not spin.
                    await self._wait_capacity()
                    continue
                committed = False
                released = False
                claimed_workers: list[str] | None = None
                try:
                    batch = reservation.selection
                    workers = await self._try_claim_workers(batch, free)
                    if workers is None:
                        await self.job_manager.abort_reservation(
                            reservation, reason=AbortReason.CAPACITY
                        )
                        released = True
                        # Capacity was insufficient or the claim lost a race;
                        # wait for a release rather than spinning.
                        await self._wait_capacity()
                        continue
                    claimed_workers = workers
                    await self.job_manager.commit_reservation(reservation)
                    committed = True
                    member_request_ids = {item.request_id for item in batch.workflows}
                    selection_only_elapsed = max(
                        0.0, select_elapsed - batch.clustering_seconds
                    )
                    self._record_job_manager_time(
                        member_request_ids=member_request_ids,
                        selection_seconds=selection_only_elapsed,
                        clustering_seconds=batch.clustering_seconds,
                    )
                    gpu_group_size = (
                        self.config.gpu_worker_group_size
                        if self._batch_requires_gpu(batch)
                        else 0
                    )
                    self.logger.info(
                        "Dispatching batch (size=%d) to workers %s "
                        "(cpu_group_size=%d gpu_group_size=%d)",
                        len(batch.workflows),
                        workers,
                        self.config.cpu_worker_group_size,
                        gpu_group_size,
                    )
                    task = asyncio.create_task(self._run_batch(workers, batch))
                    self._inflight_tasks.add(task)
                    task.add_done_callback(self._inflight_tasks.discard)
                finally:
                    if not committed and not released:
                        # Either commit raised (workers claimed but never
                        # dispatched) or an earlier step failed. Release any
                        # claimed workers so they do not stay busy forever.
                        if claimed_workers:
                            await self._release_workers(claimed_workers)
                        try:
                            await self.job_manager.abort_reservation(reservation)
                        except Exception:
                            self.logger.exception(
                                "Failed to abort reservation after scheduler error"
                            )
            except asyncio.CancelledError:
                return
            except Exception:
                self.logger.exception("Scheduler loop encountered an error")
                await asyncio.sleep(self.config.poll_interval_seconds)

    async def _snapshot_free_capacity(self) -> FreeCapacity:
        """Snapshot workers with dispatch depth left, split by GPU class.

        Workers carrying no batch come before workers that already carry one,
        so a batch lands on a free worker whenever one is eligible.
        """
        idle_workers = await self.runtime_manager.get_workers()
        limit = self.config.dispatch_queue_depth
        async with self._worker_lock:
            reservations = self._worker_reservations
            available = [w for w in idle_workers if reservations.get(w, 0) < limit]
            committed = [
                worker
                for worker, count in reservations.items()
                if 0 < count < limit and worker not in available
            ]
            # Read the sort keys under the lock so releases cannot reorder it.
            depth = {w: reservations.get(w, 0) for w in available + committed}
        if committed:
            # Offer a committed worker only where FlowMesh can take queued work.
            dispatchable = set(await self.runtime_manager.get_dispatchable_workers())
            available.extend(w for w in committed if w in dispatchable)
        available.sort(key=depth.__getitem__)
        cpu_worker_ids: list[str] = []
        gpu_worker_ids: list[str] = []
        profiles: dict[str, WorkerProfile] = {}
        for candidate in available:
            try:
                profile = await self.runtime_manager.get_worker_profile(candidate)
            except Exception:
                self.logger.warning(
                    "Failed to fetch worker profile for %s; skipping",
                    candidate,
                    exc_info=True,
                )
                continue
            profiles[candidate] = profile
            if profile.has_gpu:
                gpu_worker_ids.append(candidate)
            else:
                cpu_worker_ids.append(candidate)
        return FreeCapacity(
            cpu_worker_ids=tuple(cpu_worker_ids),
            gpu_worker_ids=tuple(gpu_worker_ids),
            profiles=profiles,
        )

    async def _snapshot_total_capacity(self) -> FreeCapacity:
        """Snapshot every registered worker, busy or idle, split by GPU class.

        Used to answer "can this partition *ever* run?" — a partition that is
        not eligible against the whole cluster is permanently unsatisfiable,
        so it should be failed rather than left to wait forever.
        """
        workers = await self.runtime_manager.get_all_workers()
        cpu_worker_ids: list[str] = []
        gpu_worker_ids: list[str] = []
        profiles: dict[str, WorkerProfile] = {}
        for candidate in workers:
            try:
                profile = await self.runtime_manager.get_worker_profile(candidate)
            except Exception:
                self.logger.warning(
                    "Failed to fetch worker profile for %s; skipping",
                    candidate,
                    exc_info=True,
                )
                continue
            profiles[candidate] = profile
            if profile.has_gpu:
                gpu_worker_ids.append(candidate)
            else:
                cpu_worker_ids.append(candidate)
        return FreeCapacity(
            cpu_worker_ids=tuple(cpu_worker_ids),
            gpu_worker_ids=tuple(gpu_worker_ids),
            profiles=profiles,
        )

    async def _fail_unplaceable_batch(self, workflows: list[WorkflowItem]) -> None:
        """Fail workflows no worker can ever satisfy, loudly and immediately.

        Marks each affected request with an error naming the unsatisfiable
        requirement, finalizes any request that has no remaining pending
        workflows, and drops the workflows from the job manager so they cannot
        re-select and keep starving the queue.
        """
        workflow_ids = [workflow.workflow_id for workflow in workflows]
        for workflow in workflows:
            state = self._requests.get(workflow.request_id)
            if state is None:
                continue
            if state.error_info is None:
                state.error_info = []
            state.error_info.append(
                {
                    "placement_failed": workflow.workflow_id,
                    "graph": workflow.public_graph_name,
                    "slice_index": workflow.slice_index,
                    "error": self._unplaceable_error(workflow),
                }
            )
            state.pending_workflows.discard(workflow.workflow_id)
        for workflow in workflows:
            state = self._requests.get(workflow.request_id)
            if state is None or state.pending_workflows or not state.ready:
                continue
            response = LumilakeResponse(
                outputs=state.outputs,
                error_info=state.error_info,
                chat_histories=state.chat_histories,
            )
            await state.handler.put_result(response)
        await self.job_manager.remove_workflows(workflow_ids)

    def _unplaceable_error(self, workflow: WorkflowItem) -> str:
        """Why no worker can take ``workflow``, naming what each task asks for."""
        hardware = workflow.config.hardware_requirements
        cpu = resolve_cpu(hardware)
        memory = resolve_memory(hardware)
        lane = workflow.python_step_session_lane
        prefix = (
            "no worker in the cluster can satisfy this request "
            f"(cpu={cpu} memory={memory} per task, "
            f"required_cpu={self.config.cpu_worker_group_size} "
            f"required_gpu={self.config.gpu_worker_group_size})"
        )
        if lane.is_empty():
            return prefix
        job_memory = self._parse_memory_to_bytes(memory)
        session_memory = session_memory_bytes(
            lane.cpu_memory_mb | lane.gpu_memory_mb, job_memory
        )
        python_clause = (
            "; python steps must also fit each worker's session limits (ssh_limits)"
        )
        if session_memory is not None and session_memory != job_memory:
            python_clause += (
                f" at memory={format_memory_bytes(session_memory)} per task"
            )
        return (
            prefix
            + python_clause
            + ": lower hardware.cpu, and hardware.memory or the step's memory_mb, "
            "to fit them"
        )

    async def _try_claim_workers(
        self, batch: BatchSelection, free: FreeCapacity
    ) -> list[str] | None:
        """One atomic non-blocking attempt to claim workers for ``batch``.

        Returns the claimed worker ids, or ``None`` if the snapshot no longer
        holds enough idle workers that meet the batch's hardware requirements
        (e.g. another dispatch claimed them first), or if the batch needs a
        task type that only busy workers advertise. Never blocks waiting for
        capacity.
        """
        gpu_group_size = (
            self.config.gpu_worker_group_size if self._batch_requires_gpu(batch) else 0
        )
        nodes = self._batch_gated_nodes(batch)
        cpu_group_size = self.config.cpu_worker_group_size
        if requires_cpu_worker(nodes) and cpu_group_size <= 0:
            cpu_group_size = 1
        hardware = batch.config.hardware_requirements
        required_cpu = cpu_required_task_types(nodes)
        required_gpu_requests = python_steps_gpu_requests(spec for _, spec in nodes)
        required_gpu_utilizations = self._batch_gpu_utilizations(batch)
        meets_hardware = partial(
            self._worker_meets_hardware,
            session_lane=python_step_session_lane(nodes),
        )

        def claim(capacity: FreeCapacity) -> tuple[list[str], list[str]] | None:
            return capacity.eligible_workers(
                cpu_group_size=cpu_group_size,
                gpu_group_size=gpu_group_size,
                worker_meets_hardware=meets_hardware,
                hardware=hardware,
                required_task_types=required_cpu,
                required_gpu_requests=required_gpu_requests,
                required_gpu_utilizations=required_gpu_utilizations,
            )

        selected = claim(free)
        enough_by_count = (
            free.gpu_count >= gpu_group_size and free.cpu_count >= cpu_group_size
        )
        if (
            selected is None
            and enough_by_count
            and (required_cpu or required_gpu_requests or required_gpu_utilizations)
        ):
            # Only a refusal from a gate can be permanent; too few idle workers
            # is capacity, so the batch just waits without a cluster read.
            total = await self._snapshot_total_capacity()
            if claim(total) is None:
                # No worker in the cluster can ever run this batch: claim as if
                # unconstrained (no task-type, GPU or session-limit gate) so the
                # optimizer fails it with a clear error instead of leaving it
                # waiting for capacity that never appears.
                selected = free.eligible_workers(
                    cpu_group_size=cpu_group_size,
                    gpu_group_size=gpu_group_size,
                    worker_meets_hardware=self._worker_meets_hardware,
                    hardware=hardware,
                )
        if selected is None:
            return None
        selected_cpu, selected_gpu = selected
        selected_workers = selected_gpu + selected_cpu
        if not selected_workers:
            return None
        async with self._worker_lock:
            # A read that must not insert a zero-count key, hence .get.
            if any(
                self._worker_reservations.get(worker, 0)
                >= self.config.dispatch_queue_depth
                for worker in selected_workers
            ):
                return None
            for worker in selected_workers:
                self._worker_reservations[worker] += 1
        return selected_workers

    async def _release_workers(self, workers: list[str]) -> None:
        """Release one in-flight batch per claimed worker and wake capacity waiters."""
        async with self._worker_lock:
            for worker in workers:
                depth = self._worker_reservations[worker] - 1
                if depth > 0:
                    self._worker_reservations[worker] = depth
                else:
                    del self._worker_reservations[worker]
        self._capacity_changed.set()

    async def _wait_capacity(self) -> None:
        """Wait for capacity to free up, bounded by the poll interval.

        This does not treat a non-empty queue as a wakeup: when work is queued
        but no capacity is eligible, the loop must not spin through snapshot ->
        reserve -> repeat. It waits for a worker release (or the bounded
        fallback timeout).
        """
        try:
            await asyncio.wait_for(
                self._capacity_changed.wait(),
                timeout=self.config.poll_interval_seconds,
            )
        except TimeoutError:
            return

    async def _maybe_wait_for_batch_accumulation(self, free: FreeCapacity) -> None:
        wait_seconds = self.config.batch_accumulation_seconds
        if wait_seconds <= 0:
            return
        pending_count, oldest_enqueued_at = await self.job_manager.get_pending_stats()
        if pending_count <= 0 or oldest_enqueued_at is None:
            return
        # Accumulating while workers sit idle is a pure bubble: if free capacity
        # already exceeds what the queue can consume, dispatch immediately.
        if pending_count <= free.cpu_count + free.gpu_count:
            return
        elapsed = time.time() - oldest_enqueued_at
        remaining = wait_seconds - elapsed
        if remaining <= 0:
            return
        self.logger.info(
            "Accumulating queued workflows before optimization "
            "(pending=%d, wait=%.2fs, elapsed=%.2fs, remaining=%.2fs)",
            pending_count,
            wait_seconds,
            elapsed,
            remaining,
        )
        await asyncio.sleep(remaining)

    async def _select_preview_workers_and_profiles(
        self,
        runtime_graph: RuntimeGraph,
        hardware: HardwareRequirements | None = None,
    ) -> tuple[list[str], dict[str, WorkerProfile]]:
        workers = await self.runtime_manager.get_workers()
        if not workers:
            raise RuntimeError("No workers available for schedule preview")

        requires_gpu = graph_requires_gpu(runtime_graph)
        nodes = [(op.task_type, op.data_spec) for op in runtime_graph.nodes.values()]
        nodes.extend(row_plan_gated_nodes(runtime_graph.row_repeats))
        session_lane = python_step_session_lane(nodes)
        requires_cpu = requires_cpu_worker(nodes)
        needed_cpu_task_types = cpu_required_task_types(nodes)
        needed_gpu_requests = python_steps_gpu_requests(spec for _, spec in nodes)

        gpu_workers: list[str] = []
        cpu_workers: list[str] = []
        worker_profile_map: dict[str, WorkerProfile] = {}
        for worker in workers:
            profile = await self.runtime_manager.get_worker_profile(worker)
            if not self._worker_meets_hardware(
                profile, hardware, session_lane=session_lane
            ):
                continue
            worker_profile_map[worker] = profile
            if profile.has_gpu:
                gpu_workers.append(worker)
            else:
                cpu_workers.append(worker)

        selected_workers: list[str] = []
        if requires_gpu:
            if not gpu_workers:
                raise RuntimeError(
                    "No GPU worker meets the requested hardware for schedule "
                    "preview, but graph contains GPU nodes"
                )
            gpu_utilizations = frozenset(
                op.gpu_memory_utilization
                for op in runtime_graph.nodes.values()
                if self._requires_gpu(op) and op.gpu_memory_utilization is not None
            ) | row_plan_gpu_utilizations(runtime_graph.row_repeats)
            holding = [
                worker
                for worker in gpu_workers
                if holds_gpu_utilizations(worker_profile_map[worker], gpu_utilizations)
            ]
            if not holding:
                raise RuntimeError(
                    "No GPU worker's memory fraction holds the "
                    f"{max(gpu_utilizations):g} gpu_memory_utilization the graph "
                    "requests for schedule preview"
                )
            if needed_gpu_requests:
                holding = [
                    worker
                    for worker in holding
                    if gpu_worker_can_run(
                        worker_profile_map[worker], needed_gpu_requests
                    )
                ]
                if not holding:
                    raise RuntimeError(
                        "No GPU worker that runs python carries the GPUs a standalone"
                        " python step requests for schedule preview"
                    )
            selected_workers.append(holding[0])
        if requires_cpu:
            if not cpu_workers:
                raise RuntimeError(
                    "No CPU worker meets the requested hardware for schedule "
                    "preview, but graph contains data-retrieval nodes"
                )
            if needed_cpu_task_types:
                cpu_workers = [
                    worker
                    for worker in cpu_workers
                    if needed_cpu_task_types
                    <= worker_profile_map[worker].supported_task_types
                ]
                if not cpu_workers:
                    raise RuntimeError(
                        "No CPU worker that advertises the "
                        f"{' and '.join(sorted(needed_cpu_task_types))} task type "
                        "meets the requested hardware for schedule preview, but "
                        "graph contains nodes of that type"
                    )
            selected_workers.append(cpu_workers[0])
        if not selected_workers:
            if not worker_profile_map:
                raise RuntimeError(
                    "No worker meets the requested hardware for schedule preview"
                )
            selected_workers.append(next(iter(worker_profile_map)))

        selected_profiles = {
            worker_id: worker_profile_map[worker_id] for worker_id in selected_workers
        }
        return selected_workers, selected_profiles

    @staticmethod
    def _schedule_node_names(schedule: dict[str, list[str]]) -> list[str]:
        names: list[str] = []
        for worker, worker_schedule in schedule.items():
            if not isinstance(worker, str) or not worker.strip():
                raise ValueError("Invalid worker id in schedule mapping")
            if not isinstance(worker_schedule, list):
                raise ValueError(
                    f"Invalid schedule for worker {worker!r}; expected list of node"
                    " IDs."
                )
            for node_name in worker_schedule:
                if not isinstance(node_name, str) or not node_name.strip():
                    raise ValueError(
                        f"Invalid node id in schedule for worker {worker!r}."
                    )
                names.append(node_name)
        return names

    @staticmethod
    def _parse_memory_to_bytes(value: str) -> int | None:
        """Parse Kubernetes-style memory strings (matches the
        ``HardwareRequirements`` regex). Returns ``None`` on malformed input
        so the filter degrades to "no constraint" rather than raising."""
        return parse_memory_to_bytes(value)

    @classmethod
    def _worker_meets_hardware(
        cls,
        worker_profile: WorkerProfile,
        hardware: HardwareRequirements | None,
        *,
        session_lane: SessionLane = SessionLane(),
    ) -> bool:
        """Compare a worker's placement facts to a per-job requirement.

        GPU-specific constraints (``hardware.gpu``, ``hardware.gpu_memory``,
        ``hardware.gpu_model``) only apply to GPU-capable workers; CPU workers
        are evaluated by ``cpu`` + ``memory`` alone. Without that role split,
        ``hardware.gpu=1`` would reject every CPU worker and stall any mixed
        CPU/GPU graph.

        ``session_lane`` holds what each group's python steps ask for in MiB
        (``None`` for a step on the job's memory). FlowMesh caps a python step at
        the worker's ``ssh_limits``, so a CPU worker must hold the CPU group's
        steps and a GPU worker its own; the job's CPU and the largest of those
        memories (the job's values, else the env defaults) must fit under the
        limits as well as under the hardware.

        A fact the profile does not report (e.g. ``cpu_cores`` is ``None``) is
        treated as unknown and passes — Lumilake's contract is "filter the
        obvious no-go workers"; FlowMesh remains the authority on dispatch.
        """
        session_memory_mb = (
            session_lane.gpu_memory_mb
            if worker_profile.has_gpu
            else session_lane.cpu_memory_mb
        )
        if session_memory_mb and not session_limits_admit(
            worker_profile,
            resolve_cpu(hardware),
            session_memory_bytes(
                session_memory_mb, cls._parse_memory_to_bytes(resolve_memory(hardware))
            ),
        ):
            return False
        if hardware is None:
            return True
        if (
            hardware.cpu is not None
            and worker_profile.cpu_cores is not None
            and worker_profile.cpu_cores < hardware.cpu
        ):
            return False
        if hardware.memory is not None:
            required = cls._parse_memory_to_bytes(hardware.memory)
            if (
                required is not None
                and worker_profile.memory_total_bytes is not None
                and worker_profile.memory_total_bytes < required
            ):
                return False
        if not worker_profile.has_gpu:
            return True
        if hardware.gpu is not None and len(worker_profile.gpu_devices) < hardware.gpu:
            return False
        if hardware.gpu_memory is not None:
            required_vram = cls._parse_memory_to_bytes(hardware.gpu_memory)
            if required_vram is not None:
                for device in worker_profile.gpu_devices:
                    if (
                        device.memory_total_bytes is not None
                        and device.memory_total_bytes < required_vram
                    ):
                        return False
        if hardware.gpu_model is not None:
            wanted = hardware.gpu_model.lower()
            named = [d.name for d in worker_profile.gpu_devices if d.name is not None]
            if any(wanted in name.lower() for name in named):
                return True
            if named:
                return False
        return True

    @staticmethod
    def _requires_gpu(op: RuntimeOp) -> bool:
        # Delegate so the scheduler's peek can't drift from the dispatcher's
        # selection rule — drift means the scheduler asks for 0 GPU workers
        # and the dispatcher then stalls trying to route to one.
        return FlowmeshRuntimeManager._runtime_op_requires_gpu(op)

    @classmethod
    def _batch_requires_gpu(cls, batch: BatchSelection) -> bool:
        return any(graph_requires_gpu(g) for g in batch.runtime_graphs.values())

    @classmethod
    def _batch_gated_nodes(
        cls, batch: BatchSelection
    ) -> list[tuple[str, DataSpecModel]]:
        """The batch's ``(task_type, data_spec)`` pairs, one per runtime node
        and one per row-repeat body step."""
        nodes = [
            (op.task_type, op.data_spec)
            for runtime_graph in batch.runtime_graphs.values()
            for op in runtime_graph.nodes.values()
        ]
        for runtime_graph in batch.runtime_graphs.values():
            if runtime_graph.row_repeats:
                nodes.extend(row_plan_gated_nodes(runtime_graph.row_repeats))
        return nodes

    @classmethod
    def _batch_gpu_utilizations(cls, batch: BatchSelection) -> frozenset[float]:
        """The card fractions the batch's GPU nodes reserve for their engines."""
        utilizations = {
            op.gpu_memory_utilization
            for runtime_graph in batch.runtime_graphs.values()
            for op in runtime_graph.nodes.values()
            if cls._requires_gpu(op) and op.gpu_memory_utilization is not None
        }
        for runtime_graph in batch.runtime_graphs.values():
            if runtime_graph.row_repeats:
                utilizations |= row_plan_gpu_utilizations(runtime_graph.row_repeats)
        return frozenset(utilizations)

    @staticmethod
    def _request_workflow_parent_id(workflow: Any) -> str:
        return (
            f"request::{workflow.request_id}::"
            f"{workflow.public_graph_name}::{workflow.template_hash}"
        )

    @classmethod
    def _request_data_profile_task_key(cls, workflow: Any) -> str:
        return cls._request_workflow_parent_id(workflow)

    @classmethod
    def _group_workflows_by_parent_workflow(
        cls,
        workflows: list[Any],
    ) -> dict[str, list[Any]]:
        if not workflows:
            return {}
        # Keep slices from the same request workflow together; do not split one
        # request's slices into cross-request composite groups.
        by_parent: dict[str, list[Any]] = {}
        for workflow in workflows:
            parent_workflow_id = cls._request_workflow_parent_id(workflow)
            by_parent.setdefault(parent_workflow_id, []).append(workflow)
        grouped: dict[str, list[Any]] = {}
        for parent_workflow_id, items in by_parent.items():
            ordered = sorted(
                items,
                key=lambda item: (
                    item.request_id,
                    item.public_graph_name,
                    item.slice_index,
                    item.workflow_id,
                ),
            )
            for idx, chunk in enumerate(cls._chunk_within_python_timeouts(ordered)):
                grouped[make_chunk_group_key(parent_workflow_id, idx)] = chunk
        return grouped

    @staticmethod
    def _chunk_within_python_timeouts(ordered: list[Any]) -> list[list[Any]]:
        """Split one parent's slices so that no coalesced python step is expected
        to outrun its ``timeout_s``: its rows run in sequence at
        ``expected_runtime_s`` each. A slice whose row count is unknown gets its
        own chunk."""
        chunks: list[list[Any]] = []
        load = 0.0
        for item in ordered:
            share = max(
                (
                    (
                        step.expected_runtime_s * step.row_count / step.timeout_s
                        if step.row_count is not None
                        else math.inf
                    )
                    for node in item.runtime_graph.nodes.values()
                    if node.task_type == PYTHON_TASK_TYPE
                    and isinstance(step := node.data_spec, PythonData)
                    and step.expected_runtime_s is not None
                ),
                default=0.0,
            )
            if chunks and load + share <= 1.0:
                chunks[-1].append(item)
                load += share
            else:
                chunks.append([item])
                load = share
        return chunks

    async def _collect_cancelled_requests(
        self,
        request_ids: set[str],
    ) -> set[str]:
        cancelled: set[str] = set()
        for request_id in request_ids:
            if await self.runtime_manager.is_request_cancelled(request_id):
                cancelled.add(request_id)
        return cancelled

    async def cancel_request(self, request_id: str) -> None:
        await self.runtime_manager.cancel_request(request_id)
        execution_ids = tuple(self._request_execution_ids.get(request_id, set()))
        for execution_id in execution_ids:
            context = self._execution_contexts.get(execution_id)
            if context is None:
                continue
            await self._should_cancel_execution(execution_id, set(context.request_ids))

    async def _should_cancel_execution(
        self,
        execution_request_id: str,
        member_request_ids: set[str],
    ) -> bool:
        if await self.runtime_manager.is_request_cancelled(execution_request_id):
            return True
        cancelled_members = await self._collect_cancelled_requests(member_request_ids)
        if len(cancelled_members) < len(member_request_ids):
            return False
        await self.runtime_manager.cancel_request(execution_request_id)
        return True

    @staticmethod
    def _artifact_filename_from_uri(value: str) -> str | None:
        if "/artifacts/" not in value:
            return None
        trimmed = value.split("?", 1)[0].split("#", 1)[0].rstrip("/")
        filename = trimmed.rsplit("/artifacts/", 1)[-1].split("/")[-1]
        return filename or None

    def _relocate_artifact_uri(
        self,
        uri: str,
        *,
        source_request_id: str,
        target_request_id: str,
        cache: dict[tuple[str, str], str],
    ) -> str:
        if source_request_id == target_request_id:
            return uri
        if source_request_id not in uri:
            return uri
        filename = self._artifact_filename_from_uri(uri)
        if filename is None:
            return uri
        cache_key = (target_request_id, filename)
        if cache_key in cache:
            return cache[cache_key]
        storage = get_job_storage()
        try:
            data, content_type = storage.get_artifact(source_request_id, filename)
        except KeyError:
            return uri.replace(
                f"/{source_request_id}/artifacts/",
                f"/{target_request_id}/artifacts/",
            )
        relocated = storage.save_artifact(
            target_request_id, filename, data, content_type
        )
        cache[cache_key] = relocated
        return relocated

    def _relocate_artifacts_for_request(
        self,
        value: Any,
        *,
        source_request_id: str,
        target_request_id: str,
        cache: dict[tuple[str, str], str],
    ) -> Any:
        if isinstance(value, str):
            # Per-row artifact output is a JSON-encoded ref, not a bare
            # uri; decode + recurse to relocate the nested `output` uri,
            # else the fallback string-replace leaves it pointing at
            # bytes that were never copied to the target.
            try:
                decoded = json.loads(value)
            except (json.JSONDecodeError, TypeError):
                decoded = None
            if isinstance(decoded, dict | list):
                relocated = self._relocate_artifacts_for_request(
                    decoded,
                    source_request_id=source_request_id,
                    target_request_id=target_request_id,
                    cache=cache,
                )
                return json.dumps(relocated)
            return self._relocate_artifact_uri(
                value,
                source_request_id=source_request_id,
                target_request_id=target_request_id,
                cache=cache,
            )
        if isinstance(value, list):
            return [
                self._relocate_artifacts_for_request(
                    item,
                    source_request_id=source_request_id,
                    target_request_id=target_request_id,
                    cache=cache,
                )
                for item in value
            ]
        if isinstance(value, dict):
            return {
                key: self._relocate_artifacts_for_request(
                    item,
                    source_request_id=source_request_id,
                    target_request_id=target_request_id,
                    cache=cache,
                )
                for key, item in value.items()
            }
        return value

    def _save_runtime_artifact(
        self,
        request_info: RequestInfo,
        filename: str,
        data: bytes,
        content_type: str,
    ) -> str:
        return self.runtime_manager.save_runtime_artifact(
            request_info,
            filename,
            data,
            content_type,
        )

    @classmethod
    def _validate_schedule(
        cls,
        schedule: Schedule,
        selected_workers: list[str],
        runtime_nodes: set[str],
    ) -> None:
        selected_workers_set = set(selected_workers)
        schedule_workers = set(schedule.worker_assignment.keys())
        if schedule_workers != selected_workers_set:
            missing = sorted(selected_workers_set - schedule_workers)
            extra = sorted(schedule_workers - selected_workers_set)
            raise ValueError(
                "Schedule workers must match selected worker group. "
                f"Missing: {missing}, extra: {extra}"
            )
        schedule_names = cls._schedule_node_names(schedule.worker_assignment)
        schedule_nodes = set(schedule_names)
        if schedule_nodes != runtime_nodes:
            missing = sorted(runtime_nodes - schedule_nodes)
            extra = sorted(schedule_nodes - runtime_nodes)
            raise ValueError(
                "Schedule must match runtime graph nodes. "
                f"Missing: {missing}, extra: {extra}"
            )
        for worker, worker_nodes in schedule.worker_assignment.items():
            if len(worker_nodes) != len(set(worker_nodes)):
                raise ValueError(
                    "Schedule worker_assignment has duplicate node IDs for worker"
                    f" '{worker}'"
                )

    @staticmethod
    def _build_plan_cache_key(
        selected_workers: list[str],
        grouped_workflows: dict[str, list[Any]],
    ) -> str:
        groups_payload: list[dict[str, Any]] = []
        for parent_workflow_id in sorted(grouped_workflows):
            items = sorted(
                grouped_workflows[parent_workflow_id],
                key=lambda item: (
                    item.request_id,
                    item.public_graph_name,
                    item.slice_index,
                    item.workflow_id,
                ),
            )
            if not items:
                continue
            template_hash = items[0].template_hash
            groups_payload.append(
                {
                    "template_hash": template_hash,
                    "requests": sorted({item.request_id for item in items}),
                    "public_graphs": sorted({item.public_graph_name for item in items}),
                    "slice_lengths": [item.slice_length for item in items],
                }
            )
        payload = {
            "workers": selected_workers,
            "groups": groups_payload,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _merge_group_context(workflows: list[Any]) -> str:
        first = workflows[0]
        return (
            f"request='{first.request_id}' "
            f"public_graph='{first.public_graph_name}' "
            f"template_hash='{first.template_hash}'"
        )

    @staticmethod
    def _iter_input_bound_list_specs(
        graph: Graph,
    ) -> Generator[tuple[str, list[Any], InputRef | None, _ListSpecWriter], None, None]:
        """Yield each input-bound literal list: label, items and an items writer."""
        for op in graph.as_dict().values():
            if isinstance(op, DataRetrievalOp):
                for param in op.spec.params:
                    label = param.label
                    data = param.data
                    if label is None or data is None:
                        continue
                    if not isinstance(data.items, list):
                        continue
                    yield (
                        label,
                        data.items,
                        param.input_ref,
                        _param_list_writer(param, data),
                    )
            if isinstance(op, RowwiseChatOp):
                for column in op.spec.rowwise_columns or []:
                    if not isinstance(column, LiteralColumn):
                        continue
                    column_data = column.data
                    if not isinstance(column_data, ListData) or not isinstance(
                        column_data.items, list
                    ):
                        continue
                    yield (
                        column.label,
                        column_data.items,
                        column.input_ref,
                        _column_list_writer(column, column_data),
                    )

    @classmethod
    def _validate_merged_varying_inputs(
        cls,
        *,
        workflows: list[Any],
        merged_inputs: dict[str, list[str]],
        varying_input_keys: set[str],
        group_context: str,
    ) -> None:
        if not varying_input_keys:
            return

        input_keys = set(workflows[0].dsl_graph.inputs.keys())
        missing_keys = sorted(varying_input_keys - input_keys)
        if missing_keys:
            raise ValueError(
                "Varying input keys missing from compiled graph inputs for "
                f"{group_context}: missing={missing_keys}"
            )

        first_total_length = workflows[0].total_length
        for item in workflows:
            if item.total_length != first_total_length:
                raise ValueError(
                    "Inconsistent total_length across slices in merge group for "
                    f"{group_context}: expected={first_total_length} "
                    f"workflow_id='{item.workflow_id}' got={item.total_length}"
                )

        for key in sorted(varying_input_keys):
            expected_merged_len = 0
            for item in workflows:
                values = item.dsl_graph.inputs.get(key)
                if values is None:
                    raise ValueError(
                        f"Missing varying input key '{key}' for workflow "
                        f"'{item.workflow_id}' in {group_context}"
                    )
                value_len = len(values)
                if value_len != item.slice_length:
                    raise ValueError(
                        "Workflow input length mismatch for varying key "
                        f"'{key}' in {group_context}: workflow_id='{item.workflow_id}' "
                        f"slice_length={item.slice_length} input_len={value_len}"
                    )
                expected_merged_len += value_len
            if expected_merged_len > first_total_length:
                raise ValueError(
                    "Merged varying input length exceeds total_length for "
                    f"{group_context}: key='{key}' merged_len={expected_merged_len} "
                    f"total_length={first_total_length}"
                )
            if key not in merged_inputs:
                raise ValueError(
                    f"Merged inputs missing varying key '{key}' for {group_context}"
                )
            merged_len = len(merged_inputs[key])
            if merged_len != expected_merged_len:
                raise ValueError(
                    "Merged varying input length mismatch for "
                    f"{group_context}: key='{key}' merged_len={merged_len} "
                    f"expected={expected_merged_len}"
                )

    @classmethod
    def _rewrite_varying_input_literals(
        cls,
        *,
        graph: Graph,
        merged_inputs: dict[str, list[str]],
        first_slice_inputs: dict[str, list[str]],
        varying_input_keys: set[str],
        group_context: str,
    ) -> dict[str, int]:
        rewrite_hits: dict[str, int] = {key: 0 for key in varying_input_keys}
        inferred_aliases: dict[str, str] = {}

        def _rewrite_target_key(label: str, input_ref: InputRef | None) -> str | None:
            if input_ref is not None:
                key = input_ref["key"]
                # An explicit input_ref pins the column to that input; a
                # non-varying key must not fall through to label matching.
                return key if key in varying_input_keys else None
            if label in varying_input_keys:
                return label
            return inferred_aliases.get(label)

        for label, items, input_ref, _write in cls._iter_input_bound_list_specs(graph):
            if label in varying_input_keys or input_ref is not None:
                continue
            matched_keys = [
                key for key, values in first_slice_inputs.items() if items == values
            ]
            if len(matched_keys) > 1:
                raise ValueError(
                    "Ambiguous varying input alias while coalescing "
                    f"{group_context}: label='{label}' "
                    f"matches keys={sorted(matched_keys)}"
                )
            if len(matched_keys) == 1:
                inferred_aliases[label] = matched_keys[0]

        for label, _items, input_ref, write in cls._iter_input_bound_list_specs(graph):
            rewrite_target_key = _rewrite_target_key(label, input_ref)
            if rewrite_target_key is None:
                continue
            replacement = merged_inputs[rewrite_target_key]
            if input_ref is not None:
                data = project_input_values(
                    replacement,
                    input_ref["path"],
                    input_ref["key"],
                )
            else:
                data = replacement.copy()
            write(data, len(replacement) > 1)
            rewrite_hits[rewrite_target_key] += 1

        for key, hit_count in rewrite_hits.items():
            if hit_count <= 0:
                # Some workflows (for example ETL image inputs) consume varying keys
                # via InputOp directly and do not expose any rewriteable list literals.
                # In that case, merged_inputs already carries the coalesced values.
                if key in graph.input_ops and key in merged_inputs:
                    continue
                raise ValueError(
                    "No rewrite target found for varying key "
                    f"'{key}' in {group_context}. "
                    "Expected at least one input-bound list field keyed by this label."
                )

        for label, items, input_ref, _write in cls._iter_input_bound_list_specs(graph):
            validation_target_key = _rewrite_target_key(label, input_ref)
            if validation_target_key is None:
                continue
            expected_len = len(merged_inputs[validation_target_key])
            actual_len = len(items)
            if actual_len != expected_len:
                raise ValueError(
                    f"Rewritten field length mismatch for key='{validation_target_key}'"
                    f" in {group_context}: expected={expected_len} got={actual_len}"
                )
        return rewrite_hits

    @classmethod
    def _merge_group_compiled_graph(cls, workflows: list[Any]) -> CompiledGraph:
        if not workflows:
            raise ValueError("Cannot merge an empty workflow group")
        ordered = sorted(
            workflows,
            key=lambda item: (
                item.request_id,
                item.public_graph_name,
                item.slice_index,
                item.workflow_id,
            ),
        )
        first = ordered[0]
        graph = copy.deepcopy(first.dsl_graph.graph)
        input_keys = tuple(first.dsl_graph.inputs.keys())
        varying_input_keys = set(first.varying_input_keys)
        group_context = cls._merge_group_context(ordered)

        if len(ordered) == 1:
            single_slice_inputs = {
                input_key: list(first.dsl_graph.inputs[input_key])
                for input_key in input_keys
            }
            compiled_graph = CompiledGraph(graph, single_slice_inputs)
            compiled_graph._coalesce_rewrite_hits = {}
            compiled_graph._coalesce_rewrite_skipped = True
            return compiled_graph

        for item in ordered:
            if set(item.varying_input_keys) != varying_input_keys:
                raise ValueError(
                    "Inconsistent varying_input_keys in merge group for "
                    f"{group_context}: workflow_id='{item.workflow_id}' "
                    f"expected={sorted(varying_input_keys)} "
                    f"got={sorted(item.varying_input_keys)}"
                )

        merged_inputs: dict[str, list[str]] = {}
        for input_key in input_keys:
            if input_key in varying_input_keys:
                merged_values: list[str] = []
                for item in ordered:
                    values = item.dsl_graph.inputs.get(input_key)
                    if values is None:
                        raise ValueError(
                            f"Missing input key '{input_key}' in workflow slice"
                        )
                    merged_values.extend(values)
                merged_inputs[input_key] = merged_values
            else:
                values = first.dsl_graph.inputs.get(input_key)
                if values is None:
                    raise ValueError(
                        f"Missing non-varying input key '{input_key}' in workflow slice"
                    )
                merged_inputs[input_key] = list(values)
        cls._validate_merged_varying_inputs(
            workflows=ordered,
            merged_inputs=merged_inputs,
            varying_input_keys=varying_input_keys,
            group_context=group_context,
        )
        first_slice_inputs = {
            key: list(first.dsl_graph.inputs[key]) for key in sorted(varying_input_keys)
        }
        rewrite_hits = cls._rewrite_varying_input_literals(
            graph=graph,
            merged_inputs=merged_inputs,
            first_slice_inputs=first_slice_inputs,
            varying_input_keys=varying_input_keys,
            group_context=group_context,
        )
        compiled_graph = CompiledGraph(graph, merged_inputs)
        compiled_graph._coalesce_rewrite_hits = rewrite_hits
        compiled_graph._coalesce_rewrite_skipped = False
        return compiled_graph

    async def _run_batch(
        self,
        workers: list[str],
        batch: BatchSelection,
        *,
        isolate_failures: bool = True,
        release_workers: bool = True,
        batch_id: str | None = None,
        execution_request_id: str | None = None,
    ) -> None:
        """Run one batch, isolating a failure to the request that caused it.

        Requests from one principal are coalesced into a single execution, and
        FlowMesh aborts that whole execution on any task failure (see
        ``FlowmeshRuntimeManager`` "Fail fast"). Coalescing can also merge ops
        of different requests into one task, so the failure cannot be pinned on
        a member afterwards. When a batch spanning several requests fails, each
        request is therefore re-run on its own: a good request then succeeds
        and a bad one fails with its own error, instead of every member sharing
        the batch's. The success path is unchanged and keeps its batching.

        ``batch_id``/``execution_request_id`` may be supplied by the scheduler
        loop so the dispatch telemetry row and the execution share the same
        ids; otherwise they are generated here. Every call records a dispatch
        row per workflow, so an isolated re-run records its own rows.
        """
        if batch_id is None:
            batch_id = f"batch-{unique_id()}"
        if execution_request_id is None:
            execution_request_id = f"exec-{unique_id()}"
        self._record_workflow_dispatches(
            batch,
            batch_id=batch_id,
            execution_request_id=execution_request_id,
            workers=workers,
        )
        request_ids = tuple(
            sorted({workflow.request_id for workflow in batch.workflows})
        )
        # Queue partitions share one data credential per batch, so the batch's graph
        # build and data profile read with that job's token.
        data_token_var.set(
            next((w.data_token for w in batch.workflows if w.data_token), None)
        )
        self._execution_contexts[execution_request_id] = ExecutionBatchContext(
            execution_request_id=execution_request_id,
            batch_id=batch_id,
            request_ids=request_ids,
            workflow_ids=tuple(workflow.workflow_id for workflow in batch.workflows),
        )
        for request_id in request_ids:
            self._request_execution_ids.setdefault(request_id, set()).add(
                execution_request_id
            )
            self._request_execution_history_ids.setdefault(request_id, set()).add(
                execution_request_id
            )
        self._unreleased_execution_members[execution_request_id] = set(request_ids)
        retry_batches: list[BatchSelection] = []
        try:
            retry_batches = await self._run_batch_inner(
                workers,
                batch,
                batch_id,
                request_ids,
                execution_request_id,
                isolate_failures=isolate_failures,
                release_workers=release_workers,
            )
        finally:
            self._cleanup_execution_tracking(execution_request_id, request_ids)
        if not retry_batches:
            return
        # The workers stay claimed across the retries and are released once,
        # after the last one: releasing between them would let the scheduler
        # hand them to another batch while this one is still running.
        try:
            for retry_batch in retry_batches:
                try:
                    await self._run_batch(
                        workers,
                        retry_batch,
                        isolate_failures=False,
                        release_workers=False,
                    )
                except Exception as exc:
                    self.logger.exception(
                        "Isolated re-run of request(s) %s failed unexpectedly",
                        sorted({item.request_id for item in retry_batch.workflows}),
                    )
                    await self._fail_unrecorded_workflows(retry_batch, exc)
        finally:
            if release_workers:
                await self._release_workers(workers)

    async def _fail_unrecorded_workflows(
        self, batch: BatchSelection, error: Exception
    ) -> None:
        """Record ``error`` for workflows of ``batch`` that never got a result.

        Used when a run raised past its own error handling, so these workflows
        would otherwise stay pending and queued forever.
        """
        try:
            unrecorded = [
                workflow
                for workflow in batch.workflows
                if (state := self._requests.get(workflow.request_id)) is not None
                and workflow.workflow_id in state.pending_workflows
            ]
            if unrecorded:
                await self._handle_batch_results(
                    replace(batch, workflows=unrecorded),
                    {},
                    {},
                    error,
                )
        except Exception:
            self.logger.exception(
                "Failed to record error for workflows %s",
                [workflow.workflow_id for workflow in batch.workflows],
            )
        finally:
            self.job_manager.finalize_workflows(
                [workflow.workflow_id for workflow in batch.workflows]
            )

    async def _run_batch_inner(
        self,
        workers: list[str],
        batch: BatchSelection,
        batch_id: str,
        request_ids: tuple[str, ...],
        execution_request_id: str,
        *,
        isolate_failures: bool = True,
        release_workers: bool = True,
    ) -> list[BatchSelection]:
        """Execute ``batch``; return per-request batches to re-run, if any.

        A non-empty return means the batch failed while spanning more than one
        request and nothing was recorded for its members: the caller re-runs
        each returned batch on its own (see ``_run_batch``).
        """
        retry_batches: list[BatchSelection] = []
        cancelled_requests = await self._collect_cancelled_requests(set(request_ids))
        active_workflows = [
            workflow
            for workflow in batch.workflows
            if workflow.request_id not in cancelled_requests
        ]
        active_request_ids = {workflow.request_id for workflow in active_workflows}
        request_raw_nodes: dict[str, int] = {}
        for workflow in active_workflows:
            request_raw_nodes[workflow.request_id] = (
                request_raw_nodes.get(workflow.request_id, 0)
                + workflow.runtime_graph.node_count
            )
        # Queue partitions by (principal_id, dispatch_token), so every active
        # workflow in this batch shares one token.
        dispatch_token = next(
            (
                workflow.dispatch_token
                for workflow in active_workflows
                if workflow.dispatch_token is not None
            ),
            None,
        )
        runtime_token_handle = runtime_token_var.set(dispatch_token)
        try:
            self.logger.info(
                "Starting batch %s on workers %s (workflows=%d requests=%d"
                " execution=%s)",
                batch_id,
                workers,
                len(batch.workflows),
                len(request_ids),
                execution_request_id,
            )
            for request_id, raw_nodes in request_raw_nodes.items():
                state = self._requests.get(request_id)
                if state is None:
                    continue
                if state.pending_runtime_nodes_raw < raw_nodes:
                    raise RuntimeError(
                        "Pending runtime nodes underflow for request "
                        f"{request_id}: pending={state.pending_runtime_nodes_raw} "
                        f"batch={raw_nodes}"
                    )
                state.pending_runtime_nodes_raw -= raw_nodes
                state.processing_runtime_nodes_raw += raw_nodes
                state.batch_node_counts[batch_id] = {
                    "raw": raw_nodes,
                    "optimized": 0,
                }

            worker_profiles: dict[str, WorkerProfile] = {}
            if active_workflows:
                worker_profiles = {
                    worker: await self.runtime_manager.get_worker_profile(worker)
                    for worker in workers
                }

            batch_outputs: dict[str, Any] = {}
            batch_histories: dict[str, Any] = {}
            if active_workflows:
                active_batch = BatchSelection(
                    workflows=active_workflows,
                    runtime_graphs={
                        item.workflow_id: item.runtime_graph
                        for item in active_workflows
                    },
                    data_profile_graphs={
                        item.workflow_id: item.data_profile_graph
                        for item in active_workflows
                    },
                    config=batch.config,
                )
                batch_outputs, batch_histories = await self._process_batch(
                    active_batch,
                    batch_id,
                    workers,
                    worker_profiles,
                    execution_request_id=execution_request_id,
                    member_request_ids=active_request_ids,
                )
                self.runtime_manager.mark_batch_completed(
                    execution_request_id, batch_id
                )
                cancelled_requests = await self._collect_cancelled_requests(
                    set(request_ids)
                )
            else:
                await self.runtime_manager.cancel_request(execution_request_id)
            await self._handle_batch_results(
                batch,
                batch_outputs,
                batch_histories,
                None,
                batch_id=batch_id,
                cancelled_requests=cancelled_requests,
                execution_request_id=execution_request_id,
            )
            self.logger.info("Completed batch %s", batch_id)
        except RequestCancelledError as exc:
            self.logger.info(
                "Batch %s cancelled (execution request %s)",
                batch_id,
                execution_request_id,
            )
            if active_workflows:
                self.runtime_manager.mark_batch_failed(execution_request_id, batch_id)
            cancelled_requests = await self._collect_cancelled_requests(
                set(request_ids)
            )
            await self._handle_batch_results(
                batch,
                {},
                {},
                exc,
                batch_id=batch_id,
                cancelled_requests=cancelled_requests,
                execution_request_id=execution_request_id,
            )
        except Exception as exc:
            failure = exc.cause if isinstance(exc, RuntimeExecutionError) else exc
            sanitized_exc = (
                _sanitize_flowmesh_api_error(failure)
                if isinstance(failure, APIError)
                else failure
            )
            self.logger.error(
                "Batch %s failed: %s", batch_id, sanitized_exc, exc_info=True
            )
            if active_workflows:
                self.runtime_manager.mark_batch_failed(execution_request_id, batch_id)
            if (
                isinstance(exc, RuntimeExecutionError)
                and isolate_failures
                and len(active_request_ids) > 1
            ):
                # Do not record the error against every member: re-run each
                # request alone so only the one that failed reports failure.
                retry_batches = self._split_batch_by_request(batch)
                self.logger.warning(
                    "Batch %s (execution %s) failed across %d requests; re-running"
                    " each request alone so the failure stays with its own request",
                    batch_id,
                    execution_request_id,
                    len(retry_batches),
                )
            else:
                cancelled_requests = await self._collect_cancelled_requests(
                    set(request_ids)
                )
                await self._handle_batch_results(
                    batch,
                    {},
                    {},
                    sanitized_exc,
                    batch_id=batch_id,
                    cancelled_requests=cancelled_requests,
                    execution_request_id=execution_request_id,
                )
        finally:
            runtime_token_var.reset(runtime_token_handle)
            if active_workflows:
                self._fill_flowmesh_workflow_ids(
                    batch_id=batch_id,
                    execution_request_id=execution_request_id,
                    member_request_ids=active_request_ids,
                )
            for request_id in request_raw_nodes:
                state = self._requests.get(request_id)
                if state is None:
                    continue
                counts = state.batch_node_counts.pop(batch_id, None)
                if counts is None:
                    continue
                raw_nodes = counts.get("raw", 0)
                optimized_nodes = counts.get("optimized", 0)
                if retry_batches:
                    # Nothing was processed: hand the nodes back to pending so
                    # the per-request re-run accounts for them exactly once.
                    state.processing_runtime_nodes_raw -= raw_nodes
                    state.pending_runtime_nodes_raw += raw_nodes
                    state.processing_runtime_nodes_optimized -= optimized_nodes
                    continue
                if raw_nodes:
                    if state.processing_runtime_nodes_raw < raw_nodes:
                        raise RuntimeError(
                            "Processing runtime raw underflow for request "
                            f"{request_id}: processing="
                            f"{state.processing_runtime_nodes_raw} "
                            f"batch={raw_nodes}"
                        )
                    state.processing_runtime_nodes_raw -= raw_nodes
                    state.processed_runtime_nodes_raw += raw_nodes
                if optimized_nodes:
                    if state.processing_runtime_nodes_optimized < optimized_nodes:
                        raise RuntimeError(
                            "Processing runtime optimized underflow for request "
                            f"{request_id}: processing="
                            f"{state.processing_runtime_nodes_optimized} "
                            f"batch={optimized_nodes}"
                        )
                    state.processing_runtime_nodes_optimized -= optimized_nodes
                    state.processed_runtime_nodes_optimized += optimized_nodes
            if not retry_batches:
                # On a retry the re-runs release the workers and finalize
                # these workflows themselves.
                if release_workers:
                    await self._release_workers(workers)
                self.job_manager.finalize_workflows(
                    [workflow.workflow_id for workflow in batch.workflows]
                )
        return retry_batches

    @staticmethod
    def _split_batch_by_request(batch: BatchSelection) -> list[BatchSelection]:
        """One batch per request, keeping each request's workflows in order."""
        by_request: dict[str, list[WorkflowItem]] = {}
        for workflow in batch.workflows:
            by_request.setdefault(workflow.request_id, []).append(workflow)
        return [
            BatchSelection(
                workflows=workflows,
                runtime_graphs={
                    item.workflow_id: batch.runtime_graphs[item.workflow_id]
                    for item in workflows
                },
                data_profile_graphs={
                    item.workflow_id: batch.data_profile_graphs[item.workflow_id]
                    for item in workflows
                },
                config=batch.config,
                clustering_seconds=0.0,
            )
            for workflows in by_request.values()
        ]

    def _cleanup_execution_tracking(
        self,
        execution_request_id: str,
        request_ids: tuple[str, ...],
    ) -> None:
        self._execution_contexts.pop(execution_request_id, None)
        for request_id in request_ids:
            execution_ids = self._request_execution_ids.get(request_id)
            if execution_ids is None:
                continue
            execution_ids.discard(execution_request_id)
            if execution_ids:
                continue
            self._request_execution_ids.pop(request_id, None)

    def _record_job_manager_time(
        self,
        *,
        member_request_ids: set[str],
        selection_seconds: float,
        clustering_seconds: float,
    ) -> None:
        if not member_request_ids:
            return
        if selection_seconds <= 0 and clustering_seconds <= 0:
            return
        denom = len(member_request_ids)
        selection_share = max(0.0, selection_seconds) / denom
        clustering_share = max(0.0, clustering_seconds) / denom
        for request_id in member_request_ids:
            state = self._requests.get(request_id)
            if state is None:
                continue
            state.selection_seconds += selection_share
            state.clustering_seconds += clustering_share

    def _record_workflow_dispatches(
        self,
        batch: BatchSelection,
        *,
        batch_id: str,
        execution_request_id: str,
        workers: list[str],
    ) -> None:
        """Append one raw dispatch row per workflow in ``batch``.

        Called once per actual dispatch (including isolated re-runs), never
        for aborted reservations. Rows are raw facts; no durations or counts
        are computed here.
        """
        dispatched_at = time.time()
        batch_workflow_ids = [workflow.workflow_id for workflow in batch.workflows]
        for workflow in batch.workflows:
            state = self._requests.get(workflow.request_id)
            if state is None:
                continue
            state.workflow_dispatches.append(
                WorkflowDispatch(
                    workflow_id=workflow.workflow_id,
                    graph_name=workflow.graph_name,
                    public_graph_name=workflow.public_graph_name,
                    slice_index=workflow.slice_index,
                    slice_start=workflow.slice_start,
                    slice_length=workflow.slice_length,
                    total_length=workflow.total_length,
                    enqueued_at=workflow.enqueued_at,
                    dispatched_at=dispatched_at,
                    miss_count=workflow.miss_count,
                    batch_id=batch_id,
                    execution_request_id=execution_request_id,
                    batch_workflow_ids=batch_workflow_ids,
                    workers=workers,
                )
            )

    def _fill_flowmesh_workflow_ids(
        self,
        *,
        batch_id: str,
        execution_request_id: str,
        member_request_ids: set[str],
    ) -> None:
        """Fill ``flowmesh_workflow_id`` on the batch's dispatch rows.

        The FlowMesh workflow id is only known after submit, so it is patched
        onto the existing rows (never a second row). The runtime manager keys
        its map by ``(execution_request_id, batch_id)``. The map is mutated on
        the runtime's runner thread, so snapshot via ``.copy()`` before use.
        """
        workflow_id = self.runtime_manager._batch_workflow_id.copy().get(
            (execution_request_id, batch_id)
        )
        if workflow_id is None:
            return
        for request_id in member_request_ids:
            state = self._requests.get(request_id)
            if state is None:
                continue
            for row in state.workflow_dispatches:
                if (
                    row.execution_request_id == execution_request_id
                    and row.batch_id == batch_id
                ):
                    row.flowmesh_workflow_id = workflow_id

    def _record_optimizer_time(
        self,
        *,
        member_request_ids: set[str],
        optimized_nodes_by_request: dict[str, int],
        schedule_elapsed_seconds: float,
    ) -> None:
        if schedule_elapsed_seconds <= 0:
            return
        if not member_request_ids:
            return

        relevant_request_ids = sorted(member_request_ids)
        optimized_total = sum(
            max(0, optimized_nodes_by_request.get(request_id, 0))
            for request_id in relevant_request_ids
        )

        if optimized_total <= 0:
            equal_share = schedule_elapsed_seconds / len(relevant_request_ids)
            for request_id in relevant_request_ids:
                state = self._requests.get(request_id)
                if state is not None:
                    state.optimization_seconds += equal_share
            return

        for request_id in relevant_request_ids:
            state = self._requests.get(request_id)
            if state is None:
                continue
            optimized_nodes = max(0, optimized_nodes_by_request.get(request_id, 0))
            if optimized_nodes <= 0:
                continue
            state.optimization_seconds += (
                schedule_elapsed_seconds * optimized_nodes / optimized_total
            )

    async def _handle_batch_results(
        self,
        batch: BatchSelection,
        batch_outputs: dict[str, Any],
        batch_histories: dict[str, Any],
        error: Exception | None,
        *,
        batch_id: str | None = None,
        task_node_map: dict[str, str] | None = None,
        cancelled_requests: set[str] | None = None,
        execution_request_id: str | None = None,
    ) -> None:
        cancelled_requests = cancelled_requests or set()

        def mark_successful_input_completion(
            state: RequestState, workflow: Any
        ) -> None:
            workflow_id = workflow.workflow_id
            if workflow_id in state.successful_workflow_ids:
                return
            state.successful_workflow_ids.add(workflow_id)
            state.completed_input_items_success += max(0, int(workflow.slice_length))

        def append_error(
            state: RequestState,
            payload: dict[str, Any],
        ) -> None:
            if state.error_info is None:
                state.error_info = []
            state.error_info.append(payload)

        def merge_slice_payload(
            state: RequestState,
            workflow: Any,
            payload: dict[str, list[Any]],
            *,
            is_history: bool,
        ) -> bool:
            public_name = workflow.public_graph_name
            total_length = workflow.total_length
            if total_length <= 0:
                append_error(
                    state,
                    {
                        "graph": public_name,
                        "slice_index": workflow.slice_index,
                        "workflow_id": workflow.workflow_id,
                        "error": "invalid total slice length",
                    },
                )
                return False
            start = workflow.slice_start
            stop = start + workflow.slice_length
            if start < 0 or stop > total_length:
                append_error(
                    state,
                    {
                        "graph": public_name,
                        "slice_index": workflow.slice_index,
                        "workflow_id": workflow.workflow_id,
                        "error": "slice range out of bounds",
                    },
                )
                return False

            list_lambda_names = state.list_lambda_outputs.get(
                workflow.workflow_id, set()
            )
            own_row_count_names = state.own_row_count_outputs.get(
                workflow.workflow_id, set()
            )
            buffers = (
                state.chat_history_buffers if is_history else state.output_buffers
            ).setdefault(public_name, {})
            merged_without_errors = True
            for output_name, values in payload.items():
                if workflow.whole_set:
                    # A whole-set slice carries each output as its own answer, so
                    # neither the declared length nor the fixed-size buffer apply.
                    buffers[output_name] = values
                    continue
                if output_name in list_lambda_names:
                    if len(values) != 1:
                        append_error(
                            state,
                            {
                                "graph": public_name,
                                "slice_index": workflow.slice_index,
                                "workflow_id": workflow.workflow_id,
                                "output": output_name,
                                "error": (
                                    "list-Lambda output length mismatch: "
                                    f"expected=1 got={len(values)}"
                                ),
                            },
                        )
                        merged_without_errors = False
                        continue
                    target = buffers.setdefault(output_name, [None])
                    if target[0] is not None:
                        append_error(
                            state,
                            {
                                "graph": public_name,
                                "slice_index": workflow.slice_index,
                                "workflow_id": workflow.workflow_id,
                                "output": output_name,
                                "error": "overlapping slice assignment",
                            },
                        )
                        merged_without_errors = False
                    target[0] = values[0]
                    continue
                if output_name in own_row_count_names:
                    # The output's own rows cover the whole run, so only one slice may
                    # carry it.
                    if output_name in buffers:
                        append_error(
                            state,
                            {
                                "graph": public_name,
                                "slice_index": workflow.slice_index,
                                "workflow_id": workflow.workflow_id,
                                "output": output_name,
                                "error": "overlapping slice assignment",
                            },
                        )
                        merged_without_errors = False
                        continue
                    buffers[output_name] = values
                    continue
                if len(values) != workflow.slice_length:
                    append_error(
                        state,
                        {
                            "graph": public_name,
                            "slice_index": workflow.slice_index,
                            "workflow_id": workflow.workflow_id,
                            "output": output_name,
                            "error": (
                                "slice payload length mismatch: "
                                f"expected={workflow.slice_length} got={len(values)}"
                            ),
                        },
                    )
                    merged_without_errors = False
                    continue
                target = buffers.setdefault(output_name, [None] * total_length)
                if len(target) != total_length:
                    raise RuntimeError(
                        f"Inconsistent buffer size for {public_name}:{output_name}"
                    )
                overlap = [idx for idx in range(start, stop) if target[idx] is not None]
                if overlap:
                    append_error(
                        state,
                        {
                            "graph": public_name,
                            "slice_index": workflow.slice_index,
                            "workflow_id": workflow.workflow_id,
                            "output": output_name,
                            "error": (
                                f"overlapping slice assignment at indices {overlap}"
                            ),
                        },
                    )
                    merged_without_errors = False
                for idx, value in enumerate(values, start=start):
                    target[idx] = value
            return merged_without_errors

        def finalize_state(state: RequestState) -> None:
            finalized_outputs: dict[str, dict[str, list[str]]] = {}
            finalized_histories: dict[str, dict[str, list[Any]]] = {}
            for public_name, output_map in state.output_buffers.items():
                for output_name, values in output_map.items():
                    missing = [idx for idx, value in enumerate(values) if value is None]
                    if missing:
                        append_error(
                            state,
                            {
                                "graph": public_name,
                                "output": output_name,
                                "error": f"missing output indices {missing}",
                            },
                        )
                    finalized_outputs.setdefault(public_name, {})[output_name] = [
                        str(value) if value is not None else "" for value in values
                    ]
            for public_name, output_map in state.chat_history_buffers.items():
                for output_name, values in output_map.items():
                    missing = [idx for idx, value in enumerate(values) if value is None]
                    if missing:
                        append_error(
                            state,
                            {
                                "graph": public_name,
                                "output": output_name,
                                "error": f"missing chat history indices {missing}",
                            },
                        )
                    finalized_histories.setdefault(public_name, {})[output_name] = [
                        value if value is not None else [] for value in values
                    ]
            state.outputs = finalized_outputs
            state.chat_histories = finalized_histories

        affected_requests: set[str] = set()
        for workflow in batch.workflows:
            request_id = workflow.request_id
            state = self._requests.get(request_id)
            if state is None:
                continue
            affected_requests.add(request_id)

            if request_id in cancelled_requests:
                append_error(
                    state,
                    {
                        "request_cancelled": request_id,
                        "execution_request_id": execution_request_id,
                        "graph": workflow.public_graph_name,
                        "slice_index": workflow.slice_index,
                        "workflow_id": workflow.workflow_id,
                    },
                )
                state.pending_workflows.discard(workflow.workflow_id)
                continue

            if error:
                append_error(
                    state,
                    {
                        "batch_error": redact_secrets_in_text(str(error)),
                        "execution_request_id": execution_request_id,
                        "graph": workflow.public_graph_name,
                        "slice_index": workflow.slice_index,
                        "workflow_id": workflow.workflow_id,
                    },
                )

            if workflow.workflow_id in batch_outputs:
                merged_successfully = merge_slice_payload(
                    state,
                    workflow,
                    batch_outputs[workflow.workflow_id],
                    is_history=False,
                )
                if merged_successfully:
                    mark_successful_input_completion(state, workflow)
            elif error is None:
                append_error(
                    state,
                    {
                        "missing_output": workflow.workflow_id,
                        "execution_request_id": execution_request_id,
                        "graph": workflow.public_graph_name,
                        "slice_index": workflow.slice_index,
                    },
                )
                self.logger.warning(
                    "Missing output for workflow %s (graph=%s, slice=%d, request=%s)",
                    workflow.workflow_id,
                    workflow.public_graph_name,
                    workflow.slice_index,
                    request_id,
                )
            if workflow.workflow_id in batch_histories:
                merge_slice_payload(
                    state,
                    workflow,
                    batch_histories[workflow.workflow_id],
                    is_history=True,
                )
            state.pending_workflows.discard(workflow.workflow_id)

        if error and task_node_map:
            for request_id in affected_requests:
                state = self._requests.get(request_id)
                if state is None:
                    continue
                append_error(
                    state,
                    {
                        "batch_id": batch_id,
                        "execution_request_id": execution_request_id,
                        "task_node_map": task_node_map,
                    },
                )

        for request_id in affected_requests:
            state = self._requests.get(request_id)
            if state is None or state.pending_workflows or not state.ready:
                continue
            finalize_state(state)
            response = LumilakeResponse(
                outputs=state.outputs,
                error_info=state.error_info,
                chat_histories=state.chat_histories,
            )
            await state.handler.put_result(response)
            # Keep request state available for progress polling after completion.

    def _row_gather_runner(
        self,
        batch_request_info: RequestInfo,
        journal: RowJournal,
    ) -> RowServiceOwner:
        """The gather runner of one row-repeat batch: its journaled service owner."""
        execution_id = batch_request_info.request_id
        member_ids = set(batch_request_info.member_request_ids)

        async def _is_cancelled() -> bool:
            if await self.runtime_manager.is_request_cancelled(execution_id):
                return True
            if not member_ids:
                return False
            cancelled = await self._collect_cancelled_requests(member_ids)
            return len(cancelled) == len(member_ids)

        return RowServiceOwner.for_context(
            plans=batch_request_info.runtime_graph.row_repeats,
            placements=batch_request_info.row_placements,
            journal=journal,
            is_cancelled=_is_cancelled,
        )

    async def _run_row_batch(
        self,
        batch_request_info: RequestInfo,
        schedule: Schedule,
        selected_workers: list[str],
        *,
        execution_request_id: str,
    ) -> dict[str, Any]:
        """Run one row-repeat batch through RowExecution and its service owner."""
        graph = batch_request_info.runtime_graph
        job_ids = sorted(batch_request_info.member_request_ids)
        job_id = job_ids[0] if job_ids else execution_request_id
        journal = RowJournal(
            get_job_storage(),
            job_id,
            execution_request_id,
        )
        journal.start()
        owner = self._row_gather_runner(batch_request_info, journal)
        execution = RowExecution(self.runtime_manager, owner)
        try:
            result = await execution.execute(
                batch_request_info,
                schedule,
                selected_workers,
            )
            await owner.close()
            await journal.close()
        except BaseException:
            try:
                await owner.close()
            except Exception:
                self.logger.exception(
                    "Closing row services after failure left errors (batch %s)",
                    batch_request_info.batch_id,
                )
            try:
                await journal.close()
            except Exception:
                self.logger.exception(
                    "Closing row journal after failure left errors (batch %s)",
                    batch_request_info.batch_id,
                )
            services = journal.services()
            if services:
                await self._register_row_service_workflows(
                    execution_request_id, services
                )
            raise
        if result.chat_usage.prompt_tokens or result.chat_usage.completion_tokens:
            for request_id in batch_request_info.member_request_ids:
                state = self._requests.get(request_id)
                if state is not None:
                    state.row_chat_prompt_tokens += result.chat_usage.prompt_tokens
                    state.row_chat_completion_tokens += (
                        result.chat_usage.completion_tokens
                    )
        services = journal.services()
        if services:
            await self._register_row_service_workflows(execution_request_id, services)
        outputs = {
            node_id: value
            for node_id, value in result.flat_outputs.items()
            if node_id in graph.output_node_map
        }
        histories = {
            node_id: value
            for node_id, value in result.chat_histories.items()
            if node_id in graph.output_node_map
        }
        return {
            "flat_outputs": outputs,
            "chat_histories": histories,
            "task_node_map": dict(result.task_node_map),
        }

    async def _register_row_service_workflows(
        self,
        execution_request_id: str,
        services: tuple[ManifestService, ...],
    ) -> None:
        """Record the batch's journaled service workflows for cancel and traces."""
        for service in services:
            if service.workflow_id is None or service.task_id is None:
                continue
            self.runtime_manager.register_service_workflow(
                execution_request_id,
                f"row-service-{service.submit_id}",
                service.workflow_id,
                service.task_id,
            )

    async def _process_batch(
        self,
        batch: BatchSelection,
        batch_id: str,
        selected_workers: list[str],
        worker_profiles: dict[str, WorkerProfile],
        *,
        execution_request_id: str,
        member_request_ids: set[str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        Process a single batch of graphs on a selected worker.

        Parameters
        ----------
        batch : BatchSelection
            Selected batch metadata including workflows and graphs
        batch_id : str
            Identifier for this batch
        selected_workers : list[str]
            Workers selected to execute this batch.
        worker_profiles : dict[str, WorkerProfile]
            Worker placement facts for optimizer scheduling.

        Returns
        -------
        tuple[dict[str, Any], dict[str, Any]]
            (outputs, chat_histories) for this batch, keyed by workflow id
        """
        if not batch.workflows:
            raise ValueError("No workflows in batch")

        if await self._should_cancel_execution(
            execution_request_id,
            member_request_ids,
        ):
            self.logger.info(
                "Skipping batch %s for execution request %s (all members cancelled)",
                batch_id,
                execution_request_id,
            )
            raise RequestCancelledError(execution_request_id)

        grouped_workflows = self._group_workflows_by_parent_workflow(batch.workflows)
        for group_key, workflows in grouped_workflows.items():
            if len(workflows) > 1:
                self.logger.info(
                    "Coalescing %d slices under parent workflow %s in batch %s "
                    "(members=%s)",
                    len(workflows),
                    group_key,
                    batch_id,
                    [item.workflow_id for item in workflows],
                )

        data_profile_sources: dict[str, list[DataProfileSource]] = {}
        for group_key, workflows in grouped_workflows.items():
            ordered_workflows = sorted(
                workflows,
                key=lambda item: (
                    item.request_id,
                    item.public_graph_name,
                    item.slice_index,
                    item.workflow_id,
                ),
            )
            candidate_sources: list[DataProfileSource] = []
            seen: set[tuple[str, str]] = set()
            seen_orgs: set[str] = set()
            ordered_org_ids: list[str] = []
            for item in ordered_workflows:
                org_id = item.config.org_id
                if org_id in seen_orgs:
                    continue
                seen_orgs.add(org_id)
                ordered_org_ids.append(org_id)
            for org_id in ordered_org_ids:
                source = DataProfileSource(task_key=group_key, org_id=org_id)
                dedupe_key = (source.task_key, source.org_id)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                candidate_sources.append(source)
            for item in ordered_workflows:
                source = DataProfileSource(
                    task_key=self._request_data_profile_task_key(item),
                    org_id=item.config.org_id,
                )
                dedupe_key = (source.task_key, source.org_id)
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                candidate_sources.append(source)
            data_profile_sources[group_key] = candidate_sources

        runtime_graphs_by_name: dict[str, Any] = {}
        data_profile_graphs_by_name: dict[str, Any] = {}
        for group_key, workflows in grouped_workflows.items():
            varying_input_keys = sorted(
                {key for item in workflows for key in item.varying_input_keys}
            )
            if len(workflows) == 1:
                self.logger.info(
                    "Single-slice workflow group %s; skipping varying-input literal"
                    " rewrite",
                    group_key,
                )
            try:
                merged_compiled = self._merge_group_compiled_graph(workflows)
            except Exception:
                self.logger.exception(
                    "Failed to coalesce workflow group %s (slices=%d,"
                    " varying_input_keys=%s)",
                    group_key,
                    len(workflows),
                    varying_input_keys,
                )
                raise

            rewrite_hits: dict[str, int] = {}
            candidate_hits = merged_compiled._coalesce_rewrite_hits
            if isinstance(candidate_hits, dict):
                rewrite_hits = {
                    str(key): int(value) for key, value in candidate_hits.items()
                }

            merged_input_lengths: dict[str, int] = {}
            if isinstance(merged_compiled, CompiledGraph):
                merged_input_lengths = {
                    input_key: len(values)
                    for input_key, values in merged_compiled.inputs.items()
                }
            self.logger.info(
                "Coalesced workflow group %s (slices=%d, varying_input_keys=%s,"
                " merged_input_lengths=%s, rewrite_hits=%s)",
                group_key,
                len(workflows),
                varying_input_keys,
                merged_input_lengths,
                rewrite_hits,
            )
            runtime_graphs_by_name[group_key] = self._runtime_builder.build(
                merged_compiled,
                node_prefix=group_key,
            )
            if not envs.LUMILAKE_DISABLE_DATA_PROFILE:
                data_profile_graphs_by_name[group_key] = self._runtime_builder.build(
                    merged_compiled,
                    task_type_override="data_profile",
                    node_prefix=group_key,
                )

        merged_graph, output_mapping, dedup_mapping = self.optimizer.optimize_graphs(
            runtime_graphs_by_name
        )
        merged_data_profile_graph, _, _ = self.optimizer.optimize_graphs(
            data_profile_graphs_by_name
        )
        # Attribute every canonical (post-dedup) node to the member requests
        # whose pre-dedup graphs contributed it. A task that was deduplicated
        # across jobs counts toward each job that requested it; usage sums it
        # once per owning job, which is exactly once per requesting job.
        task_owner_members: dict[str, set[str]] = {}
        for group_key, graph in runtime_graphs_by_name.items():
            group_request_id = group_key.split("::")[1]
            for runtime_ids in graph.dsl_to_runtime.values():
                for node_id in runtime_ids:
                    canonical = dedup_mapping.get(node_id, node_id)
                    task_owner_members.setdefault(canonical, set()).add(
                        group_request_id
                    )
        total_nodes = merged_graph.node_count
        output_nodes = len(merged_graph.output_node_map)
        self.runtime_manager.mark_batch_pending(
            execution_request_id,
            batch_id,
            total_nodes,
            output_nodes,
        )
        self.runtime_manager.mark_batch_running(execution_request_id, batch_id)
        raw_nodes_by_request: dict[str, int] = {}
        for workflow in batch.workflows:
            raw_nodes_by_request[workflow.request_id] = (
                raw_nodes_by_request.get(workflow.request_id, 0)
                + workflow.runtime_graph.node_count
            )
        total_raw_nodes = sum(raw_nodes_by_request.values())
        optimized_nodes_by_request: dict[str, int] = {}
        assigned = 0
        request_order = sorted(raw_nodes_by_request.keys())
        for request_id in request_order:
            raw_nodes = raw_nodes_by_request[request_id]
            optimized = (
                0
                if total_raw_nodes <= 0
                else (total_nodes * raw_nodes) // total_raw_nodes
            )
            optimized_nodes_by_request[request_id] = optimized
            assigned += optimized
        remainder = total_nodes - assigned
        for request_id in request_order:
            if remainder <= 0:
                break
            optimized_nodes_by_request[request_id] += 1
            remainder -= 1
        for request_id, optimized_nodes in optimized_nodes_by_request.items():
            state = self._requests.get(request_id)
            if state is None:
                continue
            counts = state.batch_node_counts.get(batch_id)
            if counts is None:
                raise RuntimeError(
                    f"Missing batch node counts for request {request_id} ({batch_id})"
                )
            if counts.get("optimized", 0):
                raise RuntimeError(
                    f"Batch optimized nodes already recorded for request {request_id}"
                    f" ({batch_id})"
                )
            state.processing_runtime_nodes_optimized += optimized_nodes
            counts["optimized"] = optimized_nodes

        cache_owner_request_id = batch.workflows[0].request_id
        for workflow in batch.workflows:
            if workflow.request_id in member_request_ids:
                cache_owner_request_id = workflow.request_id
                break
        cache_state = self._requests.get(cache_owner_request_id)

        batch_request_info = RequestInfo(
            request_id=execution_request_id,
            runtime_graphs=runtime_graphs_by_name,
            data_profile_graphs=data_profile_graphs_by_name,
            data_profile_sources=data_profile_sources,
            hardware_requirements=batch.config.hardware_requirements,
            member_request_ids=set(member_request_ids),
            task_owner_members=task_owner_members,
            gpu_worker_ids={
                worker for worker in selected_workers if worker_profiles[worker].has_gpu
            },
        )
        batch_request_info.batch_id = batch_id
        batch_request_info.runtime_graph = merged_graph
        batch_request_info.data_profile_graph = merged_data_profile_graph
        batch_request_info.output_node_map = output_mapping

        schedule: Schedule | None = None
        cache_key = self._build_plan_cache_key(selected_workers, grouped_workflows)
        normalized_data_profile_results: (
            dict[str, list[DataProfileResultRow]] | None
        ) = None
        cache_hit = False

        if cache_state is not None:
            cached = cache_state.plan_cache.get(cache_key)
        else:
            cached = None
        if cached is not None:
            try:
                schedule = copy.deepcopy(cached.schedule)
                normalized_data_profile_results = copy.deepcopy(
                    cached.data_profile_results
                )
                self._validate_schedule(
                    schedule,
                    selected_workers,
                    set(batch_request_info.runtime_graph.nodes),
                )
                cache_hit = True
                self.logger.info(
                    "Plan cache hit for execution request %s (batch %s, key=%s"
                    " owner=%s)",
                    execution_request_id,
                    batch_id,
                    cache_key[:12],
                    cache_owner_request_id,
                )
            except Exception:
                self.logger.info(
                    "Plan cache invalid for execution request %s (batch %s, key=%s);"
                    " recomputing",
                    execution_request_id,
                    batch_id,
                    cache_key[:12],
                )
                cached = None

        if cached is None:
            if await self._should_cancel_execution(
                execution_request_id,
                member_request_ids,
            ):
                self.logger.info(
                    "Skipping data profile for batch %s (execution request %s"
                    " cancelled)",
                    batch_id,
                    execution_request_id,
                )
                raise RequestCancelledError(execution_request_id)
            self.logger.debug("Starting data profile for batch %s", batch_id)

            async def _is_data_profile_cancelled() -> bool:
                return await self._should_cancel_execution(
                    execution_request_id,
                    member_request_ids,
                )

            if envs.LUMILAKE_DISABLE_DATA_PROFILE:
                self.logger.info(
                    "Skipping collect_data_profile for batch %s "
                    "(LUMILAKE_DISABLE_DATA_PROFILE)",
                    batch_id,
                )
                normalized_data_profile_results = {}
            else:
                normalized_data_profile_results = await collect_data_profile(
                    request_id=execution_request_id,
                    data_profile_graphs=batch_request_info.data_profile_graphs,
                    data_profile_sources=batch_request_info.data_profile_sources,
                    cancellation_callback=_is_data_profile_cancelled,
                    logger=self.logger,
                )
            profile_uri = await asyncio.to_thread(
                self._save_runtime_artifact,
                batch_request_info,
                "flowmesh_data_profile_result.yaml",
                yaml.dump(
                    {
                        key: [row.model_dump(mode="json") for row in rows]
                        for key, rows in normalized_data_profile_results.items()
                    },
                    default_flow_style=False,
                    sort_keys=False,
                ).encode("utf-8"),
                "application/x-yaml",
            )
            self.logger.debug(
                "Archived data profile for batch %s to %s",
                batch_id,
                profile_uri,
            )
            self.logger.debug(
                "Data profile completed for batch %s: %d tables",
                batch_id,
                len(normalized_data_profile_results),
            )

            schedule_start_time = time.perf_counter()
            async with self._optimizer_lock:
                self.logger.debug(
                    "Generating schedule for batch %s on workers %s",
                    batch_id,
                    selected_workers,
                )
                schedule = await self._generate_schedule_in_subprocess(
                    request_id=execution_request_id,
                    batch_id=batch_id,
                    optimizer_type=batch.config.optimizer_type or self._optimizer_type,
                    runtime_graph=batch_request_info.runtime_graph,
                    selected_workers=selected_workers,
                    worker_profiles=worker_profiles,
                    data_profile_results=normalized_data_profile_results,
                    member_request_ids=member_request_ids,
                    bearer_token=runtime_token_var.get(),
                )
                self.logger.debug("Schedule for batch %s: %s", batch_id, schedule)
            schedule_elapsed = time.perf_counter() - schedule_start_time
            self._record_optimizer_time(
                member_request_ids=member_request_ids,
                optimized_nodes_by_request=optimized_nodes_by_request,
                schedule_elapsed_seconds=schedule_elapsed,
            )
            self._validate_schedule(
                schedule,
                selected_workers,
                set(batch_request_info.runtime_graph.nodes),
            )
            if cache_state is not None:
                cache_state.plan_cache[cache_key] = PlanCacheEntry(
                    data_profile_results=copy.deepcopy(normalized_data_profile_results),
                    schedule=copy.deepcopy(schedule),
                )
            self.logger.info(
                "Plan cache miss for execution request %s (batch %s, key=%s owner=%s)",
                execution_request_id,
                batch_id,
                cache_key[:12],
                cache_owner_request_id,
            )
        if schedule is None or normalized_data_profile_results is None:
            raise RuntimeError(
                "Schedule generation failed to produce schedule/data profile results"
            )

        batch_request_info.row_placements = compute_row_placements(
            merged_graph.row_repeats,
            selected_workers,
            worker_profiles,
            batch.config.hardware_requirements,
        )
        has_row_repeats = RowExecution.has_row_repeats(batch_request_info)
        if not has_row_repeats:
            require_no_row_repeats(
                batch_request_info.runtime_graphs.values(),
                "LumilakeServer._process_batch",
            )
        # Step 3: Submit to runtime backend with schedule hint and worker assignment
        if await self._should_cancel_execution(
            execution_request_id,
            member_request_ids,
        ):
            self.logger.info(
                "Skipping runtime submission for batch %s (execution request %s"
                " cancelled)",
                batch_id,
                execution_request_id,
            )
            raise RequestCancelledError(execution_request_id)
        self.logger.debug(
            "Submitting batch %s to runtime (workers: %s)",
            batch_id,
            selected_workers,
        )
        try:
            if has_row_repeats:
                connector_result = await self._run_row_batch(
                    batch_request_info,
                    schedule,
                    selected_workers,
                    execution_request_id=execution_request_id,
                )
            else:
                connector_result = await self.runtime_manager.process_request(
                    batch_request_info,
                    schedule,
                    selected_workers,
                )
        except RequestCancelledError:
            raise
        except Exception as exc:
            raise RuntimeExecutionError(exc) from exc
        flat_outputs = connector_result["flat_outputs"]
        chat_histories = connector_result["chat_histories"]
        task_node_map = connector_result.get("task_node_map")
        if isinstance(task_node_map, dict):
            for request_id in member_request_ids:
                state = self._requests.get(request_id)
                if state is not None:
                    state.task_node_map[batch_id] = dict(task_node_map)
        self.logger.debug(
            "Batch %s completed: %d outputs (cache_hit=%s)",
            batch_id,
            len(flat_outputs),
            cache_hit,
        )

        # Step 5: Remap outputs to public workflow names, then demux to slices.
        grouped_outputs: dict[str, dict[str, list[Any]]] = {}
        grouped_histories: dict[str, dict[str, list[Any]]] = {}
        direct_outputs: dict[str, dict[str, list[Any]]] = {}
        direct_histories: defaultdict[str, dict[str, list[Any]]] = defaultdict(dict)
        group_workflow_prefixes: dict[str, list[tuple[str, Any]]] = {}
        for group_key, workflows in grouped_workflows.items():
            ordered = sorted(
                workflows,
                key=lambda item: len(item.workflow_id),
                reverse=True,
            )
            group_workflow_prefixes[group_key] = [
                (f"{item.workflow_id}__", item) for item in ordered
            ]

        def match_workflow_for_group_node(group_key: str, node_id: str) -> Any | None:
            for prefix, workflow in group_workflow_prefixes.get(group_key, ()):
                if node_id.startswith(prefix):
                    return workflow
            return None

        runtime_graph = batch_request_info.runtime_graph
        list_lambda_dependent_nodes = runtime_graph.list_lambda_cardinality_nodes()
        own_row_count_nodes = runtime_graph.own_row_count_nodes()
        list_lambda_outputs = {
            (group_key, output_name)
            for node_id, (group_key, output_name) in output_mapping.items()
            if node_id in list_lambda_dependent_nodes
        }
        own_row_count_outputs = {
            (group_key, output_name)
            for node_id, (group_key, output_name) in output_mapping.items()
            if node_id in own_row_count_nodes
        }
        whole_run_outputs = list_lambda_outputs | own_row_count_outputs
        for outputs, own_row_count in (
            (list_lambda_outputs, False),
            (own_row_count_outputs, True),
        ):
            for group_key, output_name in outputs:
                group_slices = grouped_workflows.get(group_key, [])
                if len(group_slices) != 1:
                    continue
                (single_workflow,) = group_slices
                state = self._requests.get(single_workflow.request_id)
                if state is not None:
                    if own_row_count:
                        registered = state.own_row_count_outputs
                    else:
                        registered = state.list_lambda_outputs
                    registered.setdefault(single_workflow.workflow_id, set()).add(
                        output_name
                    )

        for node_id, outputs in flat_outputs.items():
            mapping = output_mapping.get(node_id)
            if mapping is None:
                raise ValueError(f"Missing output mapping for runtime node {node_id}")
            group_key, output_name = mapping
            if not isinstance(outputs, list):
                raise ValueError(
                    f"Expected list output for node {node_id}, got"
                    f" {type(outputs).__name__}"
                )
            matched_workflow = match_workflow_for_group_node(group_key, node_id)
            if (group_key, output_name) in whole_run_outputs:
                group_slices = grouped_workflows.get(group_key, [])
                if len(group_slices) != 1:
                    raise ValueError(
                        f"Whole-run output cannot be split across slices: {output_name}"
                        f" covers {len(group_slices)} slice(s) in group {group_key},"
                        f" produced by {WHOLE_RESULT_LAMBDA_WORDS}, an inner, full or"
                        " many_to_many join, or a step below either; each yields one"
                        " value per run and cannot be partitioned per slice."
                    )
                (single_workflow,) = group_slices
                direct_outputs.setdefault(single_workflow.workflow_id, {})[
                    output_name
                ] = outputs
                continue
            if matched_workflow is not None:
                if len(outputs) != matched_workflow.slice_length:
                    raise ValueError(
                        "Output length mismatch for workflow slice "
                        f"{matched_workflow.workflow_id}:{output_name}. "
                        f"expected={matched_workflow.slice_length} got={len(outputs)}"
                    )
                direct_outputs.setdefault(matched_workflow.workflow_id, {})[
                    output_name
                ] = outputs
                continue
            grouped_outputs.setdefault(group_key, {}).setdefault(
                output_name, []
            ).extend(outputs)
        for node_id, history in chat_histories.items():
            mapping = output_mapping.get(node_id)
            if mapping is None:
                raise ValueError(f"Missing output mapping for runtime node {node_id}")
            group_key, output_name = mapping
            if not isinstance(history, list):
                raise ValueError(
                    f"Expected list history for node {node_id}, got"
                    f" {type(history).__name__}"
                )
            matched_workflow = match_workflow_for_group_node(group_key, node_id)
            if (group_key, output_name) in whole_run_outputs:
                group_slices = grouped_workflows.get(group_key, [])
                if len(group_slices) != 1:
                    raise ValueError(
                        f"Whole-run history cannot be split across slices:"
                        f" {output_name} covers {len(group_slices)} slice(s) in group"
                        f" {group_key}, produced by {WHOLE_RESULT_LAMBDA_WORDS}, an"
                        " inner, full or many_to_many join, or a step below either;"
                        " each yields one value per run and cannot be partitioned per"
                        " slice."
                    )
                (single_workflow,) = group_slices
                direct_histories[single_workflow.workflow_id][output_name] = history
                continue
            if matched_workflow is not None:
                if len(history) != matched_workflow.slice_length:
                    raise ValueError(
                        "History length mismatch for workflow slice "
                        f"{matched_workflow.workflow_id}:{output_name}. "
                        f"expected={matched_workflow.slice_length} got={len(history)}"
                    )
                direct_histories[matched_workflow.workflow_id][output_name] = history
                continue
            grouped_histories.setdefault(group_key, {}).setdefault(
                output_name, []
            ).extend(history)

        remapped_outputs: dict[str, dict[str, Any]] = {
            workflow_id: dict(outputs)
            for workflow_id, outputs in direct_outputs.items()
        }
        remapped_histories: dict[str, dict[str, Any]] = {
            workflow_id: dict(histories)
            for workflow_id, histories in direct_histories.items()
        }
        for group_key, workflows in grouped_workflows.items():
            ordered = sorted(workflows, key=lambda item: item.slice_index)
            if any(item.whole_set for item in ordered):
                # A whole-set slice's outputs are already complete, so copy them
                # through instead of requiring one value per declared row.
                (whole_set_slice,) = ordered
                remapped_outputs.setdefault(whole_set_slice.workflow_id, {}).update(
                    grouped_outputs.get(group_key, {})
                )
                remapped_histories.setdefault(whole_set_slice.workflow_id, {}).update(
                    grouped_histories.get(group_key, {})
                )
                continue
            total_slice_len = sum(item.slice_length for item in ordered)
            group_outputs = grouped_outputs.get(group_key, {})
            for output_name, values in group_outputs.items():
                if len(values) != total_slice_len:
                    raise ValueError(
                        "Output length mismatch for merged workflow"
                        f" {group_key}:{output_name}. expected={total_slice_len}"
                        f" got={len(values)}"
                    )
                offset = 0
                for workflow in ordered:
                    next_offset = offset + workflow.slice_length
                    workflow_outputs = remapped_outputs.setdefault(
                        workflow.workflow_id, {}
                    )
                    if output_name in workflow_outputs:
                        raise ValueError(
                            "Duplicate output assignment for workflow "
                            f"{workflow.workflow_id}:{output_name}"
                        )
                    workflow_outputs[output_name] = values[offset:next_offset]
                    offset = next_offset
            group_histories = grouped_histories.get(group_key, {})
            for output_name, values in group_histories.items():
                if len(values) != total_slice_len:
                    raise ValueError(
                        "History length mismatch for merged workflow"
                        f" {group_key}:{output_name}. expected={total_slice_len}"
                        f" got={len(values)}"
                    )
                offset = 0
                for workflow in ordered:
                    next_offset = offset + workflow.slice_length
                    workflow_histories = remapped_histories.setdefault(
                        workflow.workflow_id, {}
                    )
                    if output_name in workflow_histories:
                        raise ValueError(
                            "Duplicate history assignment for workflow "
                            f"{workflow.workflow_id}:{output_name}"
                        )
                    workflow_histories[output_name] = values[offset:next_offset]
                    offset = next_offset

        missing_outputs = set(batch.runtime_graphs.keys()) - set(
            remapped_outputs.keys()
        )
        if missing_outputs:
            self.logger.warning(
                "Batch %s missing outputs for %d workflow(s): %s",
                batch_id,
                len(missing_outputs),
                sorted(missing_outputs),
            )

        workflow_request_map = {
            workflow.workflow_id: workflow.request_id for workflow in batch.workflows
        }
        # The archive reads and writes behind relocation are blob calls, which
        # wait out an unavailability of several minutes, so they run off the
        # event loop rather than stalling every other request. One call, so an
        # artifact referenced by both an output and a history is copied once.
        remapped_outputs, remapped_histories = await asyncio.to_thread(
            self._relocate_artifacts_by_workflow,
            remapped_outputs,
            remapped_histories,
            workflow_request_map=workflow_request_map,
            source_request_id=execution_request_id,
        )

        return remapped_outputs, remapped_histories

    def _relocate_artifacts_by_workflow(
        self,
        outputs: dict[str, Any],
        histories: dict[str, Any],
        *,
        workflow_request_map: dict[str, str],
        source_request_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Relocate each workflow's outputs and histories to its request id.

        Both maps share one cache, so an artifact read from either is copied
        once per target request.
        """
        cache: dict[tuple[str, str], str] = {}
        relocated_outputs: dict[str, Any] = {}
        for workflow_id, payload in outputs.items():
            relocated_outputs[workflow_id] = self._relocate_artifacts_for_request(
                payload,
                source_request_id=source_request_id,
                target_request_id=workflow_request_map[workflow_id],
                cache=cache,
            )
        relocated_histories: dict[str, Any] = {}
        for workflow_id, payload in histories.items():
            relocated_histories[workflow_id] = self._relocate_artifacts_for_request(
                payload,
                source_request_id=source_request_id,
                target_request_id=workflow_request_map[workflow_id],
                cache=cache,
            )
        return relocated_outputs, relocated_histories

    @staticmethod
    def _optimizer_progress_interval_s() -> float:
        raw = envs.LUMILAKE_POLL_INTERVAL_SECONDS
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return 5.0
        if not math.isfinite(value) or value <= 0:
            return 5.0
        return value

    @staticmethod
    def _optimizer_subprocess_timeout_s() -> float:
        raw = envs.LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return 60.0
        if not math.isfinite(value) or value <= 0:
            return 60.0
        return value

    async def _generate_schedule_in_subprocess(
        self,
        *,
        request_id: str,
        batch_id: str,
        optimizer_type: str,
        runtime_graph: Any,
        selected_workers: list[str],
        worker_profiles: dict[str, WorkerProfile],
        data_profile_results: dict[str, list[DataProfileResultRow]],
        member_request_ids: set[str] | None = None,
        bearer_token: str | None = None,
    ) -> Schedule:
        ctx = mp.get_context("spawn")
        result_queue: Any = ctx.Queue(maxsize=1)
        process = ctx.Process(
            target=_optimizer_subprocess_entry,
            args=(
                optimizer_type,
                runtime_graph,
                selected_workers,
                worker_profiles,
                data_profile_results,
                result_queue,
                bearer_token,
            ),
        )
        interval_s = self._optimizer_progress_interval_s()
        timeout_s = self._optimizer_subprocess_timeout_s()
        next_log_at = time.perf_counter() + interval_s
        start_time = time.perf_counter()
        started = False
        try:
            process.start()
            started = True
            self.logger.info(
                "Optimizer subprocess started for request %s batch %s (pid=%s,"
                " type=%s)",
                request_id,
                batch_id,
                process.pid,
                optimizer_type,
            )
            payload: Any = None
            while process.is_alive():
                try:
                    payload = result_queue.get_nowait()
                except queue.Empty:
                    pass
                if payload is not None:
                    break
                should_cancel = await self.runtime_manager.is_request_cancelled(
                    request_id
                )
                if (
                    not should_cancel
                    and member_request_ids
                    and await self._should_cancel_execution(
                        request_id, member_request_ids
                    )
                ):
                    should_cancel = True
                if should_cancel:
                    self.logger.info(
                        "Terminating optimizer subprocess due to cancellation:"
                        " request=%s batch=%s pid=%s",
                        request_id,
                        batch_id,
                        process.pid,
                    )
                    process.terminate()
                    process.join(timeout=2)
                    raise RequestCancelledError(request_id)
                now = time.perf_counter()
                elapsed = now - start_time
                if elapsed >= timeout_s:
                    self.logger.error(
                        "Optimizer subprocess timed out after %.1fs: request=%s"
                        " batch=%s pid=%s",
                        elapsed,
                        request_id,
                        batch_id,
                        process.pid,
                    )
                    process.terminate()
                    process.join(timeout=2)
                    if process.is_alive():
                        self.logger.error(
                            "Force-killing optimizer subprocess after timeout:"
                            " request=%s batch=%s pid=%s",
                            request_id,
                            batch_id,
                            process.pid,
                        )
                        process.kill()
                        process.join(timeout=2)
                    raise RuntimeError(
                        "Optimizer subprocess timed out after "
                        f"{timeout_s:.1f}s for request={request_id} batch={batch_id}"
                    )
                if now >= next_log_at:
                    self.logger.info(
                        "Optimizer subprocess still running: request=%s batch=%s pid=%s"
                        " elapsed=%.1fs",
                        request_id,
                        batch_id,
                        process.pid,
                        elapsed,
                    )
                    next_log_at = now + interval_s
                await asyncio.sleep(0.2)

            process.join(timeout=1)
            if payload is None:
                try:
                    payload = result_queue.get(timeout=1)
                except queue.Empty as exc:
                    raise RuntimeError(
                        "Optimizer subprocess exited without result payload: "
                        f"request={request_id} batch={batch_id}"
                        f" exitcode={process.exitcode}"
                    ) from exc
            if not isinstance(payload, dict):
                raise RuntimeError(
                    "Optimizer subprocess returned invalid payload type: "
                    f"{type(payload).__name__}"
                )
            if not bool(payload.get("ok")):
                error = str(payload.get("error", "unknown error"))
                tb = str(payload.get("traceback", "")).strip()
                details = f"{error}\n{tb}" if tb else error
                raise RuntimeError(
                    "Optimizer subprocess failed for "
                    f"request={request_id} batch={batch_id}: {details}"
                )
            schedule = payload.get("schedule")
            if not isinstance(schedule, Schedule):
                raise RuntimeError(
                    "Optimizer subprocess returned invalid schedule payload: "
                    f"{type(schedule).__name__}"
                )
            self.logger.info(
                "Optimizer subprocess finished for request %s batch %s in %.2fs",
                request_id,
                batch_id,
                time.perf_counter() - start_time,
            )
            return schedule
        except asyncio.CancelledError:
            if started and process.is_alive():
                self.logger.info(
                    "Terminating optimizer subprocess due to task cancellation:"
                    " request=%s batch=%s pid=%s",
                    request_id,
                    batch_id,
                    process.pid,
                )
                process.terminate()
                process.join(timeout=2)
            raise
        finally:
            if started and process.is_alive():
                process.terminate()
                process.join(timeout=2)
            try:
                result_queue.close()
                result_queue.join_thread()
            except (OSError, ValueError) as exc:
                # Queue cleanup races: handle (already-closed / broken pipe)
                # are documented mp.Queue teardown failures we can't avoid.
                # Anything else should propagate.
                self.logger.debug(
                    "Optimizer result queue cleanup raised %s: %s",
                    type(exc).__name__,
                    exc,
                )

    async def _process_request(self, handler: RequestHandler) -> LumilakeResponse:
        if self._event_loop is None:
            raise RuntimeError("Server has not been started.")

        if await self.runtime_manager.is_request_cancelled(handler.request_id):
            self.logger.info("Request %s cancelled before enqueue.", handler.request_id)
            raise RequestCancelledError(handler.request_id)

        self.logger.info("Request %s received.", handler.request_id)

        start_time = time.perf_counter()
        await self._event_loop.add_event(handler)
        result = await handler.get_result()
        elapsed_time = time.perf_counter() - start_time

        if await self.runtime_manager.is_request_cancelled(handler.request_id):
            self.logger.info("Request %s cancelled.", handler.request_id)
            raise RequestCancelledError(handler.request_id)

        if result.error_info:
            self.logger.warning(
                "Request %s finished with errors (%.3f seconds, errors=%d).",
                handler.request_id,
                elapsed_time,
                len(result.error_info),
            )
        else:
            self.logger.info(
                "Request %s completed (%.3f seconds).",
                handler.request_id,
                elapsed_time,
            )
        return result

    async def preview_schedule(
        self,
        graphs: dict[str, CompiledGraph],
        *,
        request_id: str | None = None,
        data_profile_results: dict[str, list[DataProfileResultRow]] | None = None,
        data_profile_sources: dict[str, list[DataProfileSource]] | None = None,
        config: LumilakeRequestConfig | None = None,
    ) -> JobPreviewPayload:
        if not graphs:
            raise ValueError("No graphs provided for preview")

        resolved_request_id = request_id or f"preview-{unique_id()}"
        runtime_graphs_by_name = {
            name: self._runtime_builder.build(graph, node_prefix=name)
            for name, graph in graphs.items()
        }
        data_profile_graphs_by_name = (
            {
                name: self._runtime_builder.build(
                    graph, task_type_override="data_profile", node_prefix=name
                )
                for name, graph in graphs.items()
            }
            if not envs.LUMILAKE_DISABLE_DATA_PROFILE
            else {name: _empty_runtime_graph() for name in graphs}
        )
        if not any(graph.node_count > 0 for graph in runtime_graphs_by_name.values()):
            raise ValueError("Preview graph has no runtime nodes")

        workflow_slices = self._build_preview_workflow_slices(graphs)
        resolved_config = config or LumilakeRequestConfig(
            user_id=resolved_request_id, principal_id=resolved_request_id
        )

        base_quantums = self.config.queue_quantums or DEFAULT_QUANTUMS
        preview_quantums = {
            priority: max(default, len(graphs))
            for priority, default in base_quantums.items()
        }
        transient_jm = PriorityJobManager(
            optimizer=self.optimizer,
            quantums=preview_quantums,
            starvation_limit=self.config.starvation_limit,
            default_optimizer_type=self._optimizer_type,
            capacity_aware_selection=self.config.capacity_aware_selection,
            logger=self.logger,
        )
        job = Job(
            request_id=resolved_request_id,
            runtime_graphs=runtime_graphs_by_name,
            data_profile_graphs=data_profile_graphs_by_name,
            dsl_graphs=dict(graphs),
            workflow_slices=workflow_slices,
            config=resolved_config,
            api_credential_digest=self._api_credential_digest(
                self.runtime_manager.get_api_credential(resolved_request_id)
            ),
        )
        await transient_jm.enqueue(job)

        select_start = time.perf_counter()
        batch = await transient_jm.select_batch(
            max(self.config.batch_size, len(graphs))
        )
        select_elapsed = time.perf_counter() - select_start

        if batch is None:
            clustering_elapsed = 0.0
            selection_only_elapsed = 0.0
            batch_runtime_graphs = runtime_graphs_by_name
        else:
            clustering_elapsed = batch.clustering_seconds
            selection_only_elapsed = max(0.0, select_elapsed - clustering_elapsed)
            batch_runtime_graphs = batch.runtime_graphs

        merged_graph, _, _ = self.optimizer.optimize_graphs(batch_runtime_graphs)
        merged_nodes = set(merged_graph.nodes)
        if not merged_nodes:
            raise ValueError("Preview merged graph has no runtime nodes")

        (
            resolved_workers,
            resolved_worker_profiles,
        ) = await self._select_preview_workers_and_profiles(
            merged_graph, resolved_config.hardware_requirements
        )

        if data_profile_results is None:
            resolved_data_profile_results = await collect_data_profile(
                request_id=resolved_request_id,
                data_profile_graphs=data_profile_graphs_by_name,
                data_profile_sources=data_profile_sources,
                logger=self.logger,
            )
        else:
            resolved_data_profile_results = data_profile_results
        preview_optimizer_type = resolved_config.optimizer_type or self._optimizer_type
        if preview_optimizer_type != self._optimizer_type:
            preview_optimizer = create_optimizer(optimizer_type=preview_optimizer_type)
        else:
            preview_optimizer = self.optimizer
        optimize_start = time.perf_counter()
        async with self._optimizer_lock:
            schedule = await asyncio.to_thread(
                preview_optimizer.generate_schedule,
                merged_graph,
                resolved_workers,
                resolved_worker_profiles,
                resolved_data_profile_results,
            )
        optimizer_elapsed = time.perf_counter() - optimize_start
        self._validate_schedule(schedule, resolved_workers, merged_nodes)
        compute_row_placements(
            merged_graph.row_repeats,
            resolved_workers,
            resolved_worker_profiles,
            resolved_config.hardware_requirements,
        )

        return JobPreviewPayload(
            request_id=resolved_request_id,
            selected_workers=resolved_workers,
            worker_assignment=schedule.worker_assignment,
            runtime_graph_node_counts={
                name: graph.node_count for name, graph in runtime_graphs_by_name.items()
            },
            merged_runtime_node_count=merged_graph.node_count,
            selection_seconds=selection_only_elapsed,
            clustering_seconds=clustering_elapsed,
            optimization_seconds=optimizer_elapsed,
        )

    def _build_preview_workflow_slices(
        self, graphs: dict[str, CompiledGraph]
    ) -> dict[str, WorkflowSliceMeta]:
        workflow_slices: dict[str, WorkflowSliceMeta] = {}
        for graph_name, compiled_graph in graphs.items():
            lengths = [len(values) for values in compiled_graph.inputs.values()]
            total_length = max(lengths) if lengths else 1
            varying_input_keys = tuple(
                sorted(
                    key
                    for key, values in compiled_graph.inputs.items()
                    if len(values) > 1
                )
            )
            template_payload = compiled_graph.template_payload()
            template_hash = hashlib.sha256(
                json.dumps(
                    template_payload,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            workflow_slices[graph_name] = WorkflowSliceMeta(
                public_graph_name=graph_name,
                slice_index=0,
                slice_start=0,
                slice_length=total_length,
                total_length=total_length,
                template_hash=template_hash,
                varying_input_keys=varying_input_keys,
            )
        return workflow_slices

    async def request(self, request: LumilakeRequest) -> LumilakeResponse:
        try:
            graphs = self.parse_query(request.query)
        except Exception as e:
            err_message = f"Failed to parse query: {repr(e)}"
            self.logger.exception(err_message)
            return LumilakeResponse(error_info=[{"parsing": err_message}])

        return await self.execute(graphs, request.request_id, request.config)

    async def execute(
        self,
        graphs: dict[str, CompiledGraph],
        request_id: str | None = None,
        config: LumilakeRequestConfig | None = None,
        workflow_slices: dict[str, WorkflowSliceMeta] | None = None,
    ) -> LumilakeResponse:
        if request_id is None:
            request_id = unique_id()
        resolved_workflow_slices: dict[str, WorkflowSliceMeta] = {}
        for graph_name, compiled_graph in graphs.items():
            slice_meta = (
                None if workflow_slices is None else workflow_slices.get(graph_name)
            )
            if slice_meta is None:
                lengths = [len(values) for values in compiled_graph.inputs.values()]
                total_length = max(lengths) if lengths else 1
                varying_input_keys = tuple(
                    sorted(
                        key
                        for key, values in compiled_graph.inputs.items()
                        if len(values) > 1
                    )
                )
                template_payload = compiled_graph.template_payload()
                template_hash = hashlib.sha256(
                    json.dumps(
                        template_payload,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                slice_meta = WorkflowSliceMeta(
                    public_graph_name=graph_name,
                    slice_index=0,
                    slice_start=0,
                    slice_length=total_length,
                    total_length=total_length,
                    template_hash=template_hash,
                    varying_input_keys=varying_input_keys,
                )
            resolved_workflow_slices[graph_name] = slice_meta

        runtime_graphs = {
            name: self._runtime_builder.build(graph, node_prefix=name)
            for name, graph in graphs.items()
        }
        data_profile_graphs = (
            {
                name: self._runtime_builder.build(
                    graph, task_type_override="data_profile", node_prefix=name
                )
                for name, graph in graphs.items()
            }
            if not envs.LUMILAKE_DISABLE_DATA_PROFILE
            else {name: _empty_runtime_graph() for name in graphs}
        )
        handler = RequestHandler(
            runtime_graphs,
            data_profile_graphs,
            graphs,
            resolved_workflow_slices,
            request_id,
            config,
        )
        return await self._process_request(handler)

    def parse_query(self, query: dict[str, ParsedGraph]) -> dict[str, CompiledGraph]:
        return {
            name: Graph.from_entries(parsed).compile(**parsed.inputs)
            for name, parsed in query.items()
        }

    @classmethod
    def get_instance(cls, *args, **kwargs) -> Self:
        if cls._instance is None:
            cls._instance = cls(*args, **kwargs)
        return cls._instance

    @classmethod
    def get_started_instance(cls, *args, **kwargs) -> Self:
        """Asynchronously gets the server instance, starts it if not already

        It does not close the server instance after the context manager exits.
        """
        server = cls.get_instance(*args, **kwargs)
        if not server.is_started:
            server.start()
        return server

    @classmethod
    @contextmanager
    def serve_instance(cls, *args, **kwargs) -> Generator[Self, None, None]:
        """Asynchronously gets the server instance, starts it if not already

        It closes the server instance after the context manager exits.
        """
        server = cls.get_started_instance(*args, **kwargs)
        try:
            yield server
        finally:
            if server.is_started:
                server.close()
