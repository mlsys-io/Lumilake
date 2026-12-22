"""Owner of the per-row RepeatOp services: server gather runner and lifecycles.

One row-repeat job owns one journaled serve task and one journaled Python
child across all of its gathers. The serve task starts on the first chat
demand, the child on the first Python demand. Each submit id is appended and
committed to the journal before the workflow is submitted; an uncertain submit
is looked up by that submit id and never resubmitted. The gather runner drives
one ``GatherDriver`` per gather over one shared ``RowStepSink`` and closes the
sink after each gather while the two services stay alive for the next cut.
"""

import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, Self

import httpx
from flowmesh import AsyncFlowMesh
from flowmesh.exceptions import APIError
from flowmesh.models.tasks import TaskInfo
from pydantic import JsonValue

from lumilake_server.common import GenerationConfig
from lumilake_server.parser.constructs import ChatDoc, LambdaDoc
from lumilake_server.runtime.flowmesh_client import (
    flowmesh_for_context,
    flowmesh_for_server,
)
from lumilake_server.runtime.protocol import RequestCancelledError
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.row_gather import GatherDriver, GatherOutcome
from lumilake_server.runtime.row_journal import (
    JournalService,
    ManifestService,
    RowJournal,
    ServiceIssueRecord,
    ServiceStartedRecord,
)
from lumilake_server.runtime.row_placement import plan_worker, python_placement
from lumilake_server.runtime.row_python import (
    PythonStepSink,
    RowPythonPlacement,
)
from lumilake_server.runtime.row_python_helper import HostIpcHelper
from lumilake_server.runtime.row_python_programs import compile_row_python_plans
from lumilake_server.runtime.row_python_sink import (
    DEFAULT_MEMBER_SLACK_S,
    DEFAULT_OUTER_TTL_S,
    DEFAULT_READY_TIMEOUT_S,
    RowPythonError,
    RowPythonGate,
    RowPythonSink,
    RowPythonTaskHandle,
    RowPythonTaskState,
)
from lumilake_server.runtime.row_repeat import Clock
from lumilake_server.runtime.row_repeat_plan import (
    RowPlacement,
    RowRepeatPlan,
)
from lumilake_server.runtime.row_serve import (
    PROBE_VLLM_FLAGS,
    ProxyAccess,
    ServeChatSink,
    ServeTaskHandle,
    ServeTaskSpec,
)
from lumilake_server.runtime.row_sink import RowStepSink
from lumilake_server.runtime.runtime_manager import TaskMetadata

_SUBMIT_LOOKUP_SKEW = timedelta(minutes=2)
_DEFAULT_TTL_SECONDS = 3600.0


class RowServiceError(RuntimeError):
    """A row-repeat service could not be started or its submission is uncertain."""


class _ChildHandle:
    """Identifiers of one started child task."""

    def __init__(self, workflow_id: str, task_id: str) -> None:
        self._workflow_id = workflow_id
        self._task_id = task_id

    @property
    def workflow_id(self) -> str:
        return self._workflow_id

    @property
    def task_id(self) -> str:
        return self._task_id


class RowOwnerError(RuntimeError):
    """The owner could not build or run the gathers of one job."""


class RowServiceJournal(Protocol):
    """The journal calls a service lifecycle makes before and after a start."""

    async def append(self, record: Any) -> None: ...

    def barrier(self) -> int: ...

    async def wait_committed(self, target: int) -> None: ...

    def note_service_started(self, record: ServiceStartedRecord) -> None: ...


class RowOwnerFlowMesh(Protocol):
    """The FlowMesh calls the owner makes: submits, discovery and task reads."""

    @property
    def base_url(self) -> str: ...

    async def submit_workflow(self, workflow: dict[str, Any]) -> ServeTaskHandle: ...

    async def list_workflows(self) -> list[Any]: ...

    async def retrieve_task(self, task_id: str) -> TaskInfo: ...

    async def stop_task(self, task_id: str) -> None: ...

    async def cancel_workflow(self, workflow_id: str) -> None: ...


class _SdkOwnerFlowMesh:
    def __init__(self, fm: AsyncFlowMesh) -> None:
        self._fm = fm

    @property
    def base_url(self) -> str:
        return self._fm.base_url

    async def submit_workflow(self, workflow: dict[str, Any]) -> ServeTaskHandle:
        response = await self._fm.workflows.submit(workflow)
        return ServeTaskHandle(
            workflow_id=response.workflow_id, task_id=response.tasks[0].task_id
        )

    async def list_workflows(self) -> list[Any]:
        return await self._fm.workflows.list()

    async def retrieve_task(self, task_id: str) -> TaskInfo:
        return await self._fm.tasks.retrieve(task_id)

    async def stop_task(self, task_id: str) -> None:
        await self._fm.tasks.stop(task_id)

    async def cancel_workflow(self, workflow_id: str) -> None:
        await self._fm.workflows.cancel(workflow_id)


def _submit_id_of(task_info: TaskInfo) -> str | None:
    """The submit id an earlier attempt stamped on a task, if any."""
    try:
        metadata = TaskMetadata.model_validate(task_info.task.get("metadata"))
    except ValueError:
        return None
    if metadata.annotations is None or metadata.annotations.custom is None:
        return None
    return metadata.annotations.custom.lumilake_submit_id


async def find_submitted_workflow(
    flowmesh: RowOwnerFlowMesh,
    submit_id: str,
    since: datetime,
) -> tuple[str, str] | None:
    """The ``(workflow_id, task_id)`` of a workflow carrying ``submit_id``.

    Discovery only: it lists recent workflows and reads the first task
    document of each. A workflow missing, unnamed or unreadable is skipped.
    """
    try:
        workflows = await flowmesh.list_workflows()
    except (APIError, OSError):
        return None
    cutoff = since - _SUBMIT_LOOKUP_SKEW
    for workflow in workflows:
        workflow_id = getattr(workflow, "workflow_id", None)
        task_ids = getattr(workflow, "task_ids", None)
        submitted_at = getattr(workflow, "submitted_at", None)
        if not workflow_id or not task_ids or not submitted_at:
            continue
        try:
            if datetime.fromisoformat(str(submitted_at)) < cutoff:
                continue
        except ValueError:
            continue
        try:
            description = await flowmesh.retrieve_task(str(task_ids[0]))
        except (APIError, OSError):
            continue
        if _submit_id_of(description) == submit_id:
            return str(workflow_id), str(task_ids[0])
    return None


_SWEEP_SINCE = datetime(1970, 1, 1, tzinfo=UTC)


async def sweep_journaled_services(
    fm: AsyncFlowMesh,
    services: Sequence[ManifestService],
) -> int:
    """Cancel every journaled row service a restart left behind.

    Uses operator authority through ``fm``. A service with a started record is
    cancelled by its workflow id; an issue without a started record is looked
    up by its submit id and cancelled when found. A missing workflow is
    skipped; an unexpected FlowMesh error propagates so startup recovery
    retries the sweep.
    """
    flowmesh = _SdkOwnerFlowMesh(fm)
    swept = 0
    for service in services:
        workflow_id = service.workflow_id
        if workflow_id is None:
            found = await find_submitted_workflow(
                flowmesh, service.submit_id, _SWEEP_SINCE
            )
            if found is None:
                continue
            workflow_id = found[0]
        try:
            await flowmesh.cancel_workflow(workflow_id)
        except APIError as exc:
            if getattr(exc, "status_code", None) == 404:
                continue
            raise
        swept += 1
    return swept


async def _journal_service_issue(
    journal: RowServiceJournal,
    service: JournalService,
    plan_id: str,
    submit_id: str,
    worker_id: str,
) -> None:
    await journal.append(
        ServiceIssueRecord(
            service=service,
            plan_id=plan_id,
            submit_id=submit_id,
            worker_id=worker_id,
            recorded_at=time.time(),
        )
    )
    await journal.wait_committed(journal.barrier())


async def _journal_service_started(
    journal: RowServiceJournal,
    service: JournalService,
    plan_id: str,
    submit_id: str,
    workflow_id: str,
    task_id: str,
) -> None:
    record = ServiceStartedRecord(
        service=service,
        plan_id=plan_id,
        submit_id=submit_id,
        workflow_id=workflow_id,
        task_id=task_id,
        recorded_at=time.time(),
    )
    journal.note_service_started(record)
    await journal.append(record)


def _stamp_submit_id(workflow: dict[str, Any], submit_id: str) -> None:
    metadata = workflow.setdefault("metadata", {})
    annotations = metadata.setdefault("annotations", {})
    annotations["custom"] = {"lumilake_submit_id": submit_id}


class JournaledServeLifecycle:
    """A serve lifecycle that journals its submit id before starting."""

    def __init__(
        self,
        flowmesh: RowOwnerFlowMesh,
        spec: ServeTaskSpec,
        journal: RowServiceJournal,
        plan_id: str,
    ) -> None:
        self._flowmesh = flowmesh
        self._spec = spec
        self._journal = journal
        self._plan_id = plan_id

    @classmethod
    def for_flowmesh(
        cls,
        fm: AsyncFlowMesh,
        spec: ServeTaskSpec,
        journal: RowServiceJournal,
        plan_id: str,
    ) -> Self:
        return cls(_SdkOwnerFlowMesh(fm), spec, journal, plan_id)

    async def start(self, node_name: str) -> ServeTaskHandle:
        submit_id = uuid.uuid4().hex
        workflow = self._spec.workflow(node_name)
        _stamp_submit_id(workflow, submit_id)
        await _journal_service_issue(
            self._journal,
            JournalService.SERVE,
            self._plan_id,
            submit_id,
            self._spec.worker_id,
        )
        since = datetime.now(UTC)
        try:
            handle = await self._flowmesh.submit_workflow(workflow)
        except Exception as exc:
            found = await find_submitted_workflow(self._flowmesh, submit_id, since)
            if found is None:
                raise RowServiceError(
                    f"serve submit for plan '{self._plan_id}' is uncertain; no"
                    f" workflow carries submit id {submit_id}"
                ) from exc
            workflow_id, task_id = found
            handle = ServeTaskHandle(workflow_id=workflow_id, task_id=task_id)
        await _journal_service_started(
            self._journal,
            JournalService.SERVE,
            self._plan_id,
            submit_id,
            handle.workflow_id,
            handle.task_id,
        )
        return handle

    async def retrieve(self, task_id: str) -> TaskInfo:
        return await self._flowmesh.retrieve_task(task_id)

    async def stop(self, task_id: str) -> None:
        await self._flowmesh.stop_task(task_id)


class JournaledPythonLifecycle:
    """A child lifecycle that journals its submit id before starting."""

    def __init__(
        self,
        flowmesh: RowOwnerFlowMesh,
        journal: RowServiceJournal,
        plan_id: str,
        worker_id: str,
    ) -> None:
        self._flowmesh = flowmesh
        self._journal = journal
        self._plan_id = plan_id
        self._worker_id = worker_id

    async def start(self, workflow: dict[str, Any]) -> RowPythonTaskHandle:
        submit_id = uuid.uuid4().hex
        _stamp_submit_id(workflow, submit_id)
        await _journal_service_issue(
            self._journal,
            JournalService.PYTHON,
            self._plan_id,
            submit_id,
            self._worker_id,
        )
        since = datetime.now(UTC)
        try:
            handle = await self._flowmesh.submit_workflow(workflow)
        except Exception as exc:
            found = await find_submitted_workflow(self._flowmesh, submit_id, since)
            if found is None:
                raise RowServiceError(
                    f"python child submit for plan '{self._plan_id}' is uncertain;"
                    f" no workflow carries submit id {submit_id}"
                ) from exc
            workflow_id, task_id = found
            handle = ServeTaskHandle(workflow_id=workflow_id, task_id=task_id)
        await _journal_service_started(
            self._journal,
            JournalService.PYTHON,
            self._plan_id,
            submit_id,
            handle.workflow_id,
            handle.task_id,
        )
        return _ChildHandle(handle.workflow_id, handle.task_id)

    async def retrieve(self, task_id: str) -> RowPythonTaskState:
        return await self._flowmesh.retrieve_task(task_id)

    async def stop(self, task_id: str) -> None:
        await self._flowmesh.stop_task(task_id)


class _OwnerGate:
    """A row Python gate on this host with an explicit expected uid."""

    def __init__(
        self,
        placement: RowPythonPlacement,
        expected_uid: int | None = None,
    ) -> None:
        self._placement = placement
        self._expected_uid = expected_uid
        self._helper: HostIpcHelper | None = None

    def stage(self) -> str:
        if self._expected_uid is None:
            helper = HostIpcHelper(
                self._placement.ipc_host_root, self._placement.ipc_container_root
            )
        else:
            helper = HostIpcHelper(
                self._placement.ipc_host_root,
                self._placement.ipc_container_root,
                expected_uid=self._expected_uid,
            )
        helper.stage()
        helper.check_socket_permissions()
        self._helper = helper
        return helper.door().container_socket

    def accept(self, challenge: str, timeout_s: float) -> Any:
        if self._helper is None:
            raise RowPythonError("gate was not staged")
        return self._helper.accept_one(challenge, timeout_s=timeout_s)

    def close(self) -> None:
        helper = self._helper
        self._helper = None
        if helper is not None:
            helper.close()


def chat_settings(plans: Mapping[str, RowRepeatPlan]) -> dict[str, GenerationConfig]:
    """The chat settings of every rowwise chat step, keyed by step id."""
    settings: dict[str, GenerationConfig] = {}
    for plan in plans.values():
        for step in plan.steps:
            if not isinstance(step.op, ChatDoc):
                continue
            if step.step_id in settings:
                raise RowOwnerError(
                    f"row repeat '{plan.authored_id}': chat step id"
                    f" {step.step_id!r} is duplicated across plans"
                )
            settings[step.step_id] = step.op.config
    return settings


def _first_chat_plan(
    plans: Sequence[RowRepeatPlan],
) -> tuple[RowRepeatPlan, str] | None:
    for plan in plans:
        for step in plan.steps:
            if isinstance(step.op, ChatDoc):
                return plan, step.authored_id
    return None


def _serve_spec(
    plan: RowRepeatPlan,
    authored_step: str,
    placement: RowPlacement,
    plans: Mapping[str, RowRepeatPlan],
    ttl_seconds: float,
) -> ServeTaskSpec:
    settings = chat_settings(plans)
    models = {config.model for config in settings.values()}
    if len(models) != 1:
        raise RowOwnerError(
            f"row repeat '{plan.authored_id}' step '{authored_step}': chat steps"
            f" name models {sorted(models)}; one row repeat runs one serve task"
        )
    model = next(iter(models))
    worker = plan_worker(placement, plan, gpu=True)
    if worker is None:
        raise RowOwnerError(
            f"row repeat '{plan.authored_id}' step '{authored_step}': no GPU"
            " worker is placed for its chat steps"
        )
    return ServeTaskSpec(
        worker_id=worker,
        model=model,
        vllm=dict(PROBE_VLLM_FLAGS),
        ttl_seconds=ttl_seconds,
    )


class RowServiceOwner:
    """One job's gather runner: journaled serve task and Python child, one sink.

    The serve task and the Python child each start once, on their first
    nonempty demand, and stay alive across the job's gathers and cuts. Every
    gather runs a ``GatherDriver`` over the one combined sink; the runner
    returns the controller's committed rows and charged usage.
    """

    def __init__(
        self,
        plans: Mapping[str, RowRepeatPlan],
        placements: Mapping[str, RowPlacement],
        journal: RowJournal,
        flowmesh: RowOwnerFlowMesh,
        *,
        job_deadline: float | None = None,
        ttl_seconds: float | None = None,
        outer_ttl_s: float | None = None,
        expected_uid: int | None = None,
        serve_http_client: httpx.AsyncClient | None = None,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._plans = {plan_id: plans[plan_id] for plan_id in sorted(plans)}
        self._placements = dict(placements)
        self._journal = journal
        self._flowmesh = flowmesh
        self._job_deadline = job_deadline
        self._ttl_seconds = ttl_seconds
        self._outer_ttl_s = outer_ttl_s
        self._expected_uid = expected_uid
        self._serve_http_client = serve_http_client
        self._is_cancelled = is_cancelled
        self._clock = clock
        self._serve: ServeChatSink | None = None
        self._python: RowPythonSink | None = None
        self._python_worker_id: str | None = None
        self._current_plan_id: str | None = None
        self._sink: RowStepSink | None = None
        self._plan_invariants: dict[str, dict[str, list[JsonValue]]] = {}
        self._closed = False

    @classmethod
    def for_context(
        cls,
        plans: Mapping[str, RowRepeatPlan],
        placements: Mapping[str, RowPlacement],
        journal: RowJournal,
        *,
        job_deadline: float | None = None,
        ttl_seconds: float | None = None,
        outer_ttl_s: float | None = None,
        expected_uid: int | None = None,
        serve_http_client: httpx.AsyncClient | None = None,
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        clock: Clock | None = None,
    ) -> Self:
        """The owner for a job thread: the request's FlowMesh client."""
        return cls(
            plans,
            placements,
            journal,
            _SdkOwnerFlowMesh(flowmesh_for_context()),
            job_deadline=job_deadline,
            ttl_seconds=ttl_seconds,
            outer_ttl_s=outer_ttl_s,
            expected_uid=expected_uid,
            serve_http_client=serve_http_client,
            is_cancelled=is_cancelled,
            clock=clock,
        )

    @classmethod
    def for_server(
        cls,
        plans: Mapping[str, RowRepeatPlan],
        placements: Mapping[str, RowPlacement],
        journal: RowJournal,
        *,
        job_deadline: float | None = None,
        ttl_seconds: float | None = None,
        outer_ttl_s: float | None = None,
        expected_uid: int | None = None,
        serve_http_client: httpx.AsyncClient | None = None,
    ) -> Self:
        """The owner built outside a request task: the scheduler credential."""
        return cls(
            plans,
            placements,
            journal,
            _SdkOwnerFlowMesh(flowmesh_for_server()),
            job_deadline=job_deadline,
            ttl_seconds=ttl_seconds,
            outer_ttl_s=outer_ttl_s,
            expected_uid=expected_uid,
            serve_http_client=serve_http_client,
        )

    def _ttl(self) -> float:
        if self._ttl_seconds is not None:
            return self._ttl_seconds
        return _DEFAULT_TTL_SECONDS

    def _serve_sink(self) -> ServeChatSink:
        if self._serve is not None:
            return self._serve
        plans = list(self._plans.values())
        first = _first_chat_plan(plans)
        if first is None:
            raise RowOwnerError("no chat step exists in the row-repeat job")
        plan, authored_step = first
        placement = self._placements.get(plan.plan_id)
        if placement is None:
            raise RowOwnerError(
                f"row repeat '{plan.authored_id}': no placement was computed"
            )
        spec = _serve_spec(plan, authored_step, placement, self._plans, self._ttl())
        lifecycle = JournaledServeLifecycle(
            self._flowmesh, spec, self._journal, plan.plan_id
        )
        access = ProxyAccess(self._flowmesh.base_url)
        self._serve = ServeChatSink(
            lifecycle=lifecycle,
            access=access,
            settings=chat_settings(self._plans),
            node_name=f"row-serve-{plan.plan_id}",
            http_client=self._serve_http_client,
        )
        return self._serve

    def _python_sink(self) -> PythonStepSink:
        if self._python is not None:
            return self._python
        plans = list(self._plans.values())
        python_plans: list[RowRepeatPlan] = []
        placement: RowPythonPlacement | None = None
        for plan in plans:
            if not any(isinstance(step.op, LambdaDoc) for step in plan.steps):
                continue
            python_plans.append(plan)
            plan_placement = self._placements.get(plan.plan_id)
            if plan_placement is None:
                raise RowOwnerError(
                    f"row repeat '{plan.authored_id}': no placement was computed"
                )
            candidate = python_placement(plan, plan_placement)
            if candidate is None:
                raise RowOwnerError(
                    f"row repeat '{plan.authored_id}': no CPU worker is placed"
                    " for its Python steps"
                )
            if placement is None:
                placement = candidate
            elif placement != candidate:
                raise RowOwnerError(
                    f"row repeat '{plan.authored_id}': Python steps do not share"
                    " one CPU placement"
                )
        if not python_plans or placement is None:
            raise RowOwnerError("no Python step exists in the row-repeat job")
        compile_row_python_plans(python_plans)
        chosen_plan_id = self._current_plan_id or python_plans[0].plan_id
        lifecycle = JournaledPythonLifecycle(
            self._flowmesh,
            self._journal,
            chosen_plan_id,
            placement.worker_id,
        )
        gate: RowPythonGate = _OwnerGate(placement, self._expected_uid)
        self._python = RowPythonSink(
            python_plans,
            placement,
            {},
            lifecycle,
            gate,
            outer_ttl_s=(
                DEFAULT_OUTER_TTL_S if self._outer_ttl_s is None else self._outer_ttl_s
            ),
            ready_timeout_s=DEFAULT_READY_TIMEOUT_S,
            member_slack_s=DEFAULT_MEMBER_SLACK_S,
            plan_invariants={
                plan_id: values
                for plan_id, values in self._plan_invariants.items()
                if plan_id in {item.plan_id for item in python_plans}
            },
        )
        self._python_worker_id = placement.worker_id
        return self._python

    async def _check_cancelled(self) -> None:
        if self._is_cancelled is not None and await self._is_cancelled():
            raise RequestCancelledError("row gather cancelled")

    async def before_cut(self, worker_ids: frozenset[str]) -> None:
        """Release the warm Python child before a cut that may use its worker."""
        if self._python is None or self._sink is None:
            return
        if self._python_worker_id not in worker_ids:
            return
        await self._check_cancelled()
        await self._sink.release_python()
        self._python = None
        self._python_worker_id = None
        await self._check_cancelled()

    def _has_chat_step(self) -> bool:
        return any(
            isinstance(step.op, ChatDoc)
            for plan in self._plans.values()
            for step in plan.steps
        )

    def _step_sink(self) -> RowStepSink:
        if self._sink is None:
            chat = self._serve_sink() if self._has_chat_step() else None
            self._sink = RowStepSink(chat, self._python_sink)
        return self._sink

    async def run_gather(
        self,
        plan: RowRepeatPlan,
        rows: Sequence[JsonValue],
        invariants: Mapping[str, list[JsonValue]],
        request_info: RequestInfo,
    ) -> GatherOutcome:
        if self._closed:
            raise RowOwnerError(
                f"row repeat '{plan.authored_id}': the service owner is closed"
            )
        self._plan_invariants[plan.plan_id] = {
            name: list(values) for name, values in invariants.items()
        }
        self._current_plan_id = plan.plan_id
        driver = GatherDriver(
            self._step_sink(),
            self._journal,
            self._job_deadline,
            is_cancelled=self._is_cancelled,
            clock=self._clock,
        )
        return await driver.run(plan, rows, invariants)

    async def close(self) -> None:
        """Close both services after every gather has settled."""
        if self._closed:
            return
        self._closed = True
        errors: list[BaseException] = []
        if self._sink is not None:
            try:
                await self._sink.close()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise errors[0]
