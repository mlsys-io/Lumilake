"""Synchronous fail-fast for hardware.gpu=0 against a GPU workflow.

The guard must reject at submit/preview time with HTTP 422, before the
optimizer runs and before a job_id slot is allocated. A queued job that
fails seconds later is the bug the guard exists to prevent.
"""

import logging
from collections.abc import Iterator
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI
from lumid_hooks import PrincipalContext, ResourceRef

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server import hooks
from lumilake_server.graphs import CompiledGraph, Graph
from lumilake_server.middleware import TraceIdMiddleware
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.runtime.protocol import LumilakeResponse
from lumilake_server.runtime.reuse_planner import OpDecision
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from lumilake_server.schemas.dispatch import WorkflowDispatch
from lumilake_server.schemas.progress import RuntimeStatus
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.server.conftest import stub_compiled_graph, stub_runtime_graph

_DEMO_PRINCIPAL = PrincipalContext(
    principal_id="alice",
    org_id="demo",
    external_id="alice@example.com",
    principal_type="user",
    scopes=["admin"],
)


class _AllowAllIdentity:
    name = "test.identity"

    async def resolve(
        self, token: str, logger: logging.Logger
    ) -> PrincipalContext | None:
        return _DEMO_PRINCIPAL.model_copy(deep=True) if token == "token" else None


class _AllowAllPermissions:
    name = "test.permissions"

    async def accessible_ids(
        self,
        principal: PrincipalContext,
        kind: str,
        action: str,
        logger: logging.Logger,
    ) -> frozenset[str] | None:
        return None

    async def require(
        self,
        principal: PrincipalContext,
        resource: ResourceRef,
        action: str,
        logger: logging.Logger,
    ) -> None:
        return None


class _PreviewResult:
    def __init__(self) -> None:
        self.request_id = "preview-x"
        self.selected_workers: list[Any] = []
        self.schedule = type("_S", (), {"worker_assignment": {}})()
        self.runtime_graph_node_counts: dict[str, int] = {}
        self.merged_runtime_node_count = 0
        self.selection_seconds = 0.0
        self.clustering_seconds = 0.0
        self.optimization_seconds = 0.0


class _FakeRuntimeServer:
    is_started = True

    def __init__(self) -> None:
        self._runtime_builder = Mock()
        self._runtime_builder.build.side_effect = stub_runtime_graph

    def parse_query(
        self, graph_specs: dict[str, dict[str, Any]]
    ) -> dict[str, CompiledGraph]:
        return {
            name: stub_compiled_graph(spec["inputs"])
            for name, spec in graph_specs.items()
        }

    async def execute(
        self,
        graphs: dict[str, Any],
        request_id: str | None = None,
        config: Any | None = None,
        workflow_slices: dict[str, Any] | None = None,
    ) -> LumilakeResponse:
        return LumilakeResponse(outputs={})

    def trace_ids_for_request(self, job_id: str) -> list[str]:
        return []

    def reuse_decisions_for_request(self, job_id: str) -> list[OpDecision]:
        return []

    def optimization_seconds_for_request(self, job_id: str) -> float:
        return 0.0

    def workflow_dispatches_for_request(
        self, request_id: str
    ) -> list[WorkflowDispatch]:
        return []

    def release_request_workflows(self, job_id: str) -> None:
        return None

    async def cancel_request(self, job_id: str) -> None:
        pass

    def selection_seconds_for_request(self, job_id: str) -> float:
        return 0.0

    def clustering_seconds_for_request(self, job_id: str) -> float:
        return 0.0

    async def get_request_status(self, job_id: str) -> RuntimeStatus | None:
        return None

    async def preview_schedule(self, **kwargs: Any) -> Any:
        return _PreviewResult()


class _GraphServer(_FakeRuntimeServer):
    """The submit stubs, with the production graph compiler and builder."""

    def __init__(self) -> None:
        self.runtime_manager = Mock()
        self._runtime_builder: Any = RuntimeGraphBuilder()

    def parse_query(
        self, graph_specs: dict[str, dict[str, Any]]
    ) -> dict[str, CompiledGraph]:
        return {
            name: Graph.from_json(spec["graph"]).compile(**spec["inputs"])
            for name, spec in graph_specs.items()
        }


@pytest.fixture(autouse=True)
def _reset_hook_state() -> Iterator[None]:
    hooks.IDENTITY_PROVIDERS.clear()
    hooks.SUBMISSION_GUARDS.clear()
    hooks.USAGE_SINKS.clear()
    hooks.PERMISSION_CHECKERS.clear()
    hooks.RESOURCE_REGISTRARS.clear()
    hooks.IDENTITY_PROVIDERS.append(_AllowAllIdentity())
    hooks.PERMISSION_CHECKERS.append(_AllowAllPermissions())
    yield
    hooks.IDENTITY_PROVIDERS.clear()
    hooks.SUBMISSION_GUARDS.clear()
    hooks.USAGE_SINKS.clear()
    hooks.PERMISSION_CHECKERS.clear()
    hooks.RESOURCE_REGISTRARS.clear()


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    storage = InMemoryJobStorage()
    job_storage_module._job_storage = storage
    job_routes_module.jobs.clear()
    job_routes_module._job_storage = storage
    fake_server = _FakeRuntimeServer()
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: fake_server),
    )
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_instance",
        classmethod(lambda cls: fake_server),
    )
    monkeypatch.setattr(
        job_routes_module, "build_request_data_profile_tasks", lambda **_: []
    )
    application = FastAPI()
    application.state.logger = logging.getLogger("test.gpu_guard")
    application.state.background_tasks = set()
    application.add_middleware(TraceIdMiddleware)
    application.include_router(job_routes_module.router)
    return application


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_submit_gpu_zero_against_gpu_workflow_fails_fast_with_422(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /jobs with hardware.gpu=0 against a GPU workflow must return 422
    synchronously — not a 200 with a job that later fails."""
    monkeypatch.setattr(
        job_routes_module,
        "_any_graph_requires_gpu",
        lambda server, graphs: True,
    )
    body = {
        "data": [
            {
                "name": "g",
                "workflow": "{}",
                "inputs": {"x": ["hello"]},
                "output_location": {"type": "s3", "prefix": "out/"},
            }
        ],
        "hardware": {"gpu": 0},
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 422
    assert "hardware.gpu=0" in resp.json()["detail"]
    # No job slot allocated.
    assert job_routes_module.jobs == {}


@pytest.mark.anyio
async def test_preview_gpu_zero_against_gpu_workflow_fails_fast_with_422(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /jobs/preview with hardware.gpu=0 against a GPU workflow must
    return 422 synchronously before the optimizer runs."""
    monkeypatch.setattr(
        job_routes_module,
        "_any_graph_requires_gpu",
        lambda server, graphs: True,
    )
    body = {
        "data": [
            {
                "name": "g",
                "workflow": "{}",
                "inputs": {"x": ["hello"]},
            }
        ],
        "hardware": {"gpu": 0},
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs/preview",
            json=body,
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 422
    assert "hardware.gpu=0" in resp.json()["detail"]


@pytest.mark.anyio
async def test_submit_gpu_zero_against_cpu_only_workflow_is_accepted(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gpu=0 must not fail-fast when the workflow is CPU-only."""
    monkeypatch.setattr(
        job_routes_module,
        "_any_graph_requires_gpu",
        lambda server, graphs: False,
    )

    # Stub _run_job so the submit handler does not spawn a real background
    # task that would hit the (un-stubbed) optimizer + FlowMesh stack and
    # hang the test process. Other tests in this file go through /preview,
    # which has no background task.
    async def _fake_run_job(*_a: Any, **_kw: Any) -> None:
        return None

    monkeypatch.setattr(job_routes_module, "_run_job", _fake_run_job)

    body = {
        "data": [
            {
                "name": "g",
                "workflow": "{}",
                "inputs": {"x": ["hello"]},
                "output_location": {"type": "s3", "prefix": "out/"},
            }
        ],
        "hardware": {"gpu": 0},
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token"},
        )
    assert resp.status_code == 200
    assert resp.json()["data"]["status"] == "pending"

    # Drain background tasks the submit handler may have scheduled so the
    # test doesn't leak a Task that races with pytest teardown.
    for task in list(app.state.background_tasks):
        await task


_JOIN_WORKFLOW = """
name: w
inputs: {Cases: [a, b, c]}
ops:
  - {id: A, op: LambdaOp, mode: row, inputs: [Cases], fn_name: f,
     code: "def f(row):\\n    return {'case_id': row}"}
  - {id: Merge, op: JoinOp, inputs: [A, A], by: case_id, how: HOW}
outputs: [{name: merged, ref: Merge}]
"""
_INNER_JOIN_WORKFLOW = """
name: w
inputs: {unit: [a, b, c], config: [k1]}
ops:
  - {id: C, op: LambdaOp, mode: row, inputs: [config], fn_name: f,
     code: "def f(row):\\n    return {'case_id': row}"}
  - {id: U, op: LambdaOp, mode: row, inputs: [unit], fn_name: f,
     code: "def f(row):\\n    return {'case_id': row}"}
  - {id: Merge, op: JoinOp, inputs: [C, U], by: case_id, how: inner}
outputs: [{name: merged, ref: Merge}]
"""
_CHAT_ZIP_WORKFLOW = """
name: w
inputs: {unit: [a, b, c], settings: ["0", "1"]}
ops:
  - {id: Out, op: LLMChatOp, inputs: [unit, settings],
     messages: [{role: user, content: ""}],
     rowwise_template: "{u} {s}",
     rowwise_columns: [{label: u, node: unit}, {label: s, node: settings}],
     config: {model: m}}
outputs: [{name: rows, ref: Out}]
"""
_CHAT_JOIN_WORKFLOW = """
name: w
inputs: {unit: [a, b, c]}
ops:
  - {id: Cat, op: DataOp, data: [k1, k2, k3, k4, k5]}
  - {id: C, op: LambdaOp, mode: row, inputs: [Cat], fn_name: f,
     code: "def f(row):\\n    return {'case_id': row}"}
  - {id: U, op: LambdaOp, mode: row, inputs: [unit], fn_name: f,
     code: "def f(row):\\n    return {'case_id': row}"}
  - {id: Merge, op: JoinOp, inputs: [C, U], by: case_id, how: inner}
  - {id: Out, op: LLMChatOp, inputs: [unit, Merge],
     messages: [{role: user, content: ""}],
     rowwise_template: "{u} {m}",
     rowwise_columns: [{label: u, node: unit},
                       {label: m, node: Merge, path: items.output}],
     config: {model: m}}
outputs: [{name: rows, ref: Out}]
"""
_INPUTS = {"unit": ["a", "b", "c"], "settings": ["0", "1"]}


def _join(how: str) -> str:
    return _JOIN_WORKFLOW.replace("HOW", how)


def _row_workflow(op: str, *names: str) -> str:
    declared = ", ".join(f"{name}: []" for name in names)
    return (
        f"name: w\ninputs: {{{declared}}}\nops:\n"
        f"  - {{id: Out, op: LambdaOp, {op}, fn_name: f,"
        ' code: "def f(row):\\n    return row"}\n'
        "outputs: [{name: rows, ref: Out}]"
    )


_CASES = {"Cases": ["a", "b", "c"]}
_UNIT_INPUT = {"unit": ["a", "b", "c"]}
_INNER_INPUT = {"unit": ["a", "b", "c"], "config": ["k1"]}
_LIST = _row_workflow("mode: list, inputs: [unit, settings]", "unit", "settings")
_ZIP = _row_workflow("inputs: [unit, settings]", "unit", "settings")
_SHORT = _row_workflow("inputs: [settings]", "unit", "settings")
_UNIT = _row_workflow("inputs: [unit]", "unit")


async def _submit_yaml(
    app: FastAPI, workflow: str, inputs: dict[str, list[str]], batch: int | None
) -> httpx.Response:
    entry: dict[str, Any] = {"name": "w", "workflow": workflow, "inputs": inputs}
    entry["output_location"] = {"type": "s3", "prefix": "out/"}
    if batch is not None:
        entry["input_batch_size"] = batch
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        resp = await c.post(
            "/jobs",
            json={"data": [entry]},
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    for task in list(app.state.background_tasks):
        await task
    return resp


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("how", "status"),
    [
        ("inner", 422),
        ("full", 422),
        ("left", 200),
        ("left, cardinality: many_to_many", 422),
    ],
)
async def test_a_sliced_join_output_follows_its_own_row_count(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch, how: str, status: int
) -> None:
    """An ``inner`` or ``full`` join sets its own row count, so submit refuses a
    sliced output of it, and so does a ``many_to_many`` join; a ``left`` join
    keeps one row per first-input row."""
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _GraphServer()),
    )
    monkeypatch.setattr(
        job_routes_module, "_any_graph_requires_gpu", lambda server, graphs: False
    )

    async def _fake_run_job(*_a: Any, **_kw: Any) -> None:
        return None

    monkeypatch.setattr(job_routes_module, "_run_job", _fake_run_job)
    body = {
        "data": [
            {
                "name": "w",
                "workflow": _JOIN_WORKFLOW.replace("HOW", how),
                "inputs": _CASES,
                "input_batch_size": 1,
                "output_location": {"type": "s3", "prefix": "out/"},
            }
        ]
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == status
    if status == 422:
        assert "Workflow 'w' output 'merged'" in resp.json()["detail"]
        assert "inner, full or many_to_many join" in resp.json()["detail"]
    for task in list(app.state.background_tasks):
        await task


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("workflow", "inputs", "batch", "status", "detail"),
    [
        (_LIST, _INPUTS, 3, 200, ""),
        (_ZIP, _INPUTS, 3, 422, "different row counts"),
        (_SHORT, _INPUTS, 3, 422, "but the slice has 3 rows"),
        (_UNIT, _UNIT_INPUT, 2, 200, ""),
        (_SHORT, _INPUTS, None, 422, "set input_batch_size to"),
        (_INNER_JOIN_WORKFLOW, _INNER_INPUT, 3, 200, ""),
        (_CHAT_JOIN_WORKFLOW, _UNIT_INPUT, 3, 200, ""),
        (_CHAT_ZIP_WORKFLOW, _INPUTS, 3, 422, "rowwise_columns of different row"),
    ],
)
async def test_input_lengths_decided_at_submit(
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    workflow: str,
    inputs: dict[str, list[str]],
    batch: int | None,
    status: int,
    detail: str,
) -> None:
    """A column of its own length is accepted in one slice unless an op zips it
    by position or the job is sliced; a whole-run output (an inner join) is
    accepted, and a positional mismatch or short output is refused, at submit.
    The graphs are built through the production compiler and builder."""
    monkeypatch.setattr(
        job_routes_module.LumilakeServer,
        "get_started_instance",
        classmethod(lambda cls: _GraphServer()),
    )
    monkeypatch.setattr(
        job_routes_module, "_any_graph_requires_gpu", lambda server, graphs: False
    )
    resp = await _submit_yaml(app, workflow, inputs, batch)
    assert resp.status_code == status, resp.text
    if detail:
        assert detail in resp.json()["detail"]
