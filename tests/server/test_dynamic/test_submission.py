"""End-to-end tests for the dynamic-workflow submission path."""

import asyncio
import copy
import json
import logging
import types
from collections.abc import Callable, Collection, Iterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from flowmesh.models.result import ResultEnvelope
from lumid_hooks import PrincipalContext, ResourceRef

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server import hooks
from lumilake_server.dynamic.driver import (
    build_round,
    planner_messages,
    validate_library,
    validate_plan_text,
)
from lumilake_server.dynamic.spec import DynamicSpec
from lumilake_server.middleware import TraceIdMiddleware
from lumilake_server.ops import OutputOp
from lumilake_server.ops.entries import (
    FormatOpEntry,
    MessageOpEntry,
    OpEntry,
    RetrievalOpEntry,
)
from lumilake_server.parser.common import ParsedGraph
from lumilake_server.records import (
    ConvergentCheckpoint,
    JobRecord,
    JobStatus,
    record_from_payload,
)
from lumilake_server.routes import jobs as job_routes_module
from lumilake_server.runtime.protocol import LumilakeResponse, Priority
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from lumilake_server.runtime.runtime_manager import DataCredential
from lumilake_server.schemas.dispatch import WorkflowDispatch
from lumilake_server.schemas.io import LocationType, S3Location
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.support.data_specs import plan_ops as _plan_ops
from tests.support.hooks import AllowAllPermissions
from tests.support.lumid_envs import set_lumid_env
from tests.support.workflows import compile_all

_DEMO_PRINCIPAL = PrincipalContext(
    principal_id="alice",
    org_id="demo",
    external_id="alice@example.com",
    principal_type="user",
    scopes=["admin", "lumid-job:bind"],
)

_VALID_DYNAMIC_YAML = """
name: dynamic
type: dynamic
goal: analyze market data
driver:
  model: Qwen/Qwen3-8B
  max_rounds: 4
  max_nodes_per_round: 4
  output_location:
    type: s3
    prefix: dynamic/data-free/
"""

_SUBGRAPH_PLAN: dict[str, Any] = {
    "next": "subgraph",
    "ops": [
        {
            "id": "q1",
            "op": "DataRetrievalOp",
            "inputs": ["Symbols"],
            "data_spec": {
                "type": "lumid",
                "mode": "sql",
                "output_format": "jsonl",
                "verify": False,
                "template": "SELECT * FROM x ORDER BY 1",
                "params": [{"label": "s", "node": "Symbols"}],
            },
        }
    ],
}


class _AllowAllIdentity:
    name = "test.identity"

    async def resolve(
        self, token: str, logger: logging.Logger
    ) -> PrincipalContext | None:
        if token == "unscoped":
            return _DEMO_PRINCIPAL.model_copy(update={"scopes": ["admin"]})
        return _DEMO_PRINCIPAL.model_copy(deep=True) if token == "token" else None


class _AllowAllRegistrar:
    name = "test.registrar"

    async def register(
        self,
        principal: PrincipalContext,
        resource: ResourceRef,
        logger: logging.Logger,
    ) -> None:
        return None

    async def deregister(
        self,
        principal: PrincipalContext,
        resource: ResourceRef,
        logger: logging.Logger,
    ) -> None:
        return None

    async def reconcile(
        self,
        resources: Collection[ResourceRef],
        logger: logging.Logger,
    ) -> None:
        return None


class _AllowAllGuards:
    name = "test.guards"

    async def check(self, principal: PrincipalContext, logger: logging.Logger) -> None:
        return None


class _FakeRuntimeManager:
    def __init__(self) -> None:
        self.data_credentials: dict[str, Any] = {}
        self.cleared: list[str] = []

    def set_data_credential(self, job_id: str, credential: Any) -> None:
        self.data_credentials[job_id] = credential

    def get_data_credential(self, job_id: str) -> Any:
        return self.data_credentials.get(job_id)

    def clear_dispatch_token(self, job_id: str) -> None:
        self.cleared.append(job_id)

    def set_dispatch_token(self, job_id: str, token: str | None) -> None:
        return None

    def set_api_credential(self, job_id: str, credential: str | None) -> None:
        return None


class _FakeRuntimeServer:
    is_started = True

    def __init__(self) -> None:
        self.cancel_calls: list[str] = []
        self.parse_query_calls: list[dict[str, ParsedGraph]] = []
        self.execute_calls: list[str] = []
        self.executed_graphs: list[dict[str, Any]] = []
        self.configs: list[Any] = []
        self.plans: list[dict[str, Any]] | None = None
        self.fail_rounds: set[int] = set()
        self.hang_rounds: set[int] = set()
        self.no_result_rounds: set[int] = set()
        self.hang_event = asyncio.Event()
        self.fail_cancel = False
        self.cancel_raises_cancelled = False
        self.omit_leaf_outputs = False
        self.list_mode_archive = False
        self.leaf_item: Callable[[int], dict[str, Any]] = lambda row: {
            "table": {"market_cap": 10 + row},
            "output": {"market_cap": 10 + row},
        }
        self.workflow_slices_calls: list[dict[str, Any]] = []
        self.hanging_requests: set[str] = set()
        self.outputs_plan: Callable[[int, dict[str, Any]], dict[str, Any]] | None = None
        self._traces: dict[str, list[str]] = {}
        self.runtime_manager = _FakeRuntimeManager()
        self._runtime_builder = RuntimeGraphBuilder()

    def parse_query(self, graph_specs: dict[str, ParsedGraph]) -> dict[str, Any]:
        self.parse_query_calls.append(graph_specs)
        return compile_all(graph_specs)

    async def execute(
        self,
        graphs: dict[str, Any],
        request_id: str | None = None,
        config: Any | None = None,
        workflow_slices: dict[str, Any] | None = None,
    ) -> LumilakeResponse:
        self.execute_calls.append(request_id or "")
        self.workflow_slices_calls.append(dict(workflow_slices or {}))
        self.executed_graphs.append(graphs)
        self.configs.append(config)
        if request_id:
            self._traces[request_id] = [f"trace-{request_id}"]
        round_index = len(self.execute_calls) - 1
        if self.outputs_plan is not None:
            return LumilakeResponse(outputs=self.outputs_plan(round_index, graphs))
        if round_index in self.hang_rounds:
            if request_id:
                self.hanging_requests.add(request_id)
            try:
                await self.hang_event.wait()
            finally:
                if request_id:
                    self.hanging_requests.discard(request_id)
            if self.cancel_raises_cancelled:
                from lumilake_server.runtime.protocol import RequestCancelledError

                raise RequestCancelledError(request_id or "")
        if round_index in self.fail_rounds:
            return LumilakeResponse(outputs={}, error_info=[{"message": "boom"}])
        if round_index in self.no_result_rounds:
            return LumilakeResponse(outputs={})
        plan = {"next": "STOP"}
        if self.plans:
            plan = self.plans[min(round_index, len(self.plans) - 1)]
        outputs: dict[str, Any] = {"round": {"plan": [json.dumps(plan)]}}
        # Every round archives its leaves (the round's actual subgraph, not the
        # returned plan); emit one value per leaf OutputOp so the loop can
        # validate and accumulate an observation (unless the test asks to omit
        # them).
        if not self.omit_leaf_outputs:
            leaf_names = self._leaf_output_names(graphs)
            # The job manager merges a round's per-row slices into one batch,
            # so each leaf holds one item per merged row.
            rows = sum(meta.slice_length for meta in (workflow_slices or {}).values())
            for name in leaf_names:
                # Leaves archive the whole result item (path: items); shape it
                # so the producer's default path (items.table for SQL,
                # items.output for LLM) walks back to the same value. A
                # list-mode export archives its whole list inside one item.
                if self.list_mode_archive:
                    outputs["round"][name] = [json.dumps([self.leaf_item(0)])]
                    continue
                outputs["round"][name] = [
                    json.dumps(self.leaf_item(row)) for row in range(max(rows, 1))
                ]
        return LumilakeResponse(outputs=outputs)

    def _leaf_output_names(self, graphs: dict[str, Any]) -> list[str]:
        from lumilake_server.ops import OutputOp

        names: list[str] = []
        for graph in graphs.values():
            for op in graph.iter_ops(OutputOp):
                if op.spec.name.startswith("leaf_") and op.spec.name not in names:
                    names.append(op.spec.name)
        return names

    def trace_ids_for_request(self, job_id: str) -> list[str]:
        return list(self._traces.get(job_id, []))

    def optimization_seconds_for_request(self, job_id: str) -> float:
        return 0.0

    def workflow_dispatches_for_request(
        self, request_id: str
    ) -> list[WorkflowDispatch]:
        return []

    def selection_seconds_for_request(self, job_id: str) -> float:
        return 0.0

    def clustering_seconds_for_request(self, job_id: str) -> float:
        return 0.0

    def release_request_workflows(self, job_id: str) -> None:
        self._traces.pop(job_id, None)

    async def cancel_request(self, job_id: str) -> None:
        self.cancel_calls.append(job_id)
        self.hang_event.set()
        if self.fail_cancel:
            raise RuntimeError("cancel RPC failed")

    async def preview_schedule(self, **kwargs: Any) -> Any:
        class _Schedule:
            worker_assignment: dict[str, Any] = {}

        class _Preview:
            request_id: str = "preview"
            selected_workers: list[str] = []
            schedule: Any = _Schedule()
            runtime_graph_node_counts: dict[str, int] = {}
            merged_runtime_node_count: int = 0
            selection_seconds: float = 0.0
            clustering_seconds: float = 0.0
            optimization_seconds: float = 0.0

        return _Preview()


class _FakeUsageFlowMesh:
    """FlowMesh stub reporting an all-zero usage for every workflow."""

    def __init__(self) -> None:
        self.workflows = _FakeUsageWorkflows()


class _FakeUsageWorkflows:
    async def retrieve(self, workflow_id: str) -> Any:
        return _FakeUsageWorkflow()


class _FakeUsageWorkflow:
    completed_tasks: list[str] = []


class _FakeUsageWorkflowWithTasks:
    def __init__(self, completed_tasks: list[str]) -> None:
        self.completed_tasks = completed_tasks


class _FakeUsageWorkflowsWithTasks:
    def __init__(self, task_results: dict[str, dict[str, Any]]) -> None:
        self._task_results = task_results

    async def retrieve(self, workflow_id: str) -> _FakeUsageWorkflowWithTasks:
        return _FakeUsageWorkflowWithTasks(list(self._task_results.keys()))


class _FakeUsageResults:
    def __init__(self, task_results: dict[str, dict[str, Any]]) -> None:
        self._task_results = task_results

    async def retrieve(self, task_id: str) -> Any:
        return ResultEnvelope.model_validate(
            {"task_id": task_id, "result": self._task_results[task_id]}
        ).result


class _FakeUsageFlowMeshWithTasks:
    """FlowMesh stub reporting API usage for a fixed set of task results."""

    def __init__(self, task_results: dict[str, dict[str, Any]]) -> None:
        self.workflows = _FakeUsageWorkflowsWithTasks(task_results)
        self.results = _FakeUsageResults(task_results)


@pytest.fixture(autouse=True)
def _reset_hook_state() -> Iterator[None]:
    hooks.IDENTITY_PROVIDERS.clear()
    hooks.SUBMISSION_GUARDS.clear()
    hooks.USAGE_SINKS.clear()
    hooks.PERMISSION_CHECKERS.clear()
    hooks.RESOURCE_REGISTRARS.clear()
    hooks.IDENTITY_PROVIDERS.append(_AllowAllIdentity())
    hooks.PERMISSION_CHECKERS.append(AllowAllPermissions())
    hooks.SUBMISSION_GUARDS.append(_AllowAllGuards())
    hooks.RESOURCE_REGISTRARS.append(_AllowAllRegistrar())
    yield
    hooks.IDENTITY_PROVIDERS.clear()
    hooks.PERMISSION_CHECKERS.clear()
    hooks.SUBMISSION_GUARDS.clear()
    hooks.RESOURCE_REGISTRARS.clear()
    hooks.USAGE_SINKS.clear()


@pytest.fixture
def job_routes(monkeypatch: pytest.MonkeyPatch) -> Any:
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
        job_routes_module,
        "build_request_data_profile_tasks",
        lambda **kwargs: [],
    )

    async def _dump_output_locations(**kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        job_routes_module,
        "_dump_output_locations",
        _dump_output_locations,
    )
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for_token",
        lambda _token: _FakeUsageFlowMesh(),
    )
    monkeypatch.setattr(
        job_routes_module, "_fake_runtime_server", fake_server, raising=False
    )
    return job_routes_module


@pytest.fixture
def app(job_routes: Any) -> FastAPI:
    application = FastAPI()
    application.state.logger = logging.getLogger("test.dynamic_submission")
    application.state.background_tasks = set()
    application.add_middleware(TraceIdMiddleware)
    application.include_router(job_routes.router)
    return application


@pytest.mark.anyio
async def test_a_bad_library_is_refused_at_submit_as_422(app: FastAPI) -> None:
    # A template of an unsupported op type is a 422 at submit, as on main.
    body = _submit_body(_VALID_DYNAMIC_YAML + """
library:
  T:
    op: RouterOp
    inputs: [Symbols]
    default_branch: ok
    rules: [{branch: no, match: equals, value: no}]
""")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 422, resp.text
    assert "has unsupported op type 'RouterOp'" in resp.text


def _submit_body(yaml_text: str) -> dict[str, Any]:
    return {
        "data": [
            {
                "name": "demo",
                "workflow": yaml_text,
                "inputs": {"Symbols": ["NVDA"]},
                "output_location": {"type": "s3", "prefix": "dynamic/data-free/"},
            }
        ]
    }


async def _run_background(app: FastAPI) -> None:
    for task in list(app.state.background_tasks):
        await task


@pytest.mark.anyio
async def test_dynamic_submit_runs_loop_to_stop(app: FastAPI, job_routes: Any) -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(_VALID_DYNAMIC_YAML),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    fake_server = job_routes._fake_runtime_server
    fake_server.plans = [
        _SUBGRAPH_PLAN,
        {"next": "STOP"},
    ]
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "completed"
    assert len(record.child_job_ids) == 2
    # The parent's execution progress reflects the completed rounds: two
    # subgraph rounds ran before STOP, so succeeded=2 and the step is done.
    execution = record.progress.execution
    assert execution.completed is True
    assert execution.details is not None
    assert execution.details.succeeded == 2
    assert execution.details.pending == 0
    # The parent's result carries both the per-round plan and the per-round
    # leaf results (the actual data each round produced), as nested JSON.
    # Round 0 is the initial proposal with an empty subgraph, so it archives
    # no leaves; round 1 executes the proposed subgraph and archives its leaf
    # data; the terminal STOP round has no leaves.
    assert record.result is not None
    round_outputs = record.result.outputs["round"]
    assert len(round_outputs["plan"]) == 2
    assert len(round_outputs["results"]) == 2
    assert round_outputs["results"][0] == {}
    subgraph_leaf = round_outputs["results"][1]
    assert len(subgraph_leaf) == 1
    assert list(subgraph_leaf.values())[0] == [{"market_cap": 10}]


@pytest.mark.anyio
async def test_dynamic_rounds_inherit_the_job_credential_and_parent_drops_it(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    credential = DataCredential(url="https://data.example", token="job-token")

    subs: list[str] = []

    async def fake_credential(binding: Any, for_sub: str) -> DataCredential:
        subs.append(for_sub)
        return credential

    monkeypatch.setattr(job_routes, "_lumid_job_credential", fake_credential)
    body = _submit_body(_VALID_DYNAMIC_YAML)
    body["lumid_job"] = {"job_id": "3f2b8c1e-8d4a-4f6b-9c2d-1a2b3c4d5e6f"}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    fake_server = job_routes._fake_runtime_server
    fake_server.plans = [_SUBGRAPH_PLAN, {"next": "STOP"}]
    await _run_background(app)
    record = job_routes.jobs[job_id]
    manager = fake_server.runtime_manager
    assert record.child_job_ids
    assert all(
        manager.get_data_credential(child) == credential
        for child in record.child_job_ids
    )
    assert job_id in manager.cleared
    assert subs == ["alice@example.com"]


@pytest.mark.anyio
async def test_binding_without_the_scope_is_refused_before_a_token_fetch(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fetched(binding: Any, for_sub: str) -> DataCredential:
        raise AssertionError("the jobs API must not be called")

    monkeypatch.setattr(job_routes, "_lumid_job_credential", fetched)
    body = _submit_body(_VALID_DYNAMIC_YAML)
    body["lumid_job"] = {"job_id": "3f2b8c1e-8d4a-4f6b-9c2d-1a2b3c4d5e6f"}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer unscoped", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 403
    assert "lumid-job:bind" in resp.json()["detail"]
    # Without an identity plugin the default principal passes the scope check.
    hooks.IDENTITY_PROVIDERS.clear()
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_dynamic_child_carries_chain_lineage(
    app: FastAPI, job_routes: Any
) -> None:
    """Each dynamic round's child job carries the parent's id as ``chain_id``
    and a strictly increasing zero-based ``chain_round``."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(_VALID_DYNAMIC_YAML),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    fake_server = job_routes._fake_runtime_server
    # Each round must emit a distinct node id (nodes are immutable).
    second_plan = json.loads(json.dumps(_SUBGRAPH_PLAN))
    second_plan["ops"][0]["id"] = "q2"
    fake_server.plans = [_SUBGRAPH_PLAN, second_plan, {"next": "STOP"}]
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "completed"
    # Three child rounds ran; each config must name the parent as its chain and
    # carry its own zero-based round index.
    assert len(fake_server.configs) == 3
    for round_index, config in enumerate(fake_server.configs):
        assert config.chain_id == job_id
        assert config.chain_round == round_index
    assert [c.chain_round for c in fake_server.configs] == [0, 1, 2]


@pytest.mark.anyio
async def test_dynamic_lineage_exposed_on_job_status(
    app: FastAPI, job_routes: Any
) -> None:
    """The job status API exposes dynamic lineage: the parent lists its rounds
    in order, each child names the parent, and each child is fetchable by id
    with its own timestamps."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(_VALID_DYNAMIC_YAML),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    fake_server = job_routes._fake_runtime_server
    second_plan = json.loads(json.dumps(_SUBGRAPH_PLAN))
    second_plan["ops"][0]["id"] = "q2"
    fake_server.plans = [_SUBGRAPH_PLAN, second_plan, {"next": "STOP"}]
    await _run_background(app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        parent_resp = await client.get(
            f"/jobs/{job_id}",
            headers={"Authorization": "Bearer token"},
        )
    assert parent_resp.status_code == 200, parent_resp.text
    parent = parent_resp.json()["data"]
    # The parent is not a round of anything, and lists its rounds in order.
    assert parent["parent_job_id"] is None
    child_ids = parent["child_job_ids"]
    assert len(child_ids) == 3
    assert child_ids == list(job_routes.jobs[job_id].child_job_ids)

    for child_id in child_ids:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            child_resp = await client.get(
                f"/jobs/{child_id}",
                headers={"Authorization": "Bearer token"},
            )
        assert child_resp.status_code == 200, child_resp.text
        child = child_resp.json()["data"]
        assert child["parent_job_id"] == job_id
        assert child["child_job_ids"] == []
        # Each child carries its own timestamps.
        assert child["submitted_at"]
        assert child["started_at"] or child["finished_at"]


@pytest.mark.anyio
async def test_dynamic_cancel_propagates_to_inflight_child(
    app: FastAPI, job_routes: Any, wait_for_inflight_child: Any
) -> None:
    """Cancelling a dynamic parent through the real endpoint must cancel its
    in-flight child."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(_VALID_DYNAMIC_YAML),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    fake_server = job_routes._fake_runtime_server
    fake_server.plans = [_SUBGRAPH_PLAN, {"next": "STOP"}]
    fake_server.hang_rounds = {1}
    loop_task = asyncio.create_task(_run_background(app))
    # Wait for the round-1 child (the one that hangs) to be genuinely in flight.
    child_id = await wait_for_inflight_child(job_routes, job_id)
    # Cancel through the real endpoint.
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        cancel_resp = await client.post(
            f"/jobs/{job_id}/cancel",
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert cancel_resp.status_code == 200, cancel_resp.text
    await loop_task
    assert job_routes.jobs[job_id].status == "cancelled"
    assert (
        job_routes.jobs[child_id].status == "cancelled"
    ), f"in-flight child not cancelled; got {job_routes.jobs[child_id].status!r}"
    # The backend cancel RPC must have been issued for the in-flight child.
    assert (
        child_id in fake_server.cancel_calls
    ), f"child backend cancel RPC not issued; cancel_calls={fake_server.cancel_calls}"


_LIBRARY_DYNAMIC_YAML = """
name: dynamic
type: dynamic
goal: analyze market data
driver:
  model: Qwen/Qwen3-8B
  max_rounds: 4
  max_nodes_per_round: 4
  output_location:
    type: s3
    prefix: dynamic/data-free/
library:
  sector_market_cap:
    op: DataRetrievalOp
    data_spec:
      type: lumid
      mode: sql
      output_format: jsonl
      verify: false
      template: SELECT sector, AVG(market_cap) FROM reference.profile GROUP BY sector
        ORDER BY sector
"""


@pytest.mark.anyio
async def test_dynamic_multi_round_registry_handoff(
    app: FastAPI, job_routes: Any
) -> None:
    """Round 0's emitted library ref is resolved and stored in the registry,
    then round 1 references that node by id and the round-1 graph builds against
    the resolved op."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(_LIBRARY_DYNAMIC_YAML),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    fake_server = job_routes._fake_runtime_server
    # Round 0 emits a library ref; round 1 emits an op referencing that node.
    fake_server.plans = [
        {
            "next": "subgraph",
            "ops": [{"ref": "sector_market_cap", "id": "s0", "inputs": []}],
        },
        {
            "next": "subgraph",
            "ops": [
                {
                    "id": "q1",
                    "op": "DataRetrievalOp",
                    "inputs": ["s0"],
                    "data_spec": {
                        "type": "lumid",
                        "mode": "sql",
                        "output_format": "jsonl",
                        "verify": False,
                        "template": "SELECT * FROM t WHERE id = {p} ORDER BY 1",
                        "params": [{"label": "p", "node": "s0"}],
                    },
                }
            ],
        },
        {"next": "STOP"},
    ]
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "completed"
    assert len(record.child_job_ids) == 3
    # The registry must hold the RESOLVED op (has an "op" field), not a bare
    # ref. The round-1 child built successfully only if round-0's node was
    # resolved and stored with its real type; a bare ref would fail validation.
    # Assert the round-1 child completed (its graph built and ran).
    round1_child = job_routes.jobs[record.child_job_ids[1]]
    assert round1_child.status == "completed"


@pytest.mark.anyio
async def test_dynamic_max_rounds_cutoff(app: FastAPI, job_routes: Any) -> None:
    spec_yaml = _VALID_DYNAMIC_YAML.replace("  max_rounds: 4\n", "  max_rounds: 2\n")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(spec_yaml),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    fake_server = job_routes._fake_runtime_server
    # Each round must emit a distinct node id (nodes are immutable).
    second_plan = json.loads(json.dumps(_SUBGRAPH_PLAN))
    second_plan["ops"][0]["id"] = "q2"
    fake_server.plans = [_SUBGRAPH_PLAN, second_plan]
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "completed"
    assert len(record.child_job_ids) == 2


@pytest.mark.anyio
async def test_dynamic_round_failure_fails_parent(
    app: FastAPI, job_routes: Any
) -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(_VALID_DYNAMIC_YAML),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    fake_server = job_routes._fake_runtime_server
    fake_server.plans = [_SUBGRAPH_PLAN, {"next": "STOP"}]
    fake_server.fail_rounds = {1}
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "failed"
    assert "terminated with status" in (record.error or "")


@pytest.mark.anyio
async def test_dynamic_stop_round_missing_leaf_fails_parent(
    app: FastAPI, job_routes: Any
) -> None:
    # The terminal STOP round must still satisfy the leaf-output contract: a
    # STOP that omits an expected archived leaf fails the parent.
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(_VALID_DYNAMIC_YAML),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    fake_server = job_routes._fake_runtime_server
    # Round 0 emits a subgraph (q2); round 1 runs it and returns STOP, but
    # omits q2's leaf output.
    plan = json.loads(json.dumps(_SUBGRAPH_PLAN))
    plan["ops"][0]["id"] = "q2"
    fake_server.plans = [plan, {"next": "STOP"}]
    fake_server.omit_leaf_outputs = True
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "failed"
    assert "missing expected output" in (record.error or "")


@pytest.mark.anyio
async def test_dynamic_submit_missing_goal_returns_422(app: FastAPI) -> None:
    spec = "name: dynamic\ntype: dynamic\ndriver:\n  model: Qwen/Qwen3-8B\n"
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(spec),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_dynamic_submit_empty_symbol_returns_422(app: FastAPI) -> None:
    body = _submit_body(_VALID_DYNAMIC_YAML)
    body["data"][0]["inputs"] = {"Symbols": [""]}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 422


_STATIC_YAML = """
name: static
inputs:
  Symbols: ["NVDA"]
ops:
  - id: "Fetch"
    op: DataRetrievalOp
    inputs: [Symbols]
    data_spec:
      type: lumid
      mode: sql
      template: "SELECT * FROM t WHERE symbol = :symbol ORDER BY 1"
      params:
        - label: symbol
          node: Symbols
outputs:
  - name: reply
    ref: "Fetch"
"""


@pytest.mark.anyio
async def test_static_yaml_without_type_runs_as_static(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A YAML workflow with no ``type`` field defaults to static: it is parsed
    as a normal graph and dispatched through the static ``_run_job`` path, not
    the dynamic planning loop."""
    set_lumid_env(monkeypatch)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(_STATIC_YAML),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "completed"
    # A static job is a single job with no dynamic child rounds.
    assert record.child_job_ids == []


@pytest.mark.anyio
async def test_static_yaml_seed_is_recorded_on_the_job(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow's top-level ``seed`` rides on the job record."""
    set_lumid_env(monkeypatch)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body("seed: 9\n" + _STATIC_YAML),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    await _run_background(app)
    assert job_routes.jobs[job_id].seed == 9


@pytest.mark.anyio
async def test_two_workflows_with_different_seeds_are_refused(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One job records one seed, so two workflows must agree on it."""
    set_lumid_env(monkeypatch)
    body = _submit_body(_STATIC_YAML)
    body["data"].append(
        {
            "name": "second",
            "workflow": "seed: 5\n" + _STATIC_YAML,
            "inputs": {"Symbols": ["NVDA"]},
            "output_location": {"type": "s3", "prefix": "dynamic/data-free/"},
        }
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 422
    assert "different seeds" in resp.text


@pytest.mark.anyio
async def test_dynamic_parent_persists_terminal_usage(
    app: FastAPI, job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completed dynamic parent persists its aggregate usage (summed from
    its children's API task results) at terminal time, not null."""
    usage = {
        "prompt_tokens": 44,
        "completion_tokens": 105,
        "reasoning_tokens": 97,
        "calls": 2,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 1.05,
    }
    task_results = {
        "tsk-child-1": {
            "task_type": "api",
            "executor": "x",
            "method": "GET",
            "url": "http://x",
            "status_code": 200,
            "usage_summary": usage,
        }
    }
    monkeypatch.setattr(
        job_routes_module,
        "flowmesh_for_token",
        lambda _token: _FakeUsageFlowMeshWithTasks(task_results),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(_VALID_DYNAMIC_YAML),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    fake_server = job_routes._fake_runtime_server
    fake_server.plans = [
        _SUBGRAPH_PLAN,
        {"next": "STOP"},
    ]
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "completed"
    assert record.trace_ids
    assert record.progress.usage is not None
    # Two child rounds each contribute the same API task usage, so the parent
    # total is the doubled sum.
    assert record.progress.usage.model_dump() == {
        "prompt_tokens": 88,
        "completion_tokens": 210,
        "reasoning_tokens": 194,
        "calls": 4,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 2.1,
    }


@pytest.mark.anyio
async def test_dynamic_prestart_cancel_persists_zero_usage(
    job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dynamic job cancelled before its runner starts must persist an
    all-zero ``WorkflowUsage`` (not null), matching the static runner's
    terminal contract."""
    record = job_routes_module.JobRecord(
        job_id="dyn-prestart-cancel",
        status=JobStatus.CANCELLED,
        submitted_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:01+00:00",
        inputs={},
        output_location={"out": S3Location(type=LocationType.S3, prefix="out/")},
    )
    job_routes.jobs[record.job_id] = record

    spec = DynamicSpec.model_validate(
        {
            "type": "dynamic",
            "goal": "analyze",
            "driver": {"model": "Qwen/Qwen3-8B", "max_rounds": 2},
        }
    )

    class _ZeroWorkflows:
        async def retrieve(self, workflow_id: str) -> Any:
            raise AssertionError("no workflows on a pre-cancelled dynamic job")

    class _ZeroFm:
        workflows = _ZeroWorkflows()

    monkeypatch.setattr(
        job_routes_module, "flowmesh_for_token", lambda _token: _ZeroFm()
    )

    principal = _DEMO_PRINCIPAL
    await job_routes_module._run_dynamic_job(
        record.job_id,
        spec,
        validate_library(spec.library),
        record,
        symbols=["NVDA"],
        output_location=S3Location(type=LocationType.S3, prefix="out/"),
        priority=Priority.MEDIUM,
        principal=principal,
        runtime_token=None,
        trace_id=record.job_id,
    )

    assert record.status == "cancelled"
    assert record.progress.usage is not None
    assert record.progress.usage.model_dump() == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "calls": 0,
        "retries": 0,
        "truncated_calls": 0,
        "wall_sec": 0.0,
    }


_API_URL = "http://planner.test/v1/chat/completions"

_API_DYNAMIC_YAML = f"""
name: dynamic
type: dynamic
goal: analyze market data
driver:
  model: Qwen/Qwen3-8B
  max_tokens: 321
  temperature: 0.2
  max_rounds: 4
  max_nodes_per_round: 4
  output_location:
    type: s3
    prefix: dynamic/data-free/
  api:
    url: {_API_URL}
    model: planner-model
    authorization: Bearer planner-key
"""


class _FakePlanner:
    """OpenAI-compatible planner endpoint served through an httpx mock transport."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": "nope"})
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": content}}]},
        )


@pytest.fixture
def fake_planner(
    job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> Callable[[list[Any]], _FakePlanner]:
    def _install(replies: list[Any]) -> _FakePlanner:
        planner = _FakePlanner(replies)

        class _PlannerClient(httpx.AsyncClient):
            def __init__(self, **kwargs: Any) -> None:
                super().__init__(
                    transport=httpx.MockTransport(planner.handle), **kwargs
                )

        shim = types.SimpleNamespace(**{**vars(httpx), "AsyncClient": _PlannerClient})
        monkeypatch.setattr(job_routes, "httpx", shim)
        return planner

    return _install


async def _submit_and_run(app: FastAPI, job_routes: Any, yaml_text: str) -> Any:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=_submit_body(yaml_text),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    await _run_background(app)
    return job_routes.jobs[job_id]


@pytest.mark.anyio
async def test_dynamic_api_planner_drives_two_rounds(
    app: FastAPI, job_routes: Any, fake_planner: Any
) -> None:
    planner = fake_planner([_SUBGRAPH_PLAN, {"next": "STOP"}])
    record = await _submit_and_run(app, job_routes, _API_DYNAMIC_YAML)
    fake_server = job_routes._fake_runtime_server

    assert record.status == "completed", record.error
    # Round 0 dispatches nothing: the only graph is round 1, which runs the
    # first emitted subgraph. The planner then returns STOP.
    assert len(fake_server.execute_calls) == 1
    assert [config.chain_round for config in fake_server.configs] == [1]
    assert fake_server.configs[0].chain_id == record.job_id
    assert len(record.child_job_ids) == 1
    assert [plan["next"] for plan in record.result.outputs["round"]["plan"]] == [
        "subgraph",
        "STOP",
    ]

    # The round graph carries only the emitted ops and their archived outputs.
    (graph,) = fake_server.executed_graphs[0].values()
    op_types = {type(op).__name__ for op in graph.iter_ops()}
    assert "LLMChatOp" not in op_types
    assert "LambdaOp" not in op_types
    output_names = {op.spec.name for op in graph.iter_ops(OutputOp)}
    assert output_names and all(name.startswith("leaf_") for name in output_names)

    # Both planner calls hit the configured endpoint with its credentials.
    assert [str(request.url) for request in planner.requests] == [_API_URL] * 2
    for request in planner.requests:
        assert request.headers["authorization"] == "Bearer planner-key"
    first, second = planner.bodies()
    for body in (first, second):
        assert body["model"] == "planner-model"
        assert body["max_tokens"] == 321
        assert body["temperature"] == 0.2
        assert "chat_template_kwargs" not in body

    # The messages are exactly what the in-graph proposer would receive.
    system, user = planner_messages(
        goal="analyze market data",
        observations=[],
        topology=[],
        threshold=None,
        library=None,
        has_subgraph=False,
    )
    assert first["messages"] == [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    system, user = planner_messages(
        goal="analyze market data",
        observations=[],
        topology=["q1"],
        threshold=None,
        library=None,
        has_subgraph=True,
    )
    assert second["messages"][0] == {"role": "system", "content": system}
    assert second["messages"][1]["role"] == "user"
    assert second["messages"][1]["content"].startswith(f"{user}\n\n")
    assert "market_cap" in second["messages"][1]["content"]


@pytest.mark.anyio
async def test_dynamic_api_planner_immediate_stop_runs_no_round(
    app: FastAPI, job_routes: Any, fake_planner: Any
) -> None:
    planner = fake_planner([{"next": "STOP"}])
    record = await _submit_and_run(app, job_routes, _API_DYNAMIC_YAML)

    assert record.status == "completed", record.error
    assert job_routes._fake_runtime_server.execute_calls == []
    assert record.child_job_ids == []
    assert len(planner.requests) == 1


@pytest.mark.anyio
async def test_dynamic_api_planner_call_failure_fails_job(
    app: FastAPI, job_routes: Any, fake_planner: Any
) -> None:
    fake_planner([500])
    record = await _submit_and_run(app, job_routes, _API_DYNAMIC_YAML)

    assert record.status == "failed"
    assert _API_URL in (record.error or "")
    assert "1 attempt(s)" in (record.error or "")
    assert job_routes._fake_runtime_server.execute_calls == []


@pytest.mark.anyio
async def test_dynamic_api_planner_retries_before_failing(
    app: FastAPI, job_routes: Any, fake_planner: Any
) -> None:
    planner = fake_planner([503, {"next": "STOP"}])
    yaml_text = _API_DYNAMIC_YAML + "    retries: 1\n"
    record = await _submit_and_run(app, job_routes, yaml_text)

    assert record.status == "completed", record.error
    assert len(planner.requests) == 2


@pytest.mark.anyio
async def test_dynamic_api_planner_invalid_plan_fails_job(
    app: FastAPI, job_routes: Any, fake_planner: Any
) -> None:
    fake_planner([_SUBGRAPH_PLAN, "not a plan"])
    record = await _submit_and_run(app, job_routes, _API_DYNAMIC_YAML)

    assert record.status == "failed"
    assert "invalid plan" in (record.error or "")


@pytest.mark.anyio
async def test_dynamic_api_planner_second_round_failure_fails_job(
    app: FastAPI, job_routes: Any, fake_planner: Any
) -> None:
    fake_planner([_SUBGRAPH_PLAN, 500])
    record = await _submit_and_run(app, job_routes, _API_DYNAMIC_YAML)

    assert record.status == "failed"
    assert "planner endpoint" in (record.error or "")


@pytest.mark.anyio
async def test_dynamic_api_planner_forwards_chat_template_kwargs(
    app: FastAPI, job_routes: Any, fake_planner: Any
) -> None:
    planner = fake_planner([{"next": "STOP"}])
    yaml_text = _API_DYNAMIC_YAML.replace(
        "  max_rounds: 4\n",
        "  max_rounds: 4\n  chat_template_kwargs:\n    enable_thinking: false\n",
    )
    record = await _submit_and_run(app, job_routes, yaml_text)

    assert record.status == "completed", record.error
    assert planner.bodies()[0]["chat_template_kwargs"] == {"enable_thinking": False}


_GPU_PLAN: dict[str, Any] = {
    "next": "subgraph",
    "ops": [
        {
            "id": "q1",
            "op": "LLMChatOp",
            "inputs": ["Symbols"],
            "messages": [{"role": "user", "content": "Summarize the table."}],
            "config": {"model": "Qwen/Qwen3-8B"},
        }
    ],
}


async def _submit_with_hardware(
    app: FastAPI, yaml_text: str, hardware: dict[str, Any]
) -> Any:
    transport = httpx.ASGITransport(app=app)
    body = _submit_body(yaml_text)
    body["hardware"] = hardware
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    return resp


@pytest.mark.anyio
async def test_dynamic_api_spec_with_gpu_zero_accepted_at_submit(
    app: FastAPI, job_routes: Any, fake_planner: Any
) -> None:
    # An api-driven dynamic spec never dispatches the in-graph proposer, so
    # ``hardware.gpu: 0`` must not be rejected against the synthetic round-0
    # graph. The planner returns STOP, so no real round runs.
    fake_planner([{"next": "STOP"}])
    resp = await _submit_with_hardware(app, _API_DYNAMIC_YAML, {"gpu": 0})
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "completed", record.error


@pytest.mark.anyio
async def test_dynamic_api_spec_engine_fields_not_validated_at_submit(
    app: FastAPI, job_routes: Any, fake_planner: Any
) -> None:
    # An api-driven spec compiles no round-0 graph, so its engine-sizing
    # fields are not validated at submit: a dtype/extra_engine_kwargs conflict
    # that would 422 via engine_overlay is accepted and the job completes.
    yaml_text = (
        _API_DYNAMIC_YAML + "  dtype: bf16\n  extra_engine_kwargs:\n    dtype: fp16\n"
    )
    fake_planner([{"next": "STOP"}])
    record = await _submit_and_run(app, job_routes, yaml_text)
    assert record.status == "completed", record.error


@pytest.mark.anyio
async def test_dynamic_api_spec_preview_rejected(
    app: FastAPI, fake_planner: Any
) -> None:
    # There is no round graph to preview before the external planner runs, so
    # an api-driven dynamic spec is rejected 422 on /jobs/preview.
    fake_planner([{"next": "STOP"}])
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs/preview",
            json=_submit_body(_API_DYNAMIC_YAML),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 422, resp.text
    assert "api-driven dynamic workflow" in resp.json()["detail"]


@pytest.mark.anyio
async def test_dynamic_api_spec_gpu_op_round_fails_parent(
    app: FastAPI, job_routes: Any, fake_planner: Any
) -> None:
    # The api-driven submit guard skips the proposer, but each real dispatched
    # round still honours ``hardware.gpu: 0``: a round whose subgraph contains
    # a GPU op fails the parent with the conflict text.
    fake_planner([_GPU_PLAN, {"next": "STOP"}])
    resp = await _submit_with_hardware(app, _API_DYNAMIC_YAML, {"gpu": 0})
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "failed"
    assert "hardware.gpu=0 conflicts" in (record.error or "")


@pytest.mark.anyio
async def test_dynamic_non_api_spec_with_gpu_zero_rejected(
    app: FastAPI, job_routes: Any
) -> None:
    # A non-api dynamic spec dispatches the in-graph proposer, so the round-0
    # graph contains a GPU op and ``hardware.gpu: 0`` is still rejected 422.
    resp = await _submit_with_hardware(app, _VALID_DYNAMIC_YAML, {"gpu": 0})
    assert resp.status_code == 422, resp.text
    assert "hardware.gpu=0 conflicts" in resp.text


def test_planner_messages_match_in_graph_proposer() -> None:
    """The in-graph proposer renders the same system/user text as the API planner."""
    ops = [
        op
        for op in _plan_ops(copy.deepcopy(_SUBGRAPH_PLAN["ops"]))
        if isinstance(op, OpEntry)
    ]
    registry: dict[str, OpEntry] = {op.id: op for op in ops}
    kwargs: dict[str, Any] = dict(
        goal="analyze market data",
        observations=["earlier"],
        threshold=None,
        library=None,
    )
    build = build_round(
        ops,
        node_registry=registry,
        round_index=1,
        topology=["q1"],
        preview_width=900,
        model="m",
        max_tokens=10,
        temperature=0.1,
        results={},
        **kwargs,
    )
    system, user = planner_messages(topology=["q1"], has_subgraph=True, **kwargs)
    message_op = build.graph.ops["message"]
    assert isinstance(message_op, MessageOpEntry)
    assert message_op.messages[0].content.format_map({}) == system
    format_op = build.graph.ops["format"]
    assert isinstance(format_op, FormatOpEntry)
    assert format_op.template == f"{user}\n\n{{ref0}}"

    api_build = build_round(
        ops,
        node_registry=registry,
        round_index=1,
        topology=["q1"],
        preview_width=900,
        model="m",
        max_tokens=10,
        temperature=0.1,
        results={},
        include_proposer=False,
        **kwargs,
    )
    assert set(api_build.graph.ops) == set(build.graph.ops) - {
        "observation",
        "format",
        "message",
        "proposer",
        "output",
    } - {key for key in build.graph.ops if key.startswith("render_")}


_MULTI_SYMBOL_BODY_INPUTS = {"Symbols": ["NVDA", "MSFT", "AAPL"]}

_LLM_PLAN: dict[str, Any] = {
    "next": "subgraph",
    "ops": [
        {
            "id": "q2",
            "op": "LLMChatOp",
            "inputs": ["q1"],
            "messages": [{"role": "user", "content": "Summarize the table."}],
            "aggregate_table": [{"label": "cap", "node": "q1", "path": "items.table"}],
            "config": {"model": "Qwen/Qwen3-8B"},
        }
    ],
}


async def _submit_multi_symbol(app: FastAPI, job_routes: Any) -> Any:
    body = _submit_body(_VALID_DYNAMIC_YAML)
    body["data"][0]["inputs"] = _MULTI_SYMBOL_BODY_INPUTS.copy()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]["job_id"]


@pytest.mark.anyio
async def test_dynamic_multi_symbol_rounds_slice_per_row_and_forward_row_aligned(
    app: FastAPI, job_routes: Any
) -> None:
    job_id = await _submit_multi_symbol(app, job_routes)
    fake_server = job_routes._fake_runtime_server
    fake_server.plans = [_SUBGRAPH_PLAN, _LLM_PLAN, {"next": "STOP"}]
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "completed", record.error

    # Every round child is one job of three one-row slices that the job
    # manager merges into a single batch.
    assert len(fake_server.executed_graphs) == 3
    for graphs, slices in zip(
        fake_server.executed_graphs, fake_server.workflow_slices_calls
    ):
        assert len(graphs) == 3
        metas = sorted(slices.values(), key=lambda meta: meta.slice_index)
        assert [meta.slice_index for meta in metas] == [0, 1, 2]
        assert [meta.slice_start for meta in metas] == [0, 1, 2]
        assert {meta.slice_length for meta in metas} == {1}
        assert {meta.total_length for meta in metas} == {3}
        assert len({meta.template_hash for meta in metas}) == 1
        assert len({meta.public_graph_name for meta in metas}) == 1
        assert "Symbols" in metas[0].varying_input_keys
        by_slice = {name: slices[name].slice_index for name in slices}
        ordered = sorted(graphs, key=lambda name: by_slice[name])
        assert [graphs[name].inputs["Symbols"] for name in ordered] == [
            ["NVDA"],
            ["MSFT"],
            ["AAPL"],
        ]

    # Round 2 forwards q1's stored items: slice i carries row i's value only.
    round2 = fake_server.executed_graphs[2]
    slices = fake_server.workflow_slices_calls[2]
    ordered = sorted(round2, key=lambda name: slices[name].slice_index)
    explicit = "q1 | items.table"
    assert [json.loads(round2[name].inputs[explicit][0]) for name in ordered] == [
        {"market_cap": 10},
        {"market_cap": 11},
        {"market_cap": 12},
    ]
    assert explicit in slices[ordered[0]].varying_input_keys

    # No op is recomputed: the retrieval runs only in round 1's graphs.
    retrieval_counts = [
        sum(
            1
            for graph in graphs.values()
            for op in graph.iter_ops()
            if type(op).__name__ == "DataRetrievalOp"
        )
        for graphs in fake_server.executed_graphs
    ]
    assert retrieval_counts == [0, 3, 0]

    # The stored round results cover all rows.
    results = record.result.outputs["round"]["results"]
    assert list(results[1].values())[0] == [
        {"market_cap": 10},
        {"market_cap": 11},
        {"market_cap": 12},
    ]


@pytest.mark.anyio
async def test_dynamic_multi_symbol_grouped_forward_materializes_per_row(
    app: FastAPI, job_routes: Any
) -> None:
    job_id = await _submit_multi_symbol(app, job_routes)
    fake_server = job_routes._fake_runtime_server
    fake_server.plans = [_SUBGRAPH_PLAN, _LLM_PLAN, {"next": "STOP"}]
    # Each row's stored value is a two-element list, which a one-row slice
    # cannot carry as a scalar; it is forwarded through a row-aligned
    # materializer instead.
    fake_server.leaf_item = lambda row: {"table": ["a", "b"], "output": ["a", "b"]}
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "completed", record.error

    # Round 2 forwards q1's grouped per-row list via a JSON input per row.
    round2 = fake_server.executed_graphs[2]
    slices = fake_server.workflow_slices_calls[2]
    ordered = sorted(round2, key=lambda name: slices[name].slice_index)
    explicit = "q1 | items.table"
    assert [json.loads(round2[name].inputs[explicit][0]) for name in ordered] == [
        ["a", "b"],
        ["a", "b"],
        ["a", "b"],
    ]
    assert explicit in slices[ordered[0]].varying_input_keys


@pytest.mark.anyio
async def test_dynamic_submit_accepts_multiple_symbols_and_rejects_blank(
    app: FastAPI, job_routes: Any
) -> None:
    await _submit_multi_symbol(app, job_routes)
    body = _submit_body(_VALID_DYNAMIC_YAML)
    body["data"][0]["inputs"] = {"Symbols": ["NVDA", " "]}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 422
    await _run_background(app)


_TEMPLATE_DYNAMIC_YAML = """
name: dynamic
type: dynamic
goal: advance the cases
driver:
  model: Qwen/Qwen3-8B
  max_rounds: 6
  output_location:
    type: s3
    prefix: dynamic/data-free/
  template:
    first:
      ops:
        - id: "Live_r{{round}}"
          op: LambdaOp
          mode: list
          inputs: [Symbols]
          fn_name: advance
          code: |
            def advance(columns):
                return [{"case_id": value} for value in columns[0]]
      export: ["Live_r{{round}}"]
    next:
      ops:
        - id: "Live_r{{round}}"
          op: LambdaOp
          mode: list
          inputs: ["Live_r{{prev}}"]
          fn_name: advance
          code: |
            def advance(columns):
                return json.loads(columns[0][0])
      export: ["Live_r{{round}}"]
    stop_when_empty: "Live_r{{prev}}"
"""


@pytest.mark.anyio
async def test_template_rounds_forward_the_export_then_stop_on_an_empty_one(
    app: FastAPI, job_routes: Any
) -> None:
    body = _submit_body(_TEMPLATE_DYNAMIC_YAML)
    body["data"][0]["inputs"] = _MULTI_SYMBOL_BODY_INPUTS.copy()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["data"]["job_id"]
    fake_server = job_routes._fake_runtime_server
    # Round 1 advances two cases; round 2's next body archives none, which stops
    # the loop before round 3 runs.
    replies = [[{"case_id": 1}, {"case_id": 2}], []]
    fake_server.leaf_item = lambda row: {"output": replies.pop(0)}
    await _run_background(app)
    record = job_routes.jobs[job_id]
    assert record.status == "completed", record.error
    assert len(record.child_job_ids) == 2
    # Each template round dispatches its whole input set as one whole-set slice.
    for slices in fake_server.workflow_slices_calls:
        (meta,) = slices.values()
        assert meta.whole_set is True
        assert meta.slice_length == 1
        assert meta.total_length == 1
        assert meta.varying_input_keys == ()
    # Round 2 binds round 1's export from its stored archive, one input row.
    (graph,) = fake_server.executed_graphs[1].values()
    assert len(graph.inputs["Live_r0"]) == 1
    assert [plan["source"] for plan in record.result.outputs["round"]["plan"]] == [
        "template",
        "template",
        "template",
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("reply", "rounds"),
    [([], 2), ([{"case_id": 1}], 6)],
    ids=["empty-stops", "rows-continue"],
)
async def test_template_stop_counts_a_list_mode_export(
    app: FastAPI, job_routes: Any, reply: list[dict[str, Any]], rounds: int
) -> None:
    # A list-mode export archives its whole returned list inside one item, so an
    # empty round archives ``[{"output": []}]``; counting that as one element
    # would run every round to ``max_rounds``.
    body = _submit_body(_TEMPLATE_DYNAMIC_YAML)
    body["data"][0]["inputs"] = _MULTI_SYMBOL_BODY_INPUTS.copy()
    fake_server = job_routes._fake_runtime_server
    fake_server.list_mode_archive = True
    opened = [[{"case_id": 1}, {"case_id": 2}]]
    fake_server.leaf_item = lambda row: {"output": opened.pop() if opened else reply}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    await _run_background(app)
    record = job_routes.jobs[resp.json()["data"]["job_id"]]
    assert record.status == "completed", record.error
    assert len(record.child_job_ids) == rounds


_TEMPLATE_ROWWISE_YAML = """
name: dynamic
type: dynamic
goal: advance the cases
driver:
  model: Qwen/Qwen3-8B
  max_rounds: 3
  output_location:
    type: s3
    prefix: dynamic/data-free/
  template:
    first:
      ops:
        - id: "Live_r{{round}}"
          op: LambdaOp
          mode: list
          inputs: [Symbols]
          fn_name: advance
          code: |
            def advance(columns):
                return [{"case_id": value} for value in columns[0]]
      export: ["Live_r{{round}}"]
    next:
      ops:
        - id: "Live_r{{round}}"
          op: LambdaOp
          mode: list
          inputs: [Symbols]
          fn_name: advance
          code: |
            def advance(columns):
                return json.loads(columns[0][0])
        - id: "Step_r{{round}}"
          op: LLMChatOp
          inputs: ["Live_r{{prev}}"]
          messages: [{role: user, content: "Advance the case."}]
          aggregate_table:
            - {label: rows, node: "Live_r{{prev}}", path: items.output}
          config: {model: Qwen/Qwen3-8B}
      export: ["Live_r{{round}}"]
    stop_when_empty: "Live_r{{prev}}"
"""


@pytest.mark.anyio
async def test_template_round_forwards_one_value_per_live_row(
    app: FastAPI, job_routes: Any
) -> None:
    # A rowwise column naming the previous round's node flattens to one value per
    # live row, so round 2's forwarded input holds K values next to N symbols;
    # the whole-set slice must not compare the two lengths.
    body = _submit_body(_TEMPLATE_ROWWISE_YAML)
    body["data"][0]["inputs"] = _MULTI_SYMBOL_BODY_INPUTS.copy()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    fake_server = job_routes._fake_runtime_server
    fake_server.leaf_item = lambda row: {"output": [{"case_id": 1}, {"case_id": 2}]}
    await _run_background(app)
    record = job_routes.jobs[resp.json()["data"]["job_id"]]
    assert record.status == "completed", record.error
    for slices in fake_server.workflow_slices_calls:
        (meta,) = slices.values()
        assert (meta.whole_set, meta.slice_length, meta.total_length) == (True, 1, 1)


def test_a_library_retrieval_keeps_its_param_bindings_into_the_round() -> None:
    # A dynamic library template declares param_bindings beside its params; the
    # round that references it binds the slot and keeps the rest of the spec.
    library = {
        "top_peers": {
            "op": "DataRetrievalOp",
            "data_spec": {
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT symbol FROM peers WHERE s = {p} ORDER BY 1",
                "params": [{"label": "p", "node": "Symbols"}],
                "param_bindings": [{"label": "p", "input": 0}],
            },
        }
    }
    plan = [
        {"id": "syms", "op": "DataOp", "data": ["AAPL"]},
        {"id": "peers", "ref": "top_peers", "inputs": ["syms"]},
    ]
    validated = validate_plan_text(json.dumps({"next": "subgraph", "ops": plan}))
    assert validated is not None
    round_build = build_round(
        validated.ops,
        node_registry={},
        round_index=1,
        goal="g",
        observations=[],
        topology=[],
        preview_width=100,
        model="m",
        max_tokens=10,
        temperature=0.1,
        library=validate_library(library),
        include_proposer=False,
    )
    (retrieval_round,) = [
        entry
        for entry in round_build.graph.ops.values()
        if entry.op == "DataRetrievalOp"
    ]
    assert isinstance(retrieval_round, RetrievalOpEntry)
    assert retrieval_round.data_spec.params[0].node is not None
    assert retrieval_round.data_spec.params[0].node.startswith("data_round_1_syms_")


_CONVERGENT_YAML = """
name: demo
inputs:
  State: ["seed"]
ops:
  - id: Prep
    op: LambdaOp
    mode: list
    inputs: [State]
    fn_name: prep
    code: 'def prep(x): return x'
  - id: R
    op: RepeatOp
    times: {times}
    input: Prep
    output: Step
    until_settled: {{row_key: node_id, active: touched, settled: accepted}}
    body:
      - id: Step
        op: LambdaOp
        inputs: [$in]
        fn_name: step
        code: 'def step(x): return x'
  - id: Tail
    op: LambdaOp
    inputs: [R]
    fn_name: tail
    code: 'def tail(x): return x'
outputs:
  - name: result
    ref: Tail
"""


def _conv_body(times: int = 3, workflow: str | None = None) -> dict[str, Any]:
    body = _submit_body(workflow or _CONVERGENT_YAML.format(times=times))
    body["data"][0]["inputs"] = {"State": ["seed"]}
    return body


def _conv_rows(*rows: tuple[str, object, object]) -> list[dict[str, Any]]:
    return [{"node_id": n, "touched": t, "accepted": s} for n, t, s in rows]


def _conv_plan(
    rounds: list[list[dict[str, Any]]], original: list[dict[str, Any]] | None = None
):
    state = {"i": 0}

    def plan(index: int, graphs: dict[str, Any]) -> dict[str, Any]:
        i, graph_name = state["i"], next(iter(graphs))
        state["i"] += 1
        names = {op.spec.name for g in graphs.values() for op in g.iter_ops(OutputOp)}
        if "result" in names:
            return {graph_name: {"result": [json.dumps({"done": True})]}}
        rows = rounds[min(i, len(rounds) - 1)]
        out = {"export_R": [json.dumps(row) for row in rows]}
        if "export_Prep" in names:
            base = rounds[0] if original is None else original
            out["export_Prep"] = [json.dumps(row) for row in base]
        return {graph_name: out}

    return plan


async def _conv_run(
    app: FastAPI,
    job_routes: Any,
    rounds: list[list[dict[str, Any]]],
    times: int = 3,
    original: list[dict[str, Any]] | None = None,
) -> Any:
    job_routes._fake_runtime_server.outputs_plan = _conv_plan(rounds, original)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        resp = await c.post(
            "/jobs",
            json=_conv_body(times),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    await _run_background(app)
    return job_routes.jobs[resp.json()["data"]["job_id"]]


@pytest.mark.anyio
async def test_convergent_runs_changed_carries_and_tail(
    app: FastAPI, job_routes: Any
) -> None:
    rounds = [
        _conv_rows(("a", True, False), ("b", True, False)),
        _conv_rows(("a", True, True), ("b", True, False)),
        _conv_rows(("a", True, True), ("b", True, True)),
    ]
    record = await _conv_run(app, job_routes, rounds)
    fake = job_routes._fake_runtime_server
    assert record.status == "completed", record.error
    assert len(record.child_job_ids) == 4 == len(fake.executed_graphs)
    for i, graphs in enumerate(fake.executed_graphs):
        (graph,) = graphs.values()
        assert list(graphs) == ["demo"]
        assert fake.configs[i].isolate_dispatch is True
        assert fake.configs[i].chain_id == record.job_id
        assert fake.configs[i].chain_round == i + 1
        meta = next(iter(fake.workflow_slices_calls[i].values()))
        assert meta.public_graph_name == "demo"
        lambdas = [
            op.spec.id for op in graph.iter_ops() if op.spec.id.startswith("lambda_")
        ]
        assert sum("_Prep_" in x for x in lambdas) == (1 if i == 0 else 0)
        assert sum("_Step_" in x for x in lambdas) == (1 if i < 3 else 0)
        assert sum("_Tail_" in x for x in lambdas) == (1 if i == 3 else 0)
    r2 = next(iter(fake.executed_graphs[1].values()))
    r3 = next(iter(fake.executed_graphs[2].values()))
    assert json.loads(r3.inputs["R"][0])["accepted"] is True
    assert json.loads(r2.inputs["R"][1])["accepted"] is False
    assert len(r3.inputs["Prep"]) == 2
    assert len(next(iter(fake.executed_graphs[3].values())).inputs["R"]) == 2
    assert record.seed == 0
    cp = record.convergent_checkpoint
    assert cp is not None and (cp.iteration, cp.settled) == (3, True)
    assert cp.child_job_id == record.child_job_ids[2]
    assert record.result.outputs == {"demo": {"result": ['{"done": true}']}}


@pytest.mark.anyio
async def test_convergent_zero_active_rows_and_early_settlement(
    app: FastAPI, job_routes: Any
) -> None:
    record = await _conv_run(app, job_routes, [_conv_rows(("a", False, True))])
    assert record.status == "completed", record.error
    assert len(record.child_job_ids) == 2
    assert job_routes._fake_runtime_server.configs[-1].chain_round == 2


@pytest.mark.anyio
async def test_convergent_settles_on_round_sixteen_and_tails(
    app: FastAPI, job_routes: Any
) -> None:
    pending = _conv_rows(("a", True, False))
    settled = _conv_rows(("a", True, True))
    record = await _conv_run(app, job_routes, [pending] * 15 + [settled], times=16)
    assert record.status == "completed", record.error
    assert len(record.child_job_ids) == 17
    assert record.convergent_checkpoint is not None
    assert record.convergent_checkpoint.iteration == 16


@pytest.mark.anyio
async def test_convergent_unresolved_at_sixteen_fails_before_tail(
    app: FastAPI, job_routes: Any
) -> None:
    record = await _conv_run(
        app, job_routes, [_conv_rows(("a", True, False))], times=16
    )
    assert record.status == "failed"
    assert "unresolved at 16" in (record.error or "")
    assert len(record.child_job_ids) == 16
    assert len(job_routes._fake_runtime_server.executed_graphs) == 16


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("first", "later", "message"),
    [
        ([], None, "carry keys changed"),
        (_conv_rows(("a", True, False)), None, "carry keys changed"),
        (
            _conv_rows(("a", False, False), ("b", True, False)),
            None,
            "changed active flag",
        ),
        (_conv_rows(("a", True, False), ("b", True, False)), [], "carry keys changed"),
        (
            _conv_rows(("a", True, False), ("a", True, False)),
            None,
            "duplicate carry key",
        ),
        (
            _conv_rows(("a", True, False), ("b", True, False)),
            [{"node_id": "b", "touched": True, "accepted": True}],
            "carry keys changed",
        ),
        (
            _conv_rows(("a", True, False), ("b", True, False)),
            _conv_rows(("a", False, True), ("b", True, True)),
            "changed active flag",
        ),
        (
            [{"node_id": "a", "touched": "yes", "accepted": False}],
            None,
            "must be a boolean",
        ),
        (
            [{"node_id": True, "touched": True, "accepted": False}],
            None,
            "string or integer",
        ),
    ],
)
async def test_convergent_rejects_bad_carry(
    app: FastAPI,
    job_routes: Any,
    first: list[dict[str, Any]],
    later: list[dict[str, Any]] | None,
    message: str,
) -> None:
    rounds = [first] + ([later] if later is not None else [])
    original = _conv_rows(("a", True, False), ("b", True, False))
    record = await _conv_run(app, job_routes, rounds, original=original)
    fake = job_routes._fake_runtime_server
    assert record.status == "failed"
    assert message in (record.error or "")
    assert (
        len(record.child_job_ids)
        == len(fake.executed_graphs)
        == (2 if later is not None else 1)
    )


@pytest.mark.anyio
async def test_convergent_genuinely_empty_original_settles(
    app: FastAPI, job_routes: Any
) -> None:
    record = await _conv_run(app, job_routes, [[]], original=[])
    assert record.status == "completed", record.error
    assert len(record.child_job_ids) == 2


@pytest.mark.anyio
async def test_convergent_direct_input_carry_is_frozen(
    app: FastAPI, job_routes: Any
) -> None:
    workflow = _CONVERGENT_YAML.format(times=3).replace("input: Prep", "input: State")
    body = _conv_body(workflow=workflow)
    body["data"][0]["input_batch_size"] = 2
    body["data"][0]["inputs"] = {
        "State": [
            json.dumps(r) for r in _conv_rows(("a", True, False), ("b", True, False))
        ]
    }
    job_routes._fake_runtime_server.outputs_plan = _conv_plan(
        [_conv_rows(("a", False, True), ("b", True, True))]
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        resp = await c.post(
            "/jobs",
            json=body,
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 200, resp.text
    await _run_background(app)
    record = job_routes.jobs[resp.json()["data"]["job_id"]]
    assert record.status == "failed"
    assert "changed active flag" in (record.error or "")
    assert len(job_routes._fake_runtime_server.executed_graphs) == 1


@pytest.mark.anyio
async def test_convergent_missing_or_malformed_export_fails(
    app: FastAPI, job_routes: Any
) -> None:
    def plan(index: int, graphs: dict[str, Any]) -> dict[str, Any]:
        name = next(iter(graphs))
        if index == 0:
            return {
                name: {
                    "export_Prep": [json.dumps(["p"])],
                    "export_R": [json.dumps(_conv_rows(("a", True, False))[0])],
                }
            }
        return {name: {"export_R": [json.dumps(["not-an-object"])]}}

    job_routes._fake_runtime_server.outputs_plan = plan
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        resp = await c.post(
            "/jobs",
            json=_conv_body(),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    await _run_background(app)
    record = job_routes.jobs[resp.json()["data"]["job_id"]]
    assert record.status == "failed"
    assert "carry row 0 needs 'node_id'" in (record.error or "")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("inputs: [$in]", "inputs: [Tail]", "reads 'Tail'"),
        ("ref: Tail", "ref: Nope", "unknown id"),
    ],
)
async def test_convergent_rejects_unsupported_shapes_at_submit(
    app: FastAPI, old: str, new: str, message: str
) -> None:
    workflow = _CONVERGENT_YAML.format(times=3).replace(old, new)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        resp = await c.post(
            "/jobs",
            json=_conv_body(workflow=workflow),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    assert resp.status_code == 422, resp.text
    assert message in resp.text


@pytest.mark.anyio
async def test_convergent_cancel_during_child(
    app: FastAPI, job_routes: Any, wait_for_inflight_child: Any
) -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        resp = await c.post(
            "/jobs",
            json=_conv_body(),
            headers={"Authorization": "Bearer token", "Workflow-Format": "yaml"},
        )
    job_id = resp.json()["data"]["job_id"]
    job_routes._fake_runtime_server.hang_rounds = {0}
    task = asyncio.create_task(_run_background(app))
    child_id = await wait_for_inflight_child(job_routes, job_id)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        cancel = await c.post(
            f"/jobs/{job_id}/cancel", headers={"Authorization": "Bearer token"}
        )
    assert cancel.status_code == 200, cancel.text
    await task
    assert job_routes.jobs[job_id].status == "cancelled"
    assert job_routes.jobs[child_id].status == "cancelled"


@pytest.mark.asyncio
async def test_convergent_restart_fails_without_replay(
    job_routes: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = InMemoryJobStorage()
    monkeypatch.setattr(job_routes, "_job_storage", storage)
    job_storage_module._job_storage = storage
    cp = ConvergentCheckpoint(
        child_job_id="child-1",
        iteration=1,
        export_name="export_R",
        settled=False,
        pending=["a"],
    )
    storage.save(
        JobRecord(
            job_id="conv-restart",
            status=JobStatus.RUNNING,
            submitted_at="2026-12-17T00:00:00+00:00",
            inputs={"demo": {"State": ["seed"]}},
            output_location={
                "demo": S3Location(type=LocationType.S3, prefix="dynamic/data-free/")
            },
            convergent_checkpoint=cp,
        )
    )
    monkeypatch.setattr(job_routes, "jobs", {})
    assert await job_routes.recover_in_flight_jobs(reason="restart") == 1
    raw = storage.load("conv-restart")
    assert raw is not None
    loaded = record_from_payload(raw)
    assert loaded.status == JobStatus.FAILED
    assert loaded.convergent_checkpoint == cp
