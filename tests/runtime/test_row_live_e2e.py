"""End-to-end CPU gate of the per-row RepeatOp live wiring.

A YAML job is submitted through the normal jobs API against a started
``LumilakeServer`` whose FlowMesh endpoint is a local stand-in. The stand-in
runs ordinary python cuts for real, answers a test-only model behind the
proxy for one serve task and runs the hardened row Python child over the
host's staged Unix socket. The gate checks the four ordered gathers, the
service starts, journal files and usage, then forces the refusal cases.
"""

import asyncio
import json
import logging
import os
import socket
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio
import yaml
from fastapi import FastAPI

import lumilake_server.utils.job_storage as job_storage_module
from lumilake import envs
from lumilake_server import hooks as hook_registry
from lumilake_server.records import JobRecord
from lumilake_server.runtime import row_placement
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.row_journal import (
    parse_manifest,
    parse_segment,
)
from lumilake_server.runtime.row_services import RowServiceOwner
from lumilake_server.runtime.server import LumilakeServer, LumilakeServerConfig
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.runtime.flowmesh_standin import (
    CPU_WORKER,
    SERVE_MODEL,
    FlowMeshStandIn,
)
from tests.support.clock import VirtualClock

_LOGGER = logging.getLogger("test.row_live_e2e")

_MARK_FN = (
    "def mark_stage(rows):\n"
    "    carry, topics = rows\n"
    "    return [\n"
    "        {'node_id': r['node_id'], 'topic': topics[0], 'accepted': False,"
    " 'stages': list(r.get('stages', [])) + ['mark']}\n"
    "        for r in carry\n"
    "    ]\n"
)
_PROMPT_FN = (
    "def stage_prompt(rows):\n"
    "    carry, topics = rows\n"
    "    return [f\"ask {topics[0]} {r['node_id']}\" for r in carry]\n"
)


def _decide_fn(stage: int) -> str:
    return (
        "def stage_decide(rows):\n"
        "    carry, replies = rows\n"
        "    out = []\n"
        "    for r, reply in zip(carry, replies):\n"
        "        row = dict(r)\n"
        "        row['accepted'] = True\n"
        f"        row['stages'] = list(r.get('stages', [])) + ['stage{stage}']\n"
        "        row['reply'] = reply\n"
        "        row['replies'] = list(r.get('replies', [])) + [reply]\n"
        "        out.append(row)\n"
        "    return out\n"
    )


def _four_stage_document(
    *,
    attempts: list[float] | None = None,
    model: str = SERVE_MODEL,
) -> dict[str, Any]:
    functions: dict[str, str] = {
        "mark": _MARK_FN,
        "prompt": _PROMPT_FN,
        "row": "def row(rows):\n    return list(rows[0])\n",
        "tag": (
            "def tag(rows):\n"
            "    items = rows[0]\n"
            "    return [dict(r, tagged=True) for r in items]\n"
        ),
        "barrier": (
            "def barrier(rows):\n"
            "    items, topics = rows\n"
            "    return [dict(r, topic_seen=topics[0]) for r in items]\n"
        ),
        "deliver": (
            "def deliver(rows):\n"
            "    items, tags = rows\n"
            "    return [\n"
            "        {'node_id': r['node_id'], 'accepted': r['accepted'],"
            " 'reply': r['reply'], 'replies': r['replies'],"
            " 'stages': r['stages'],"
            " 'tagged': r.get('tagged'), 'tag_count': len(tags)}\n"
            "        for r in items\n"
            "    ]\n"
        ),
    }
    ops: list[dict[str, Any]] = [
        {
            "id": "Tag",
            "op": "LambdaOp",
            "inputs": ["Touched"],
            "mode": "list",
            "fn_name": "tag",
            "uses": ["tag"],
        }
    ]
    previous = "Tag"
    for index in range(4):
        functions[f"decide{index}"] = _decide_fn(index)
        body = [
            {
                "id": f"Prompt{index}",
                "op": "LambdaOp",
                "inputs": ["$in", "TopicStrings"],
                "mode": "list",
                "fn_name": "stage_prompt",
                "uses": ["prompt"],
            },
            {
                "id": f"Chat{index}",
                "op": "LLMChatOp",
                "inputs": [f"Prompt{index}"],
                "rowwise_template": "{p}",
                "rowwise_columns": [{"label": "p", "node": f"Prompt{index}"}],
                "messages": [{"role": "user", "content": "{p}"}],
                "config": {"model": model, "gpu_memory_utilization": 0.5},
            },
            {
                "id": f"Step{index}",
                "op": "LambdaOp",
                "inputs": ["$in", f"Chat{index}"],
                "mode": "list",
                "fn_name": "stage_decide",
                "uses": [f"decide{index}"],
            },
        ]
        ops.append(
            {
                "id": f"Stage{index}",
                "op": "RepeatOp",
                "input": previous,
                "key": "node_id",
                "until": "accepted",
                "max_iter": 5,
                "attempt_seconds": attempts or [40, 80],
                "output": f"Step{index}",
                "body": body,
            }
        )
        if index < 3:
            ops.append(
                {
                    "id": f"Barrier{index}",
                    "op": "LambdaOp",
                    "inputs": [f"Stage{index}", "TopicStrings"],
                    "mode": "list",
                    "fn_name": "barrier",
                    "uses": ["barrier"],
                }
            )
            previous = f"Barrier{index}"
        else:
            previous = f"Stage{index}"
    ops.append(
        {
            "id": "Deliver",
            "op": "LambdaOp",
            "inputs": [previous, "Tag"],
            "mode": "list",
            "fn_name": "deliver",
            "uses": ["deliver"],
        }
    )
    return {
        "name": "rows",
        "inputs": {
            "Touched": [json.dumps({"node_id": "a"}), json.dumps({"node_id": "b"})],
            "TopicStrings": ["t0"],
        },
        "functions": functions,
        "ops": ops,
        "outputs": [{"name": "result", "ref": "Deliver"}],
    }


def _seed_rows(*rows: str) -> list[str]:
    return [json.dumps({"node_id": row}) for row in rows]


class _Gate:
    """A started server, the stand-in FlowMesh and a local span store."""

    def __init__(
        self,
        tmp_path: Path,
        stand_in: FlowMeshStandIn,
        storage: InMemoryJobStorage,
        clock: VirtualClock,
        job_routes: Any,
    ) -> None:
        self.tmp_path = tmp_path
        self.stand_in = stand_in
        self.storage = storage
        self.clock = clock
        self.job_routes = job_routes
        self.spans: list[dict[str, Any]] = []
        self.service_registrations: list[tuple[str, str, str]] = []
        self.server = LumilakeServer(
            config=LumilakeServerConfig(
                is_local=True,
                batch_size=4,
                cpu_worker_group_size=1,
                gpu_worker_group_size=1,
                poll_interval_seconds=0.01,
            ),
            logger=_LOGGER,
        )
        self.app = FastAPI()
        self.app.state.logger = _LOGGER
        self.app.state.background_tasks = set()
        self.app.include_router(job_routes.router)

    def start(self) -> None:
        self.server.start()

    def close(self) -> None:
        if self.server.is_started:
            self.server.close()
        LumilakeServer._instance = None

    def records(self, job_id: str) -> list[Any]:
        return [
            record
            for key in sorted(self.storage._blobs)
            if key.startswith("row-journal/")
            for record in self._job_segments(key, job_id)
        ]

    def _job_segments(self, key: str, job_id: str) -> list[Any]:
        if not key.endswith("/manifest.json"):
            return []
        body, _ = self.storage._blobs[key]
        manifest = parse_manifest(body)
        if manifest.job_id != job_id:
            return []
        return [
            record
            for segment in manifest.segments
            for record in parse_segment(self.storage._blobs[segment][0])
        ]

    def manifest(self, job_id: str) -> Any:
        for key in self.storage._blobs:
            if key.startswith("row-journal/") and key.endswith("/manifest.json"):
                manifest = parse_manifest(self.storage._blobs[key][0])
                if manifest.job_id == job_id:
                    return manifest
        raise AssertionError(f"no journal manifest for {job_id}")


@pytest_asyncio.fixture
async def one_cpu_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[_Gate]:
    async with _running_gate(tmp_path, monkeypatch, one_cpu=True) as harness:
        yield harness


@pytest_asyncio.fixture
async def gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Gate]:
    async with _running_gate(tmp_path, monkeypatch, one_cpu=False) as harness:
        yield harness


@asynccontextmanager
async def _running_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    one_cpu: bool,
) -> AsyncIterator[_Gate]:
    storage = InMemoryJobStorage()
    clock = VirtualClock()
    blob_root = tmp_path / "blobs"
    ipc_root = tmp_path / "ipc"
    ipc_root.mkdir()
    stand_in = FlowMeshStandIn(
        blob_root,
        container_to_host=lambda path: path.replace(
            "/mnt/ll-row", str(ipc_root / "current")
        ),
        blob_source=lambda key: (
            storage._blobs[key][0] if key in storage._blobs else None
        ),
        ready_delay=0.01,
        one_cpu=one_cpu,
    )
    monkeypatch.setattr(job_storage_module, "_job_storage", storage)
    monkeypatch.setattr(envs, "S3_ARCHIVE_PREFIX", "test-bucket/archive")
    # The jobs route binds its storage at import time; import it after the
    # fixture has installed the in-memory store and the archive prefix.
    from lumilake_server.routes import jobs as job_routes_module

    monkeypatch.setattr(job_routes_module, "_job_storage", storage)
    monkeypatch.setattr(job_routes_module, "jobs", {})
    monkeypatch.setattr(envs, "RUNTIME_ORCHESTRATOR_URL", stand_in.base)
    monkeypatch.setattr(envs, "LUMID_DATA_URL", "http://lumid-data")
    monkeypatch.setattr(envs, "LUMID_DATA_TOKEN", "test-token")
    monkeypatch.setattr(envs, "RUNTIME_TOKEN", "test-pat")
    monkeypatch.setattr(envs, "LUMILAKE_DISABLE_DATA_PROFILE", True)
    monkeypatch.setattr(envs, "S3_DATA_PREFIX", "data")
    monkeypatch.setattr(envs, "LUMILAKE_POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(envs, "LUMILAKE_POLL_TIMEOUT_SECONDS", 30.0)
    monkeypatch.setattr(row_placement, "ROW_IPC_HOST_ROOT", str(ipc_root / "current"))
    monkeypatch.setattr(
        job_routes_module,
        "put_blob",
        lambda key, body, content_type: storage.save_blob(key, body, content_type),
    )

    original_for_context = RowServiceOwner.for_context

    def _for_context(
        cls: type[RowServiceOwner],
        plans: Any,
        placements: Any,
        journal: Any,
        **kwargs: Any,
    ) -> RowServiceOwner:
        kwargs.setdefault("expected_uid", os.getuid())
        kwargs.setdefault("clock", clock)
        return original_for_context(plans, placements, journal, **kwargs)

    monkeypatch.setattr(RowServiceOwner, "for_context", classmethod(_for_context))

    saved_identity = list(hook_registry.IDENTITY_PROVIDERS)
    saved_guards = list(hook_registry.SUBMISSION_GUARDS)
    saved_permissions = list(hook_registry.PERMISSION_CHECKERS)
    saved_registrars = list(hook_registry.RESOURCE_REGISTRARS)
    saved_usage = list(hook_registry.USAGE_SINKS)
    hook_registry.IDENTITY_PROVIDERS.clear()
    hook_registry.SUBMISSION_GUARDS.clear()
    hook_registry.PERMISSION_CHECKERS.clear()
    hook_registry.RESOURCE_REGISTRARS.clear()
    hook_registry.USAGE_SINKS.clear()

    harness = _Gate(tmp_path, stand_in, storage, clock, job_routes_module)
    original_register = harness.server.runtime_manager.register_service_workflow

    def _register(
        request_id: str,
        batch_id: str,
        workflow_id: str,
        task_id: str,
    ) -> None:
        harness.service_registrations.append((batch_id, workflow_id, task_id))
        original_register(request_id, batch_id, workflow_id, task_id)

    monkeypatch.setattr(
        harness.server.runtime_manager, "register_service_workflow", _register
    )

    async def _fake_schedule(**kwargs: Any) -> Schedule:
        graph = kwargs["runtime_graph"]
        selected = kwargs["selected_workers"]
        cpu = CPU_WORKER if CPU_WORKER in selected else selected[-1]
        return Schedule(
            worker_assignment={worker: [] for worker in selected}
            | {cpu: list(graph.nodes)}
        )

    monkeypatch.setattr(
        harness.server, "_generate_schedule_in_subprocess", _fake_schedule
    )
    harness.start()
    try:
        yield harness
    finally:
        harness.close()
        stand_in.close()
        hook_registry.IDENTITY_PROVIDERS[:] = saved_identity
        hook_registry.SUBMISSION_GUARDS[:] = saved_guards
        hook_registry.PERMISSION_CHECKERS[:] = saved_permissions
        hook_registry.RESOURCE_REGISTRARS[:] = saved_registrars
        hook_registry.USAGE_SINKS[:] = saved_usage


async def _post_job(
    gate: _Gate,
    document: dict[str, Any],
    *,
    inputs: dict[str, list[str]] | None = None,
) -> str:
    resolved_inputs = inputs if inputs is not None else document["inputs"]
    payload = {
        "data": [
            {
                "name": document["name"],
                "workflow": yaml.safe_dump(document, sort_keys=False),
                "inputs": resolved_inputs,
                "input_batch_size": max(
                    (len(values) for values in resolved_inputs.values()),
                    default=1,
                ),
                "output_location": {"type": "s3", "prefix": "out/"},
            }
        ]
    }
    transport = httpx.ASGITransport(app=gate.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/jobs",
            json=payload,
            headers={"Workflow-Format": "yaml"},
        )
    assert response.status_code == 200, response.text
    return response.json()["data"]["job_id"]


async def _cancel(gate: _Gate, job_id: str) -> None:
    transport = httpx.ASGITransport(app=gate.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(f"/jobs/{job_id}/cancel")
    assert response.status_code == 200, response.text


def _outputs(record: JobRecord) -> dict[str, Any]:
    result = record.result
    if result is None:
        raise AssertionError(f"job {record.job_id} has no result")
    return result.model_dump()["outputs"]


async def _wait_job(
    gate: _Gate,
    job_id: str,
    *,
    timeout: float = 30.0,
) -> JobRecord:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = await gate.job_routes._load_job_record(job_id)
        if record is not None and record.status in {"completed", "failed", "cancelled"}:
            return record
        await asyncio.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")


async def _submit(
    gate: _Gate,
    document: dict[str, Any],
    *,
    inputs: dict[str, list[str]] | None = None,
) -> tuple[str, JobRecord]:
    job_id = await _post_job(gate, document, inputs=inputs)
    tasks = list(gate.app.state.background_tasks)
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    record = await _wait_job(gate, job_id)
    return job_id, record


def _bypass_document() -> dict[str, Any]:
    return {
        "name": "plain",
        "inputs": {"Touched": _seed_rows("x", "y"), "Topics": ["t"]},
        "functions": {
            "decide": (
                "def decide(rows):\n"
                "    carry, topics = rows\n"
                "    return [\n"
                "        {'node_id': r['node_id'], 'accepted': True,"
                " 'words': len(r['node_id']), 'topic': topics[0]}\n"
                "        for r in carry\n"
                "    ]\n"
            ),
            "row": "def row(rows):\n    return list(rows[0])\n",
        },
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 3,
                "attempt_seconds": [40, 80],
                "output": "Step",
                "body": [
                    {
                        "id": "Step",
                        "op": "LambdaOp",
                        "inputs": ["$in", "Topics"],
                        "mode": "list",
                        "fn_name": "decide",
                        "uses": ["decide"],
                    }
                ],
            },
            {
                "id": "Endpoints",
                "op": "LambdaOp",
                "inputs": ["Updated"],
                "mode": "list",
                "fn_name": "row",
                "uses": ["row"],
            },
        ],
        "outputs": [{"name": "result", "ref": "Endpoints"}],
    }


@pytest.mark.asyncio
async def test_four_stage_job_runs_with_one_serve_and_a_child_per_competing_cut(
    gate: _Gate,
) -> None:
    document = _four_stage_document()
    job_id, record = await _submit(gate, document)
    assert record.status == "completed", record.error
    outputs = _outputs(record)
    rows = json.loads(outputs["rows"]["result"][0])
    assert [row["node_id"] for row in rows] == ["a", "b"]
    assert all(
        row["stages"] == ["stage0", "stage1", "stage2", "stage3"] for row in rows
    ), rows
    assert all(row["accepted"] for row in rows)
    replies = rows[0]["replies"] + rows[1]["replies"]
    assert len(rows[0]["replies"]) == 4 and len(rows[1]["replies"]) == 4
    assert sorted(replies) == [f"r{n}" for n in range(1, 9)]
    assert rows[0]["tagged"] and rows[0]["tag_count"] == 2
    # Five competing cuts share one CPU: four separate Python children end
    # before the following cut, and one serve stays up.
    submissions = gate.stand_in.workflow_submissions
    specs = [entry["workflow"]["spec"] for entry in submissions]
    graphs = [spec for spec in specs if "graph" in spec]
    stages = [spec["stages"][0]["spec"] for spec in specs if "stages" in spec]
    assert len(graphs) == 5
    assert sorted(spec["taskType"] for spec in stages) == [
        "python",
        "python",
        "python",
        "python",
        "serve",
    ]
    assert len(gate.stand_in.chat_requests) == 8
    manifest = gate.manifest(job_id)
    python_services = [s for s in manifest.services if s.service.value == "python"]
    serve_services = [s for s in manifest.services if s.service.value == "serve"]
    assert len(python_services) == 4
    assert len(serve_services) == 1
    assert len(manifest.services) == 5
    assert len({service.submit_id for service in manifest.services}) == 5
    assert (
        len({(service.workflow_id, service.task_id) for service in manifest.services})
        == 5
    )
    assert gate.stand_in.stop_calls == [serve_services[0].task_id]
    service_ids = {service.workflow_id for service in manifest.services}
    graph_ids = {
        entry["workflow_id"]
        for entry in submissions
        if "graph" in entry["workflow"]["spec"]
    }
    assert set(record.trace_ids) == service_ids | graph_ids
    registrations = gate.service_registrations
    assert len(registrations) == 5
    assert {bid for bid, _, _ in registrations} == {
        f"row-service-{service.submit_id}" for service in manifest.services
    }
    assert {(wf, task) for _, wf, task in registrations} == {
        (service.workflow_id, service.task_id) for service in manifest.services
    }


@pytest.mark.asyncio
async def test_gather_node_output_returns_parseable_json_rows(
    gate: _Gate,
) -> None:
    document = _bypass_document()
    document["outputs"] = [{"name": "result", "ref": "Updated"}]
    job_id, record = await _submit(gate, document)
    assert record.status == "completed", record.error
    outputs = _outputs(record)
    values = outputs["plain"]["result"]
    assert len(values) == 1
    rows = json.loads(values[0])
    assert rows == [
        {"node_id": "x", "accepted": True, "words": 1, "topic": "t"},
        {"node_id": "y", "accepted": True, "words": 1, "topic": "t"},
    ]


@pytest.mark.asyncio
async def test_plain_input_bound_repeat_runs_from_gather_literals(
    gate: _Gate,
) -> None:
    inputs = {
        "Touched": _seed_rows("x", "y"),
        "Topics": ["t"],
    }
    job_id, record = await _submit(gate, _bypass_document(), inputs=inputs)
    assert record.status == "completed", record.error
    outputs = _outputs(record)
    rows = json.loads(outputs["plain"]["result"][0])
    assert rows == [
        {"node_id": "x", "accepted": True, "words": 1, "topic": "t"},
        {"node_id": "y", "accepted": True, "words": 1, "topic": "t"},
    ]
    submissions = gate.stand_in.workflow_submissions
    specs = [entry["workflow"]["spec"] for entry in submissions]
    assert sum("graph" in spec for spec in specs) == 1
    child = [spec["stages"][0]["spec"] for spec in specs if "stages" in spec]
    assert [spec["taskType"] for spec in child] == ["python"]
    manifest = gate.manifest(job_id)
    assert [service.service.value for service in manifest.services] == ["python"]


def _empty_ancestor_document() -> dict[str, Any]:
    document = _bypass_document()
    document["inputs"] = {
        "Touched": _seed_rows("x", "y"),
        "Topics": ["t"],
    }
    document["functions"]["keep"] = "def keep(rows):\n    return []\n"
    document["ops"].insert(
        0,
        {
            "id": "Prepared",
            "op": "LambdaOp",
            "inputs": ["Touched"],
            "mode": "list",
            "fn_name": "keep",
            "uses": ["keep"],
        },
    )
    document["ops"][1]["input"] = "Prepared"
    return document


@pytest.mark.asyncio
async def test_empty_row_input_completes_without_starting_services(
    gate: _Gate,
) -> None:
    document = _empty_ancestor_document()
    job_id, record = await _submit(gate, document)
    assert record.status == "completed", record.error
    outputs = _outputs(record)
    assert outputs["plain"]["result"] in ([], ["[]"])
    assert all(
        "graph" in entry["workflow"]["spec"]
        for entry in gate.stand_in.workflow_submissions
    )
    assert gate.records(job_id) == []
    services = [
        service
        for key in gate.storage._blobs
        if key.startswith("row-journal/") and key.endswith("/manifest.json")
        for service in parse_manifest(gate.storage._blobs[key][0]).services
    ]
    assert services == []


class _ReverseReplies:
    """Answer row b at once and hold row a until b's reply was sent."""

    def __init__(self) -> None:
        self._b_answered = threading.Event()
        self.done: list[str] = []
        self._lock = threading.Lock()

    @staticmethod
    def _prompt(body: dict[str, Any]) -> str:
        messages = body.get("messages", [])
        if not messages:
            return ""
        return str(messages[-1].get("content", ""))

    def __call__(self, n: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = self._prompt(body)
        if not prompt.endswith(" b"):
            assert self._b_answered.wait(timeout=10.0)
            time.sleep(0.02)
        with self._lock:
            self.done.append(prompt)
        if prompt.endswith(" b"):
            self._b_answered.set()
        return 200, {
            "choices": [
                {"message": {"role": "assistant", "content": f"reply-to:{prompt}"}}
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        }


@pytest.mark.asyncio
async def test_reversed_replies_commit_in_input_order(gate: _Gate) -> None:
    replies = _ReverseReplies()
    gate.stand_in._chat_reply = replies
    job_id, record = await _submit(gate, _four_stage_document())
    assert record.status == "completed", record.error
    outputs = _outputs(record)
    rows = json.loads(outputs["rows"]["result"][0])
    assert [row["node_id"] for row in rows] == ["a", "b"]
    assert rows[0]["replies"] == ["reply-to:ask t0 a"] * 4
    assert rows[1]["replies"] == ["reply-to:ask t0 b"] * 4
    assert len(replies.done) == 8
    assert all(
        b.endswith(" b") and a.endswith(" a")
        for b, a in zip(replies.done[::2], replies.done[1::2], strict=True)
    ), replies.done
    chat = [
        r
        for r in gate.records(job_id)
        if r.kind.value == "step_result" and "Chat0" in r.key.step_id
    ]
    assert [r.reply[0] for r in chat] == ["reply-to:ask t0 b", "reply-to:ask t0 a"]
    issues = [
        r
        for r in gate.records(job_id)
        if r.kind.value == "step_issue" and "Chat0" in r.key.step_id
    ]
    assert [r.key.position for r in issues] == [0, 1]


class _BlockingReplies:
    """Hold every chat call until released, so the job can be cancelled."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, n: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        self.entered.set()
        self.release.wait(timeout=10.0)
        return 200, {
            "choices": [{"message": {"role": "assistant", "content": f"late-{n}"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }


@pytest.mark.asyncio
async def test_cancelled_job_stops_services_and_leaves_no_result(gate: _Gate) -> None:
    replies = _BlockingReplies()
    gate.stand_in._chat_reply = replies
    job_id = await _post_job(gate, _four_stage_document())
    assert await asyncio.to_thread(replies.entered.wait, 10.0)
    await _cancel(gate, job_id)
    replies.release.set()
    tasks = list(gate.app.state.background_tasks)
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    record = await _wait_job(gate, job_id)
    assert record.status == "cancelled", record.error
    assert record.result is None
    assert gate.stand_in.stop_calls, "serve task was not stopped"
    services = gate.manifest(job_id).services
    assert {service.service.value for service in services} == {"python", "serve"}
    for service in services:
        assert service.workflow_id is not None
    records = gate.records(job_id)
    assert not any(r.kind.value == "row_commit" for r in records)


class _LateSettlementReplies:
    """Hold one prompt past its attempt deadline, then answer it late."""

    def __init__(self, held: str) -> None:
        self._held = held
        self._held_seen = threading.Event()
        self._release = threading.Event()
        self._lock = threading.Lock()
        self._attempts = 0
        self.calls: list[str] = []

    @staticmethod
    def _prompt(body: dict[str, Any]) -> str:
        messages = body.get("messages", [])
        return str(messages[-1].get("content", "")) if messages else ""

    def __call__(self, n: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = self._prompt(body)
        with self._lock:
            self.calls.append(prompt)
            if prompt == self._held:
                self._attempts += 1
                attempt = self._attempts
        if prompt == self._held and attempt == 1:
            self._held_seen.set()
            self._release.wait(timeout=10.0)
            content = f"late-{n}"
        else:
            content = f"retry-{n}"
        return 200, {
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        }

    def release(self) -> None:
        self._release.set()


async def _wait_for_condition(
    predicate: Callable[[], bool], timeout: float = 10.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached in time")


@pytest.mark.asyncio
async def test_late_reply_after_expiry_settles_once_and_charges_once(
    gate: _Gate,
) -> None:
    replies = _LateSettlementReplies("ask t0 a")
    gate.stand_in._chat_reply = replies
    job_id = await _post_job(gate, _four_stage_document())
    assert await asyncio.to_thread(replies._held_seen.wait, 10.0)

    def _row_b_stage0_settled() -> bool:
        return any(
            r.kind.value == "row_commit" and r.position == 1
            for r in gate.records(job_id)
        )

    await _wait_for_condition(_row_b_stage0_settled)
    gate.clock.advance(50.0)
    await _wait_for_condition(lambda: len(gate.stand_in.chat_requests) >= 3)
    replies.release()
    tasks = list(gate.app.state.background_tasks)
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    record = await _wait_job(gate, job_id)
    assert record.status == "completed", record.error
    rows = json.loads(_outputs(record)["rows"]["result"][0])
    assert [row["node_id"] for row in rows] == ["a", "b"]
    assert not rows[0]["reply"].startswith("late-"), rows
    # One late call settles once and is charged once: 9 calls, 9 * (2, 1).
    usage = record.progress.usage
    assert usage is not None
    assert usage.prompt_tokens == 18
    assert usage.completion_tokens == 9
    assert len(gate.stand_in.chat_requests) == 9
    records = gate.records(job_id)
    late = [r for r in records if r.kind.value == "step_result" and r.late]
    assert len(late) == 1, [r.late for r in records if r.kind.value == "step_result"]
    assert late[0].reply[0].startswith("late-"), late[0].reply
    assert late[0].key.position == 0
    assert "Chat0" in late[0].key.step_id
    chat_results = [
        r for r in records if r.kind.value == "step_result" and "Chat0" in r.key.step_id
    ]
    assert len(chat_results) == 3


class _NoUsageReplies:
    """Answer chats with text but no usage block."""

    def __call__(self, n: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, {
            "choices": [{"message": {"role": "assistant", "content": f"r{n}"}}]
        }


@pytest.mark.asyncio
async def test_missing_usage_fails_closed_without_result(gate: _Gate) -> None:
    gate.stand_in._chat_reply = _NoUsageReplies()
    job_id, record = await _submit(gate, _four_stage_document())
    assert record.status == "failed", record.error
    assert record.result is not None
    assert record.result.outputs == {}
    assert record.error and "usage" in record.error
    assert gate.stand_in.stop_calls
    records = gate.records(job_id)
    unknown = [
        r
        for r in records
        if r.kind.value == "step_result" and r.outcome.value == "unknown"
    ]
    assert len(unknown) == 2
    assert all(r.usage is None for r in unknown)
    assert not any(r.kind.value == "row_commit" for r in records)
    child = [
        entry
        for entry in gate.stand_in.workflow_submissions
        if "stages" in entry["workflow"]["spec"]
        and entry["workflow"]["spec"]["stages"][0]["spec"]["taskType"] == "python"
    ]
    serve = [
        entry
        for entry in gate.stand_in.workflow_submissions
        if "stages" in entry["workflow"]["spec"]
        and entry["workflow"]["spec"]["stages"][0]["spec"]["taskType"] == "serve"
    ]
    assert len(child) == 1
    assert len(serve) == 1
    assert len(gate.stand_in.chat_requests) == 2


class _ReplacementReplies:
    """Return a fresh key from the proxy on the second chat call."""

    def __init__(self, stand_in: FlowMeshStandIn) -> None:
        self._stand_in = stand_in
        self._lock = threading.Lock()
        self.calls = 0

    def __call__(self, n: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self._lock:
            self.calls += 1
            call = self.calls
        if call == 2:
            task = next(
                task
                for task in self._stand_in._tasks.values()
                if task.spec.get("taskType") == "serve"
            )
            with self._stand_in._lock:
                task.serve_key = "replacement-key"
        return 200, {
            "choices": [{"message": {"role": "assistant", "content": f"r{n}"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }


@pytest.mark.asyncio
async def test_replacement_key_fails_closed_without_refresh(gate: _Gate) -> None:
    replies = _ReplacementReplies(gate.stand_in)
    gate.stand_in._chat_reply = replies
    job_id, record = await _submit(gate, _four_stage_document())
    assert record.status == "failed", record.error
    assert record.result is not None and record.result.outputs == {}
    assert replies.calls == 2
    records = gate.records(job_id)
    unknown = [
        r
        for r in records
        if r.kind.value == "step_result" and r.outcome.value == "unknown"
    ]
    assert len(unknown) == 2
    assert any("401" in (r.error or "") for r in unknown)
    assert all(r.usage is None for r in unknown)
    assert gate.stand_in.stop_calls
    assert len(gate.stand_in.chat_requests) == 2
    # Only positions that finished before the failure may commit; no output.
    commits = [r for r in records if r.kind.value == "row_commit"]
    assert len(commits) <= 2
    assert all(r.position in {0, 1} for r in commits)
    assert not any(key.startswith("data/out/") for key in gate.storage._blobs)
    # The client never adopted the replacement key or started a new serve.
    stages = [
        entry["workflow"]["spec"]["stages"][0]["spec"]
        for entry in gate.stand_in.workflow_submissions
        if "stages" in entry["workflow"]["spec"]
    ]
    assert sum(spec["taskType"] == "serve" for spec in stages) == 1


_CRASHING_MAIN = """

def main(inputs):
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(_SOCKET_PATH)
    _send(
        conn,
        {
            "type": "hello",
            "challenge": _CHALLENGE,
            "pid": os.getpid(),
            "uid": os.getuid(),
        },
        _MAX_CONTROL,
    )
    ready = _recv(conn)
    if ready is None or ready.get("type") != "ready":
        raise _ProtocolError("worker did not accept the challenge")
    _recv(conn)
    conn.close()
    raise RuntimeError("row child crashed mid-step")
"""


@pytest.mark.asyncio
async def test_row_child_crash_fails_closed_without_replay(gate: _Gate) -> None:
    def crash_row_child(
        node_name: str, spec: dict[str, Any], _stand_in: FlowMeshStandIn
    ) -> tuple[int, Any] | None:
        if node_name.startswith("row-python-"):
            spec["code"] = spec["code"] + _CRASHING_MAIN
        return None

    gate.stand_in._python_hook = crash_row_child
    job_id, record = await _submit(gate, _four_stage_document())
    assert record.status == "failed", record.error
    assert record.result is not None and record.result.outputs == {}
    assert gate.stand_in.child_errors
    assert any("row child crashed" in err for err in gate.stand_in.child_errors)
    records = gate.records(job_id)
    assert not any(r.kind.value == "row_commit" for r in records)
    unknown = [
        r
        for r in records
        if r.kind.value == "step_result" and r.outcome.value == "unknown"
    ]
    assert len(unknown) == 1
    assert all(r.usage is None for r in unknown)
    assert not any(key.startswith("data/out/") for key in gate.storage._blobs)
    stages = [
        entry["workflow"]["spec"]["stages"][0]["spec"]
        for entry in gate.stand_in.workflow_submissions
        if "stages" in entry["workflow"]["spec"]
    ]
    assert [spec["taskType"] for spec in stages] == ["python"]
    assert len(gate.stand_in.workflow_submissions) == 2
    assert not gate.stand_in.cancel_calls
    assert gate.records(job_id)
    assert len(gate.stand_in.chat_requests) == 0
    child_task = [
        task
        for task in gate.stand_in._tasks.values()
        if task.node_name.startswith("row-python-")
    ]
    assert len(child_task) == 1
    assert child_task[0].status == "FAILED"
    assert child_task[0].error and "row child crashed" in child_task[0].error


class _HoldUntilCapped:
    """Hold chat replies open until all slots are in flight, then release."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self.entered = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.calls = 0
        self.release = threading.Event()

    def __call__(self, n: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self._condition:
            self.calls += 1
            self.entered += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            self._condition.notify_all()
        self.release.wait(timeout=10.0)
        with self._condition:
            self.in_flight -= 1
        return 200, {
            "choices": [{"message": {"role": "assistant", "content": f"r{n}"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }


def _credit_document(count: int) -> dict[str, Any]:
    return {
        "name": "credit",
        "inputs": {"Touched": _seed_rows("a"), "Topics": ["t"]},
        "functions": {
            "prompt": (
                "def prompt(rows):\n"
                "    carry, topics = rows\n"
                f"    return [f'ask {{i}}' for i in range({count})]\n"
            ),
            "row": "def row(rows):\n    return list(rows[0])\n",
            "decide": (
                "def decide(rows):\n"
                "    carry, replies = rows\n"
                "    return [{'node_id': carry[0]['node_id'], 'accepted': True,"
                " 'count': len(replies)}]\n"
            ),
        },
        "ops": [
            {
                "id": "Stage",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 2,
                "attempt_seconds": [40, 80],
                "output": "Step",
                "body": [
                    {
                        "id": "Prompt",
                        "op": "LambdaOp",
                        "inputs": ["$in", "Topics"],
                        "mode": "list",
                        "fn_name": "prompt",
                        "uses": ["prompt"],
                    },
                    {
                        "id": "Chat",
                        "op": "LLMChatOp",
                        "inputs": ["Prompt"],
                        "rowwise_template": "{p}",
                        "rowwise_columns": [{"label": "p", "node": "Prompt"}],
                        "messages": [{"role": "user", "content": "{p}"}],
                        "config": {
                            "model": SERVE_MODEL,
                            "gpu_memory_utilization": 0.5,
                        },
                    },
                    {
                        "id": "Step",
                        "op": "LambdaOp",
                        "inputs": ["$in", "Chat"],
                        "mode": "list",
                        "fn_name": "decide",
                        "uses": ["decide"],
                    },
                ],
            },
            {
                "id": "Endpoints",
                "op": "LambdaOp",
                "inputs": ["Stage"],
                "mode": "list",
                "fn_name": "row",
                "uses": ["row"],
            },
        ],
        "outputs": [{"name": "result", "ref": "Endpoints"}],
    }


@pytest.mark.asyncio
async def test_chat_credit_holds_at_128_and_issues_the_129th_after_release(
    gate: _Gate,
) -> None:
    replies = _HoldUntilCapped()
    gate.stand_in._chat_reply = replies
    document = _credit_document(129)
    job_id = await _post_job(gate, document)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        with replies._condition:
            if replies.entered >= 128:
                break
        await asyncio.sleep(0.01)
    with replies._condition:
        assert replies.entered == 128
    await asyncio.sleep(0.15)
    with replies._condition:
        assert replies.calls == 128
        assert replies.max_in_flight == 128
    replies.release.set()
    tasks = list(gate.app.state.background_tasks)
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    record = await _wait_job(gate, job_id)
    assert record.status == "completed", record.error
    outputs = _outputs(record)
    rows = json.loads(outputs["credit"]["result"][0])
    assert rows == [{"node_id": "a", "accepted": True, "count": 129}]
    assert replies.calls == 129
    assert len(gate.stand_in.chat_requests) == 129
    usage = record.progress.usage
    assert usage is not None
    assert usage.prompt_tokens == 129
    assert usage.completion_tokens == 129


class _SecondConnectProbe:
    """Try a second client on the staged socket during the first chat."""

    def __init__(self, gate: _Gate) -> None:
        self._gate = gate
        self.socket_path = gate.tmp_path / "ipc" / "current" / "bridge.sock"
        self.directory = gate.tmp_path / "ipc" / "current"
        self.error: OSError | None = None
        self.checked = False

    def __call__(self, n: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not self.checked:
            self.checked = True
            second = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            second.settimeout(0.2)
            try:
                second.connect(str(self.socket_path))
            except OSError as exc:
                self.error = exc
            else:
                second.close()
                raise AssertionError("a second client connected to the spent door")
        return 200, {
            "choices": [{"message": {"role": "assistant", "content": f"r{n}"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }


@pytest.mark.asyncio
async def test_second_connect_to_the_staged_socket_is_refused(gate: _Gate) -> None:
    probe = _SecondConnectProbe(gate)
    gate.stand_in._chat_reply = probe
    job_id, record = await _submit(gate, _four_stage_document())
    assert record.status == "completed", record.error
    assert probe.checked
    assert probe.error is not None
    assert not probe.socket_path.exists()
    assert probe.directory.is_dir()
    assert (probe.directory / ".keep").is_file()


def _two_gather_document() -> dict[str, Any]:
    functions: dict[str, str] = {
        "prepare": (
            "def prepare(rows):\n"
            "    items = rows[0]\n"
            "    return [dict(r, prepared=True) for r in items]\n"
        ),
        "between": (
            "def between(rows):\n"
            "    items, topics = rows\n"
            "    return [dict(r, between=True, topic=topics[0]) for r in items]\n"
        ),
        "deliver": (
            "def deliver(rows):\n"
            "    items = rows[0]\n"
            "    return [\n"
            "        {'node_id': r['node_id'], 'prepared': r.get('prepared'),"
            " 'between': r.get('between'), 'b1': r.get('b1'), 'b2': r.get('b2'),"
            " 'replies': r.get('replies', [])}\n"
            "        for r in items\n"
            "    ]\n"
        ),
        "g1_prompt": (
            "def g1_prompt(rows):\n"
            "    items = rows[0]\n"
            "    return [f'g1 ask {r[\"node_id\"]}' for r in items]\n"
        ),
        "g1_decide": (
            "def g1_decide(rows):\n"
            "    carry, replies = rows\n"
            "    out = []\n"
            "    for r, reply in zip(carry, replies):\n"
            "        row = dict(r)\n"
            "        row['accepted'] = True\n"
            "        row['b1'] = reply\n"
            "        row['replies'] = list(r.get('replies', [])) + [reply]\n"
            "        out.append(row)\n"
            "    return out\n"
        ),
        "g2_prompt": (
            "def g2_prompt(rows):\n"
            "    items = rows[0]\n"
            "    return [f'g2 ask {r[\"node_id\"]}' for r in items]\n"
        ),
        "g2_decide": (
            "def g2_decide(rows):\n"
            "    carry, replies = rows\n"
            "    out = []\n"
            "    for r, reply in zip(carry, replies):\n"
            "        row = dict(r)\n"
            "        row['accepted'] = True\n"
            "        row['b2'] = reply\n"
            "        row['replies'] = list(r.get('replies', [])) + [reply]\n"
            "        out.append(row)\n"
            "    return out\n"
        ),
    }

    def _body(prefix: str, stage: str) -> list[dict[str, Any]]:
        return [
            {
                "id": f"Prompt{stage}",
                "op": "LambdaOp",
                "inputs": ["$in"],
                "mode": "list",
                "fn_name": f"{prefix}_prompt",
                "uses": [f"{prefix}_prompt"],
            },
            {
                "id": f"Chat{stage}",
                "op": "LLMChatOp",
                "inputs": [f"Prompt{stage}"],
                "rowwise_template": "{p}",
                "rowwise_columns": [{"label": "p", "node": f"Prompt{stage}"}],
                "messages": [{"role": "user", "content": "{p}"}],
                "config": {"model": SERVE_MODEL, "gpu_memory_utilization": 0.5},
            },
            {
                "id": f"Step{stage}",
                "op": "LambdaOp",
                "inputs": ["$in", f"Chat{stage}"],
                "mode": "list",
                "fn_name": f"{prefix}_decide",
                "uses": [f"{prefix}_decide"],
            },
        ]

    ops: list[dict[str, Any]] = [
        {
            "id": "Prepare",
            "op": "LambdaOp",
            "inputs": ["Touched"],
            "mode": "list",
            "fn_name": "prepare",
            "uses": ["prepare"],
        },
        {
            "id": "First",
            "op": "RepeatOp",
            "input": "Prepare",
            "key": "node_id",
            "until": "accepted",
            "max_iter": 3,
            "attempt_seconds": [40, 80],
            "output": "Step1",
            "body": _body("g1", "1"),
        },
        {
            "id": "Between",
            "op": "LambdaOp",
            "inputs": ["First", "Topics"],
            "mode": "list",
            "fn_name": "between",
            "uses": ["between"],
        },
        {
            "id": "Second",
            "op": "RepeatOp",
            "input": "Between",
            "key": "node_id",
            "until": "accepted",
            "max_iter": 3,
            "attempt_seconds": [40, 80],
            "output": "Step2",
            "body": _body("g2", "2"),
        },
        {
            "id": "Deliver",
            "op": "LambdaOp",
            "inputs": ["Second"],
            "mode": "list",
            "fn_name": "deliver",
            "uses": ["deliver"],
        },
    ]
    return {
        "name": "two_gathers",
        "inputs": {
            "Touched": _seed_rows("a", "b"),
            "Topics": ["t0"],
        },
        "functions": functions,
        "ops": ops,
        "outputs": [{"name": "result", "ref": "Deliver"}],
    }


@pytest.mark.asyncio
async def test_two_gathers_release_the_only_cpu_before_each_competing_cut(
    one_cpu_gate: _Gate,
) -> None:
    gate = one_cpu_gate
    document = _two_gather_document()
    job_id = await _post_job(gate, document)
    deadline = time.monotonic() + 30.0
    record: JobRecord | None = None
    while time.monotonic() < deadline:
        if gate.stand_in.reservation_conflicts:
            break
        record = await gate.job_routes._load_job_record(job_id)
        if record is not None and record.status in {"completed", "failed", "cancelled"}:
            break
        await asyncio.sleep(0.02)
    assert not gate.stand_in.reservation_conflicts, gate.stand_in.reservation_conflicts
    tasks = list(gate.app.state.background_tasks)
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    record = await _wait_job(gate, job_id, timeout=30.0)
    assert record.status == "completed", record.error
    outputs = _outputs(record)
    rows = json.loads(outputs["two_gathers"]["result"][0])
    assert [row["node_id"] for row in rows] == ["a", "b"]
    assert all(row["prepared"] and row["between"] for row in rows)
    assert sorted(row["replies"][0] for row in rows) == ["r1", "r2"]
    assert sorted(row["replies"][1] for row in rows) == ["r3", "r4"]
    assert all(row["b1"] == row["replies"][0] for row in rows)
    assert all(row["b2"] == row["replies"][1] for row in rows)
    submissions = gate.stand_in.workflow_submissions
    stages = [entry for entry in submissions if "stages" in entry["workflow"]["spec"]]
    task_types = [
        e["workflow"]["spec"]["stages"][0]["spec"]["taskType"] for e in stages
    ]
    assert sorted(task_types) == ["python", "python", "serve"]
    manifest = gate.manifest(job_id)
    python_services = [s for s in manifest.services if s.service.value == "python"]
    serve_services = [s for s in manifest.services if s.service.value == "serve"]
    assert len(python_services) == 2
    assert len(serve_services) == 1
    assert len({s.submit_id for s in python_services}) == 2
    assert len({(s.workflow_id, s.task_id) for s in python_services}) == 2
    assert len({s.plan_id for s in python_services}) == 2
    assert serve_services[0].plan_id in {s.plan_id for s in python_services}
    # Each child is terminal DONE before the cut that needs its CPU is submitted.
    between_wf = next(
        e
        for e in submissions
        if "graph" in e["workflow"]["spec"]
        and any(
            "Between" in str(n.get("name"))
            for n in e["workflow"]["spec"]["graph"]["nodes"]
        )
    )
    deliver_wf = next(
        e
        for e in submissions
        if "graph" in e["workflow"]["spec"]
        and any(
            "Deliver" in str(n.get("name"))
            for n in e["workflow"]["spec"]["graph"]["nodes"]
        )
    )
    order = [e["workflow_id"] for e in submissions]
    for child, cut in zip(python_services, [between_wf, deliver_wf], strict=True):
        assert order.index(child.workflow_id) < order.index(cut["workflow_id"])
        task = gate.stand_in._tasks[child.task_id]
        assert task.status == "DONE"
        assert not task.stopped
    assert gate.stand_in.stop_calls == [serve_services[0].task_id]
    assert not gate.stand_in.cancel_calls
    # The one settle per issue and usage are intact.
    records = gate.records(job_id)
    issues = [r for r in records if r.kind.value == "step_issue"]
    results = [r for r in records if r.kind.value == "step_result"]
    commits = [r for r in records if r.kind.value == "row_commit"]
    assert len(issues) == len(results) == 12
    assert len(commits) == 4
    assert len({(r.key) for r in issues}) == len(issues)
    chat_results = [r for r in results if "Chat" in r.key.step_id]
    assert len(chat_results) == 4
    assert all(r.usage is not None for r in chat_results)
    usage = record.progress.usage
    assert usage is not None
    assert usage.prompt_tokens == sum(
        r.usage.prompt_tokens for r in chat_results if r.usage
    )
    assert usage.completion_tokens == sum(
        r.usage.completion_tokens for r in chat_results if r.usage
    )
    # A following job can acquire the same IPC root.
    second_id, second = await _submit(gate, _bypass_document())
    assert second.status == "completed", second.error
