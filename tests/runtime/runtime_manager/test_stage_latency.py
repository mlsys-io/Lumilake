"""Stage latency: the status poll follows a completion instead of waiting out a
fixed interval, and a slow response archive does not hold up the request's
completion path.
"""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from flowmesh.models.tasks import TaskStatusPage

from lumilake import envs
from lumilake_server.graphs import Graph
from lumilake_server.ops import as_output, input_placeholder, lambda_op
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph, RuntimeGraphBuilder
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.runtime.runtime_manager.conftest import (
    api_result,
    python_result,
    serve,
)
from tests.support.lumid_envs import set_runtime_token
from tests.support.runtime_graphs import single_row_api_request

_POLL_INTERVAL = 30.0


def _fm(
    monkeypatch: pytest.MonkeyPatch,
    tasks: tuple[str, ...] = ("task-row0",),
    results: dict[str, Any] | None = None,
) -> None:
    """A FlowMesh fake: ``submit`` answers ``tasks``; ``retrieve`` answers
    ``results`` (default: an API chat reply per task)."""

    class _Workflows:
        async def submit(self, task_yaml: str) -> Any:
            return SimpleNamespace(
                tasks=[SimpleNamespace(task_id=tid) for tid in tasks],
                workflow_id="wf-1",
            )

        async def cancel(self, workflow_id: str) -> None:
            return None

    async def _retrieve(task_id: str) -> Any:
        if results is not None:
            return results[task_id]
        return api_result(
            items=[
                {
                    "index": 0,
                    "url": "https://api.example.com/v1/chat",
                    "status_code": 200,
                    "json": {"choices": [{"message": {"content": "reply"}}]},
                    "text": "reply",
                }
            ]
        )

    class _Results:
        retrieve = staticmethod(_retrieve)

    class _Fm:
        def __init__(self) -> None:
            self.workflows = _Workflows()
            self.results = _Results()

    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda self: _Fm()))


def _request(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, str]:
    set_runtime_token(monkeypatch)
    request_info, row_id = single_row_api_request()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )
    return request_info, row_id


@pytest.mark.asyncio
async def test_only_an_output_task_result_is_retrieved_inline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an output node's result is read again, so only it is retrieved on
    the poll; a hidden task's result is retrieved by its background archive.

    A hidden Lambda stage feeds an output Lambda stage. Both are marked DONE in
    the same poll, so one pass chooses inline retrieval for the output and
    background retrieval for the hidden one.
    """
    monkeypatch.setattr(envs, "LUMILAKE_POLL_INTERVAL_SECONDS", 0.05)
    manager, request_info, hidden_id, out_id = _two_lambda_request(monkeypatch)
    _fm(
        monkeypatch,
        ("task-hidden", "task-out"),
        {
            "task-out": python_result({"items": [{"output": "reply"}]}),
            "task-hidden": python_result({"items": [{"output": "hidden"}]}),
        },
    )
    serve(
        monkeypatch,
        {"task-hidden": "DONE", "task-out": "DONE"},
        {"task-hidden": hidden_id, "task-out": out_id},
    )

    retrieved_inline: list[str] = []
    original = manager._retrieve_task_result

    async def _record(request_id: str, tid: str, *, keep: bool = False) -> Any:
        retrieved_inline.append(tid)
        return await original(request_id, tid, keep=keep)

    monkeypatch.setattr(manager, "_retrieve_task_result", _record)
    never = asyncio.Event()

    async def _blocked(*args: Any, **kwargs: Any) -> None:
        await never.wait()

    monkeypatch.setattr(manager, "_save_task_response", _blocked)

    result = await manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [hidden_id, out_id]}),
        worker_ids=["worker-1"],
    )

    assert result["flat_outputs"][out_id] == ["reply"]
    # The hidden task is not retrieved on the poll; the output is (its second
    # call is aggregation reading the held result, not a new fetch).
    assert "task-hidden" not in retrieved_inline
    assert set(retrieved_inline) == {"task-out"}
    never.set()
    await asyncio.wait_for(manager.drain_archive_tasks(), timeout=2.0)
    assert sorted(set(retrieved_inline)) == ["task-hidden", "task-out"]


def _two_lambda_request(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[FlowmeshRuntimeManager, Any, str, str]:
    """A hidden Lambda stage feeding an output Lambda stage."""
    set_runtime_token(monkeypatch)
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )
    stock = input_placeholder("Stock")
    hidden = lambda_op([stock], lambda inputs: str(inputs[0]).upper())
    out = lambda_op([hidden], lambda inputs: inputs[0] + "!")
    compiled = Graph.from_ops([as_output("result", out)]).compile(Stock=["nvda"])
    runtime_graph = RuntimeGraphBuilder().build(compiled)
    (hidden_id,) = runtime_graph.dsl_to_runtime[hidden.id]
    (out_id,) = runtime_graph.dsl_to_runtime[out.id]
    request_info = RequestInfo(
        request_id="req-two-lambda",
        runtime_graphs={"g": runtime_graph},
        data_profile_graphs={},
    )
    request_info.batch_id = "batch-1"
    request_info.runtime_graph = runtime_graph
    request_info.data_profile_graph = RuntimeGraph(
        nodes={}, node_order=[], output_node_map={}
    )
    return FlowmeshRuntimeManager(), request_info, hidden_id, out_id


@pytest.mark.asyncio
async def test_the_archive_queue_waits_at_its_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the queue limit a new archive waits for one to finish, so a slow
    store cannot keep a whole run's results queued."""
    set_runtime_token(monkeypatch)
    manager = FlowmeshRuntimeManager()
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager._ARCHIVE_QUEUE_LIMIT", 2
    )
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )
    request_info, _ = single_row_api_request()
    release = asyncio.Event()

    async def _hold(*args: Any, **kwargs: Any) -> None:
        await release.wait()

    monkeypatch.setattr(manager, "_save_task_response", _hold)

    await manager._archive_task_response_in_background(
        request_info, "task-a", "node-a", python_result({"items": []})
    )
    await manager._archive_task_response_in_background(
        request_info, "task-b", "node-b", python_result({"items": []})
    )
    assert len(manager._archive_tasks) == 2

    queued = asyncio.create_task(
        manager._archive_task_response_in_background(
            request_info, "task-c", "node-c", python_result({"items": []})
        )
    )
    await asyncio.sleep(0)
    assert not queued.done()

    release.set()
    await asyncio.wait_for(queued, timeout=2.0)
    await asyncio.wait_for(manager.drain_archive_tasks(), timeout=2.0)


@pytest.mark.asyncio
async def test_slow_archive_does_not_hold_up_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A response upload far slower than the request must not delay the
    request's return; it runs in the background and lands before shutdown."""
    monkeypatch.setattr(envs, "LUMILAKE_POLL_INTERVAL_SECONDS", 0.05)
    request_info, row_id = _request(monkeypatch)
    manager = FlowmeshRuntimeManager()
    _fm(monkeypatch)
    serve(monkeypatch, {"task-row0": "DONE"}, {"task-row0": row_id})

    original = manager._save_task_response
    saved = asyncio.Event()
    never = asyncio.Event()

    async def _slow(*args: Any, **kwargs: Any) -> None:
        await never.wait()
        await original(*args, **kwargs)
        saved.set()

    monkeypatch.setattr(manager, "_save_task_response", _slow)

    result = await manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [row_id]}),
        worker_ids=["worker-1"],
    )
    assert result["flat_outputs"][row_id] == ["reply"]
    # Not blocked on the upload, which is still pending.
    assert not saved.is_set()

    never.set()
    await asyncio.wait_for(manager.drain_archive_tasks(), timeout=2.0)
    assert saved.is_set()


@pytest.mark.asyncio
async def test_a_status_change_resets_the_backed_off_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two idle polls back the wait off; the next change must reset it to the
    short wait instead of continuing to back off."""
    monkeypatch.setattr(envs, "LUMILAKE_POLL_INTERVAL_SECONDS", _POLL_INTERVAL)
    request_info, row_id = _request(monkeypatch)
    _fm(monkeypatch)
    polled = _serve_polls(
        monkeypatch,
        ["PENDING", "PENDING", "DISPATCHED", "DISPATCHED", "DONE"],
        row_id,
    )
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def _record_sleep(delay: float) -> None:
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", _record_sleep)

    await FlowmeshRuntimeManager().process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [row_id]}),
        worker_ids=["worker-1"],
    )

    # Waits after each poll: short, doubled twice on the idle polls, then reset
    # to the short wait by the change instead of doubling again.
    assert sleeps[:4] == pytest.approx([0.2, 0.4, 0.8, 0.2])
    assert len(polled) >= 5


@pytest.mark.asyncio
async def test_a_failed_background_archive_leaves_the_output_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An archive that raises is logged and dropped; the job's output stands."""
    monkeypatch.setattr(envs, "LUMILAKE_POLL_INTERVAL_SECONDS", 0.05)
    request_info, row_id = _request(monkeypatch)
    manager = FlowmeshRuntimeManager()
    _fm(monkeypatch)
    serve(monkeypatch, {"task-row0": "DONE"}, {"task-row0": row_id})

    errors: list[str] = []

    async def _fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("archive store unavailable")

    monkeypatch.setattr(manager, "_save_task_response", _fail)
    monkeypatch.setattr(
        manager.logger, "error", lambda msg, *a, **k: errors.append(msg % a)
    )

    result = await manager.process_request(
        request_info,
        Schedule(worker_assignment={"worker-1": [row_id]}),
        worker_ids=["worker-1"],
    )
    await manager.drain_archive_tasks()

    assert result["flat_outputs"][row_id] == ["reply"]
    assert any("Failed to archive" in e for e in errors)


def _serve_polls(
    monkeypatch: pytest.MonkeyPatch, statuses: list[str], row_id: str
) -> list[float]:
    """Serve task-row0 through ``statuses`` in order; return poll times."""
    served = iter(statuses)
    current = {"status": statuses[0]}
    polled: list[float] = []

    async def _list(
        self: FlowmeshRuntimeManager,
        workflow_id: str,
        fields: list[str] | None = None,
        cursor: str | None = None,
    ) -> TaskStatusPage:
        if fields is None:
            polled.append(asyncio.get_running_loop().time())
            current["status"] = next(served, statuses[-1])
        return TaskStatusPage(
            rows=[
                {
                    "task_id": "task-row0",
                    "status": current["status"],
                    "graph_node_name": row_id,
                }
            ],
            next_cursor="task-row0",
        )

    monkeypatch.setattr(FlowmeshRuntimeManager, "fetch_workflow_task_statuses", _list)
    return polled
