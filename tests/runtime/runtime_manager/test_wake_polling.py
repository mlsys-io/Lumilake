from types import SimpleNamespace
from typing import Any

import pytest
from flowmesh.exceptions import APIError
from flowmesh.models.tasks import TaskStatusPage, TaskStatusRow

from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.runtime_manager import FlowmeshRuntimeManager
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.runtime.runtime_manager.conftest import api_result, serve
from tests.support.lumid_envs import set_runtime_token
from tests.support.retry import record_sleep
from tests.support.runtime_graphs import single_row_api_request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        (["PENDING", "PENDING", "DONE"], [0.4, 0.8]),
        (["PENDING", "DISPATCHED", "PENDING", "DONE"], [0.4, 0.2, 0.2]),
    ],
)
async def test_poll_wakes_on_change_and_backs_off_when_idle(
    monkeypatch: pytest.MonkeyPatch, statuses: list[str], expected: list[float]
) -> None:
    set_runtime_token(monkeypatch)
    monkeypatch.setenv("LUMILAKE_POLL_INTERVAL_SECONDS", "5")
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: InMemoryJobStorage(),
    )
    request_info, row_id = single_row_api_request()
    reads: list[str] = []

    async def _submit(_: str) -> Any:
        return SimpleNamespace(tasks=[SimpleNamespace(task_id="t0")], workflow_id="w")

    async def _retrieve(task_id: str) -> Any:
        reads.append(task_id)
        body = {"choices": [{"message": {"content": "ok"}}]}
        return api_result(
            items=[dict(index=0, url="http://x", status_code=200, json=body)]
        )

    fake = SimpleNamespace(
        workflows=SimpleNamespace(submit=_submit, cancel=lambda _w: None),
        results=SimpleNamespace(retrieve=_retrieve),
    )
    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda _s: fake))
    pages = [
        TaskStatusPage(
            rows=[TaskStatusRow(task_id="t0", graph_node_name=row_id)],
            next_cursor="n",
        )
    ]
    pages += [
        TaskStatusPage(rows=[TaskStatusRow(task_id="t0", status=s)], next_cursor=s)
        for s in statuses
    ]
    serve(monkeypatch, {}, {"t0": row_id}, pages=pages)
    delays = record_sleep(monkeypatch)
    await FlowmeshRuntimeManager().process_request(
        request_info, Schedule(worker_assignment={"w": [row_id]}), worker_ids=["w"]
    )
    assert delays == expected
    assert reads == ["t0"]


@pytest.mark.asyncio
async def test_retrieve_result_retries_transient_then_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_runtime_token(monkeypatch)
    calls: list[str] = []
    result = api_result(items=[])

    async def _retrieve(task_id: str) -> Any:
        calls.append(task_id)
        if len(calls) == 1:
            raise APIError(
                "gateway",
                status_code=503,
                method="GET",
                url=f"http://x/results/{task_id}",
            )
        return result

    fake = SimpleNamespace(results=SimpleNamespace(retrieve=_retrieve))
    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda _s: fake))
    delays = record_sleep(monkeypatch)
    got = await FlowmeshRuntimeManager()._retrieve_result("t1")
    assert got is result
    assert calls == ["t1", "t1"]
    assert len(delays) == 1


@pytest.mark.asyncio
async def test_retrieve_result_sanitizes_api_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_runtime_token(monkeypatch)

    async def _retrieve(task_id: str) -> Any:
        raise APIError(
            "Bearer secret-token rejected",
            status_code=422,
            method="GET",
            url=f"http://x/results/{task_id}",
            body={"Authorization": "Bearer secret-token"},
        )

    fake = SimpleNamespace(results=SimpleNamespace(retrieve=_retrieve))
    monkeypatch.setattr(FlowmeshRuntimeManager, "fm", property(lambda _s: fake))
    with pytest.raises(APIError) as caught:
        await FlowmeshRuntimeManager()._retrieve_result("t1")
    assert "secret-token" not in str(caught.value)
    assert caught.value.status_code == 422
