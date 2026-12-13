"""lum.id/data job credentials at dispatch.

A submission bound to a lum.id/data job (``lumid_job``) carries a job-scoped
data token. At dispatch every data spec in the FlowMesh task (DataRetrievalOp
``data`` and s3 list-input ``lumid_cfg``) is pointed at that credential, so the
worker reads with a token limited to the job's declared sources instead of the
server's LUMID_DATA_TOKEN. Other bearer-carrying fields are left alone.
"""

import copy
from types import SimpleNamespace
from typing import Any

import pytest

from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_manager import (
    DataCredential,
    FlowmeshRuntimeManager,
    _rewrite_data_credentials,
)

_JOB = DataCredential(url="https://data.example", token="ljt_job")


def _task_spec() -> dict[str, Any]:
    return {
        "metadata": {"annotations": {}},
        "spec": {
            "graph": {
                "nodes": [
                    {
                        "name": "retrieve",
                        "spec": {
                            "taskType": "data_retrieval",
                            "data": {
                                "type": "lumid",
                                "mode": "sql",
                                "lumid_data_url": "https://lum.id/data",
                                "lumid_data_token": "server-token",
                                "template": "SELECT 1",
                            },
                        },
                    },
                    {
                        "name": "list-input",
                        "spec": {
                            "data": {
                                "type": "list",
                                "lumid_cfg": {
                                    "lumid_data_url": "https://lum.id/data",
                                    "lumid_data_token": "server-token",
                                },
                            }
                        },
                    },
                    {
                        "name": "lambda",
                        "spec": {
                            "blobs": [
                                {
                                    "url": "https://lum.id/data/blobs/runtime",
                                    "headers": {"Authorization": "Bearer server-token"},
                                }
                            ]
                        },
                    },
                ]
            }
        },
    }


def test_rewrite_points_every_data_spec_at_the_job_credential() -> None:
    spec = _task_spec()
    _rewrite_data_credentials(spec, _JOB)
    retrieve, list_input, lambda_node = spec["spec"]["graph"]["nodes"]
    assert retrieve["spec"]["data"]["lumid_data_token"] == "ljt_job"
    assert retrieve["spec"]["data"]["lumid_data_url"] == "https://data.example"
    assert retrieve["spec"]["data"]["template"] == "SELECT 1"
    assert list_input["spec"]["data"]["lumid_cfg"] == {
        "lumid_data_url": "https://data.example",
        "lumid_data_token": "ljt_job",
    }
    # Lumilake's own runtime blobs are not job data: untouched.
    assert lambda_node["spec"]["blobs"][0]["headers"]["Authorization"] == (
        "Bearer server-token"
    )


def test_rewrite_leaves_specs_without_data_tokens_unchanged() -> None:
    spec = {"spec": {"graph": {"nodes": [{"spec": {"api": {"url": "x"}}}]}}}
    before = copy.deepcopy(spec)
    _rewrite_data_credentials(spec, _JOB)
    assert spec == before


def _manager(credentials: dict[str, DataCredential]) -> Any:
    return SimpleNamespace(get_data_credential=credentials.get)


def test_resolve_uses_the_member_jobs_credential() -> None:
    spec = _task_spec()
    FlowmeshRuntimeManager._resolve_data_credentials(
        _manager({"req-1": _JOB}), {"exec-x", "req-1"}, spec
    )
    data = spec["spec"]["graph"]["nodes"][0]["spec"]["data"]
    assert data["lumid_data_token"] == "ljt_job"


def test_resolve_without_a_job_credential_keeps_the_server_token() -> None:
    spec = _task_spec()
    FlowmeshRuntimeManager._resolve_data_credentials(_manager({}), {"req-1"}, spec)
    data = spec["spec"]["graph"]["nodes"][0]["spec"]["data"]
    assert data["lumid_data_token"] == "server-token"
    assert data["lumid_data_url"] == "https://lum.id/data"


@pytest.mark.asyncio
async def test_a_sub_run_resolves_the_callers_data_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reusing job's phase and level sub-runs also point their data specs at the
    caller's job credential, not the server's LUMID_DATA_TOKEN."""
    manager = FlowmeshRuntimeManager()
    info = RequestInfo(
        request_id="exec-1",
        runtime_graphs={},
        data_profile_graphs={},
        member_request_ids={"req-1"},
    )
    info.runtime_graph = RuntimeGraph(nodes={}, node_order=[])
    info.batch_id = "batch-1"
    calls: list[set[str]] = []

    async def _build(_self: Any, _info: Any, _graph: Any, schedule: Any = None):
        return (
            {"metadata": {"annotations": {}}, "spec": {"graph": {"nodes": []}}},
            [],
            {},
        )

    async def _submit(_self: Any, _task_yaml: str, _submit_id: str):
        raise RuntimeError("stop after submit")

    monkeypatch.setattr(FlowmeshRuntimeManager, "_build_task_spec", _build)
    monkeypatch.setattr(FlowmeshRuntimeManager, "_submit_workflow", _submit)
    monkeypatch.setattr(
        FlowmeshRuntimeManager,
        "_resolve_data_credentials",
        lambda _self, members, _spec: calls.append(set(members)),
    )
    with pytest.raises(RuntimeError, match="stop after submit"):
        await manager._submit_sub_run(info, Schedule(worker_assignment={}), [], "phase")
    assert calls == [{"req-1"}]
