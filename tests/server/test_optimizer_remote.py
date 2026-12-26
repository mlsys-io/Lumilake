"""Tests for RemoteOptimizer: bearer forwarding, URL-unset error, response mapping."""

import json
from typing import Any

import httpx
import pytest
import respx

from lumilake import envs as envs_mod
from lumilake_hook import (
    DataProfileCostEstimate,
    DataProfileResultRow,
    GpuDevice,
    WorkerProfile,
)
from lumilake_hook.optimizer import RemoteOptimizer as HookRemoteOptimizer
from lumilake_server.hooks.security import runtime_token_var
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.optimizer.remote import RemoteOptimizer
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from tests.support.data_specs import runtime_op
from tests.support.worker_profiles import worker_profile


def _make_graph() -> RuntimeGraph:
    op = runtime_op(
        node_id="n1",
        task_type="inference",
        backend="vllm",
        model="gpt2",
        data_spec={},
        model_spec={},
        inference_spec={},
        dependencies=(),
    )
    return RuntimeGraph(
        nodes={"n1": op},
        node_order=["n1"],
        output_node_map={"n1": "out"},
        dsl_to_runtime={},
    )


def _python_graph() -> RuntimeGraph:
    part = runtime_op(
        node_id="part",
        task_type="python",
        backend="python",
        model="",
        data_spec={
            "code": "def route_partition(i): return {}",
            "mode": "list",
            "partition": True,
        },
        model_spec={},
        inference_spec={},
    )
    role = runtime_op(
        node_id="n1",
        task_type="python",
        backend="python",
        model="",
        data_spec={
            "code": "print(1)",
            "mode": "row",
            "timeout_omitted": True,
            "plan": [
                {"kind": "stage", "node": "part", "branch": "patient"},
                {"kind": "literal", "values": [{"branch": "patient"}]},
            ],
        },
        model_spec={},
        inference_spec={},
    )
    caller = runtime_op(
        node_id="caller",
        task_type="api",
        backend="http",
        model="",
        data_spec={},
        model_spec={},
        inference_spec={},
        api_spec={
            "url": "https://example.test/v1",
            "headers": {"Authorization": "Bearer secret-token"},
        },
    )
    return RuntimeGraph(
        nodes={"part": part, "n1": role, "caller": caller},
        node_order=["part", "n1", "caller"],
    )


def test_remote_optimizer_raises_when_url_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "")
    with pytest.raises(ValueError, match="LUMILAKE_REMOTE_OPTIMIZER_URL"):
        RemoteOptimizer(optimizer_type="halo-greedy")


def test_remote_optimizer_raises_when_optimizer_type_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )
    with pytest.raises(ValueError, match="optimizer_type"):
        RemoteOptimizer(optimizer_type=None)


@respx.mock
def test_remote_optimizer_posts_schedule_and_maps_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )

    route = respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        return_value=httpx.Response(
            200,
            json={"worker_assignment": {"w1": ["n1"]}},
        )
    )

    optimizer = RemoteOptimizer(optimizer_type="halo-greedy")
    graph = _make_graph()
    schedule = optimizer.generate_schedule(
        graph,
        worker_names=["w1"],
        worker_profiles={"w1": worker_profile(devices=(GpuDevice(),))},
    )

    assert isinstance(schedule, Schedule)
    assert schedule.worker_assignment == {"w1": ["n1"]}
    assert route.called


@respx.mock
def test_remote_optimizer_posts_each_node_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )
    captured_body: dict = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(200, json={"worker_assignment": {"w1": ["n1"]}})

    respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        side_effect=_capture
    )

    graph = _python_graph()
    RemoteOptimizer(optimizer_type="halo-greedy").generate_schedule(
        graph, worker_names=["w1"], worker_profiles={"w1": WorkerProfile()}
    )

    graph_data = graph.model_dump(mode="json")
    assert graph_data["nodes"]["part"]["data_spec"]["partition"] is True
    assert graph_data["nodes"]["n1"]["data_spec"]["plan"][0]["branch"] == "patient"

    posted_part = captured_body["graph"]["nodes"]["part"]
    posted = captured_body["graph"]["nodes"]["n1"]
    assert posted_part["data_spec"] == {
        key: value
        for key, value in graph_data["nodes"]["part"]["data_spec"].items()
        if key != "partition"
    }
    dumped = graph.nodes["n1"].data_spec.model_dump(
        mode="json", exclude_none=True, exclude={"timeout_omitted", "plan"}
    )
    assert {k: v for k, v in posted["data_spec"].items() if k != "plan"} == dumped
    internal = graph.serialize()["nodes"]["n1"]["data_spec"]
    assert internal["timeout_omitted"] is True
    assert posted["data_spec"]["timeout_s"] == 600
    assert posted["data_spec"]["plan"] == [
        {"kind": "stage", "node": "part"},
        {"kind": "literal", "values": [{"branch": "patient"}]},
    ]
    assert "node_id" not in posted
    assert (
        captured_body["graph"]["nodes"]["caller"]["api_spec"]["headers"][
            "Authorization"
        ]
        == "***REDACTED***"
    )
    assert "secret-token" not in json.dumps(captured_body)


@respx.mock
def test_remote_optimizer_strips_partition_markers_from_dumped_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )
    captured_body: dict = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(200, json={"worker_assignment": {"w1": ["n1"]}})

    respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        side_effect=_capture
    )

    base = _python_graph()

    class _MarkedGraph(RuntimeGraph):
        def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            payload: dict[str, Any] = super().model_dump(*args, **kwargs)
            spec = payload["nodes"]["n1"]["data_spec"]
            spec["partition"] = True
            spec["plan"][0]["branch"] = "patient"
            return payload

    graph = _MarkedGraph(
        nodes=base.nodes, node_order=base.node_order, output_node_map={}
    )
    dumped = graph.model_dump(mode="json")["nodes"]["n1"]["data_spec"]
    assert dumped["partition"] is True
    assert dumped["plan"][0]["branch"] == "patient"

    RemoteOptimizer(optimizer_type="halo-greedy").generate_schedule(
        graph, worker_names=["w1"], worker_profiles={"w1": WorkerProfile()}
    )

    posted = captured_body["graph"]["nodes"]["n1"]["data_spec"]
    assert "partition" not in posted
    assert posted["plan"] == [
        {"kind": "stage", "node": "part"},
        {"kind": "literal", "values": [{"branch": "patient"}]},
    ]


@respx.mock
def test_remote_optimizer_posts_api_headers_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )
    captured_body: dict = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(200, json={"worker_assignment": {"w1": ["n1"]}})

    respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        side_effect=_capture
    )

    op = runtime_op(
        node_id="n1",
        task_type="api",
        backend="http",
        model="",
        data_spec={},
        model_spec={},
        inference_spec={},
        api_spec={
            "url": "https://example.test/v1",
            "headers": {"Authorization": "Bearer secret-token"},
        },
    )
    graph = RuntimeGraph(nodes={"n1": op}, node_order=["n1"])
    RemoteOptimizer(optimizer_type="halo-greedy").generate_schedule(
        graph, worker_names=["w1"], worker_profiles={"w1": WorkerProfile()}
    )

    posted = captured_body["graph"]["nodes"]["n1"]
    assert posted["api_spec"]["headers"]["Authorization"] == "***REDACTED***"
    assert "secret-token" not in json.dumps(captured_body)


@respx.mock
def test_remote_optimizer_refuses_a_gpu_python_step_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )
    route = respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        return_value=httpx.Response(200, json={"worker_assignment": {"w1": []}})
    )
    graph = RuntimeGraph(
        nodes={
            "n1": runtime_op(
                node_id="n1",
                task_type="python",
                backend="python",
                model="",
                data_spec={"code": "x", "gpu": {"count": 1}},
                model_spec={},
                inference_spec={},
            )
        },
        node_order=["n1"],
        output_node_map={},
        dsl_to_runtime={},
    )

    with pytest.raises(ValueError, match=r"GPU python step node\(s\) \['n1'\]"):
        RemoteOptimizer(optimizer_type="halo-greedy").generate_schedule(
            graph,
            worker_names=["w1"],
            worker_profiles={"w1": worker_profile(devices=(GpuDevice(),))},
        )
    assert not route.called


@respx.mock
def test_remote_optimizer_sends_constructor_optimizer_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )

    captured_body: dict = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(200, json={"worker_assignment": {"w1": ["n1"]}})

    respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        side_effect=_capture
    )

    optimizer = RemoteOptimizer(
        base_url="http://127.0.0.1:9000", optimizer_type="halo-greedy"
    )
    optimizer.generate_schedule(
        _make_graph(),
        worker_names=["w1"],
        worker_profiles={
            "w1": worker_profile(
                devices=(GpuDevice(name="H100"),), gpu_memory_fraction=0.5
            ),
            "w2": WorkerProfile(),
        },
    )

    assert captured_body.get("optimizer_type") == "halo-greedy"
    assert captured_body["worker_profiles"]["w1"] == {
        "has_gpu": True,
        "supported_task_types": [],
        "gpu": {"devices": [{"name": "H100", "memory_total_bytes": None}]},
        "gpu_memory_fraction": 0.5,
        "cpu_cores": None,
        "memory_total_bytes": None,
        "max_session_cpu_cores": None,
        "max_session_memory_bytes": None,
    }
    assert captured_body["worker_profiles"]["w2"]["has_gpu"] is False
    assert captured_body["worker_profiles"]["w2"]["gpu"] is None


@respx.mock
def test_remote_optimizer_forwards_bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )

    captured_headers: dict[str, str] = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(200, json={"worker_assignment": {"w1": ["n1"]}})

    respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        side_effect=_capture
    )

    token = runtime_token_var.set("test-bearer-xyz")
    try:
        optimizer = RemoteOptimizer(optimizer_type="halo-greedy")
        schedule = optimizer.generate_schedule(
            _make_graph(),
            worker_names=["w1"],
            worker_profiles={"w1": WorkerProfile()},
        )
    finally:
        runtime_token_var.reset(token)

    assert schedule.worker_assignment == {"w1": ["n1"]}
    assert captured_headers.get("authorization") == "Bearer test-bearer-xyz"


@respx.mock
def test_remote_optimizer_no_bearer_when_token_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )

    captured_headers: dict[str, str] = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(200, json={"worker_assignment": {}})

    respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        side_effect=_capture
    )

    token = runtime_token_var.set(None)
    try:
        optimizer = RemoteOptimizer(optimizer_type="halo-greedy")
        optimizer.generate_schedule(
            _make_graph(),
            worker_names=[],
            worker_profiles={},
        )
    finally:
        runtime_token_var.reset(token)

    assert "authorization" not in captured_headers


@respx.mock
def test_remote_optimizer_refuses_a_response_without_worker_assignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )
    respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        return_value=httpx.Response(200, json={})
    )
    optimizer = HookRemoteOptimizer(
        base_url="http://127.0.0.1:9000", optimizer_type="halo-greedy"
    )
    with pytest.raises(RuntimeError, match="worker_assignment"):
        optimizer.generate_schedule(
            _make_graph(),
            worker_names=["w1"],
            worker_profiles={"w1": WorkerProfile()},
        )


@respx.mock
def test_remote_optimizer_raises_on_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )

    respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        return_value=httpx.Response(400, json={"detail": "bad request"})
    )

    optimizer = RemoteOptimizer(optimizer_type="halo-greedy")
    with pytest.raises(httpx.HTTPStatusError):
        optimizer.generate_schedule(
            _make_graph(),
            worker_names=["w1"],
            worker_profiles={"w1": WorkerProfile()},
        )


# ── URL scheme guard ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("http://remote-optimizer.example.com", id="plain_http_remote"),
        pytest.param("http://0.0.0.0:9000", id="wildcard_bind_address"),
    ],
)
def test_remote_optimizer_rejects_unsafe_url(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    """Reject http:// on non-loopback addresses (https or loopback http only)."""
    monkeypatch.setattr(envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", url)
    with pytest.raises(ValueError, match="https://"):
        RemoteOptimizer(optimizer_type="halo-greedy")


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(
            {"env_url": "http://127.0.0.1:9000"},
            id="loopback_http",
        ),
        pytest.param(
            {"env_url": "https://remote-optimizer.example.com"},
            id="https_remote",
        ),
        pytest.param(
            {"env_url": "", "base_url": "https://custom.example.com"},
            id="base_url_kwarg_overrides_empty_env",
        ),
    ],
)
def test_remote_optimizer_accepts_valid_url(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict
) -> None:
    """Valid URLs (loopback http, https, or explicit base_url kwarg) must not raise."""
    monkeypatch.setattr(envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", kwargs["env_url"])
    constructor_kwargs: dict = {"optimizer_type": "halo-greedy"}
    if "base_url" in kwargs:
        constructor_kwargs["base_url"] = kwargs["base_url"]
    # Must not raise ValueError — the URL guard accepts this URL.
    RemoteOptimizer(**constructor_kwargs)


@respx.mock
def test_hook_remote_optimizer_posts_the_profiles_as_json() -> None:
    """The hook handle has no schedule model, so it posts the profiles itself."""
    captured_body: dict = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(200, json={"worker_assignment": {"w1": ["n1"]}})

    respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        side_effect=_capture
    )
    profile = worker_profile(devices=(GpuDevice(name="H100"),), gpu_memory_fraction=0.5)
    schedule = HookRemoteOptimizer(
        base_url="http://127.0.0.1:9000", optimizer_type="halo-greedy"
    ).generate_schedule(
        _make_graph(), worker_names=["w1"], worker_profiles={"w1": profile}
    )

    assert schedule.worker_assignment == {"w1": ["n1"]}
    assert captured_body["worker_profiles"] == {"w1": profile.model_dump(mode="json")}
    assert captured_body["worker_profiles"]["w1"]["gpu"] == {
        "devices": [{"name": "H100", "memory_total_bytes": None}]
    }


@respx.mock
def test_hook_remote_optimizer_posts_profile_rows_as_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A profiled job posts each row's JSON, not the model object."""
    monkeypatch.setattr(
        envs_mod, "LUMILAKE_REMOTE_OPTIMIZER_URL", "http://127.0.0.1:9000"
    )
    captured_body: dict = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(200, json={"worker_assignment": {"w1": ["n1"]}})

    respx.post("http://127.0.0.1:9000/api/v1/optimizer/schedule").mock(
        side_effect=_capture
    )

    row = DataProfileResultRow(
        node_id="n1",
        raw_node_id="n1",
        query_name="n1_query",
        table="public.t",
        cost_estimates=[
            DataProfileCostEstimate(
                plan_id="default", raw_cost=1.5, footprints={"t": 1}
            )
        ],
    )
    HookRemoteOptimizer(
        base_url="http://127.0.0.1:9000", optimizer_type="halo-greedy"
    ).generate_schedule(
        _make_graph(),
        worker_names=["w1"],
        worker_profiles={"w1": WorkerProfile()},
        data_profile_results={"data_profile::n1::n1_query": [row]},
    )

    assert captured_body["data_profile_results"] == {
        "data_profile::n1::n1_query": [
            {
                "node_id": "n1",
                "raw_node_id": "n1",
                "query_name": "n1_query",
                "table": "public.t",
                "cost_estimates": [
                    {
                        "plan_id": "default",
                        "description": None,
                        "raw_cost": 1.5,
                        "estimated_rows": None,
                        "estimated_files": None,
                        "total_size_bytes": None,
                        "avg_file_size_bytes": None,
                        "footprints": {"t": 1},
                        "explain_json": None,
                    }
                ],
            }
        ]
    }
