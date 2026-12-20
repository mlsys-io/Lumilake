"""Serve-route chat sink against a local stand-in FlowMesh server."""

import asyncio
import json
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest

from lumilake_server.runtime.row_serve import (
    MAX_OPEN_CHAT_CALLS,
    ChatSettings,
    ServeAccess,
    ServeChatSink,
    ServeLifecycle,
    ServeMode,
    ServeTaskHandle,
    ServeTaskSpec,
)
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepMessage,
    StepOutcome,
)

_KEY = "secret-serve-key"
_MODEL = "Qwen/Qwen3.8-27B-FP8"


class _Info:
    def __init__(self, status: str, serve: dict[str, Any] | None = None) -> None:
        self.status = status
        self.latest_update = {"serve": serve} if serve else None


class _StandInServer:
    """Local HTTP server answering its own /v1/models and chat paths."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, str], dict[str, Any]]] = []
        self.reply: Callable[[int], httpx.Response] = self._ok
        self.call_count = 0
        self.mode = "proxy"
        self.models_override: Callable[[], tuple[int, Any]] | None = None
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        import threading

        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def _read(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length) if length else b""

            def _send(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if status in (301, 302, 307, 308):
                    self.send_header("Location", "/v1/elsewhere")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                stand_in.requests.append(("GET", self.path, dict(self.headers), {}))
                if stand_in.models_override is not None:
                    status, payload = stand_in.models_override()
                    self._send(status, payload)
                    return
                if self.headers.get("Authorization") != f"Bearer {_KEY}":
                    self._send(401, {"detail": "bad key"})
                    return
                if self.path.endswith("/v1/models") or self.path.startswith(
                    "/v1/models"
                ):
                    self._send(200, {"data": [{"id": _MODEL}]})
                    return
                if self.path.startswith("/elsewhere"):
                    self._send(200, {"data": [{"id": _MODEL}]})
                    return
                self._send(404, {"detail": "no"})

            def do_POST(self) -> None:
                raw = self._read()
                body = json.loads(raw) if raw else {}
                stand_in.requests.append(("POST", self.path, dict(self.headers), body))
                stand_in.call_count += 1
                response = stand_in.reply(stand_in.call_count)
                try:
                    payload = response.json()
                except ValueError:
                    payload = {"text": response.text}
                self._send(response.status_code, payload)

        return Handler

    @staticmethod
    def _ok(n: int) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": f"reply-{n}"}}
                ],
                "usage": {"prompt_tokens": 10 + n, "completion_tokens": 3},
            },
        )

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}"

    @property
    def port(self) -> int:
        return self._server.server_port


class _StandInLifecycle(ServeLifecycle):
    """Starts nothing; serves an endpoint update for a fixed task id."""

    def __init__(
        self,
        stand_in: _StandInServer,
        *,
        mode: str = "direct",
        model: str = _MODEL,
        ready_after: int = 1,
        terminal_after: int = 1,
    ) -> None:
        self._stand_in = stand_in
        self._mode = mode
        self._model = model
        self._ready_after = ready_after
        self._terminal_after = terminal_after
        self.retrieves = 0
        self.stopped = False
        self.started_nodes: list[str] = []

    async def start(self, node_name: str) -> ServeTaskHandle:
        self.started_nodes.append(node_name)
        return ServeTaskHandle(workflow_id="wf-1", task_id="tsk-1")

    async def retrieve(self, task_id: str) -> _Info:
        self.retrieves += 1
        if self._terminal_after and self.stopped:
            return _Info("DONE")
        if self.stopped:
            return _Info("CANCELLING")
        if self.retrieves < self._ready_after:
            return _Info("PENDING")
        return _Info(
            "DISPATCHED",
            {
                "mode": self._mode,
                "host": "127.0.0.1",
                "port": self._stand_in.port,
                "api_key": _KEY,
                "model": self._model,
            },
        )

    async def stop(self, task_id: str) -> None:
        self.stopped = True


def _key(position: int, step_id: str = "chat") -> StepKey:
    return StepKey(
        generation=1,
        repeat_id="rep",
        position=position,
        attempt=0,
        iteration=0,
        step_id=step_id,
        occurrence=position,
    )


def _step(position: int, seed: int | None = None, step_id: str = "chat") -> ChatStep:
    return ChatStep(
        key=_key(position, step_id),
        messages=(StepMessage(role="user", content=f"prompt-{position}"),),
        seed=seed,
    )


def _settings() -> dict[str, ChatSettings]:
    return {
        "chat": ChatSettings(
            model=_MODEL,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            chat_template_kwargs={"enable_thinking": False},
        )
    }


@pytest.fixture
def stand_in() -> Iterator[_StandInServer]:
    server = _StandInServer()
    yield server
    server._server.shutdown()
    server._server.server_close()


def _sink(
    stand_in: _StandInServer,
    lifecycle: ServeLifecycle | None = None,
    access: ServeAccess | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> ServeChatSink:
    return ServeChatSink(
        lifecycle=lifecycle or _StandInLifecycle(stand_in),
        access=access or ServeAccess(ServeMode.DIRECT),
        settings=_settings(),
        poll_interval=0.005,
        stop_timeout=2.0,
        http_client=http_client,
    )


@pytest.mark.asyncio
async def test_submit_one_chat_and_map_result(stand_in: _StandInServer) -> None:
    sink = _sink(stand_in)
    sink.submit(_step(1, seed=7))
    result = await sink.next_result()
    assert result.outcome is StepOutcome.SUCCEEDED
    assert result.value == ["reply-1"]
    assert result.usage is not None
    assert result.usage.prompt_tokens == 11
    assert result.usage.completion_tokens == 3
    assert result.error is None
    post = [r for r in stand_in.requests if r[0] == "POST"]
    assert len(post) == 1
    path, headers, body = post[0][1], post[0][2], post[0][3]
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == f"Bearer {_KEY}"
    assert body["model"] == _MODEL
    assert body["stream"] is False
    assert body["temperature"] == 1.0
    assert body["top_p"] == 0.95
    assert body["top_k"] == 20
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"] == [{"role": "user", "content": "prompt-1"}]
    assert body["seed"] == 7
    await sink.close()


@pytest.mark.asyncio
async def test_seed_passed_unchanged_and_absent_when_none(
    stand_in: _StandInServer,
) -> None:
    sink = _sink(stand_in)
    sink.submit(_step(1, seed=123456789))
    sink.submit(_step(2, seed=None))
    results = [await sink.next_result(), await sink.next_result()]
    assert {r.key.position for r in results} == {1, 2}
    bodies = {
        r[3]["messages"][0]["content"]: r[3]
        for r in stand_in.requests
        if r[0] == "POST"
    }
    assert bodies["prompt-1"]["seed"] == 123456789
    assert "seed" not in bodies["prompt-2"]
    await sink.close()


@pytest.mark.asyncio
async def test_proxy_mode_waits_for_ready_and_model_check(
    stand_in: _StandInServer,
) -> None:
    lifecycle = _StandInLifecycle(stand_in, mode="proxy", ready_after=2)
    access = ServeAccess(ServeMode.PROXY, server_url=stand_in.base)
    sink = ServeChatSink(
        lifecycle=lifecycle,
        access=access,
        settings=_settings(),
        poll_interval=0.002,
        stop_timeout=2.0,
    )
    sink.submit(_step(1))
    result = await sink.next_result()
    assert result.outcome is StepOutcome.SUCCEEDED, result.error
    assert stand_in.requests[0][0] == "GET"
    assert stand_in.requests[0][1] == "/api/v1/serve/tasks/tsk-1/v1/models"
    assert lifecycle.retrieves >= 2
    await sink.close()
    assert lifecycle.stopped is True


@pytest.mark.asyncio
async def test_mode_mismatch_fails_before_any_post(stand_in: _StandInServer) -> None:
    lifecycle = _StandInLifecycle(stand_in, mode="forward")
    sink = ServeChatSink(
        lifecycle=lifecycle,
        access=ServeAccess(ServeMode.PROXY, server_url=stand_in.base),
        settings=_settings(),
        poll_interval=0.002,
        stop_timeout=2.0,
    )
    sink.submit(_step(1))
    result = await sink.next_result()
    assert result.outcome is StepOutcome.FAILED
    assert result.error is not None and "not proxy" in result.error
    assert not [r for r in stand_in.requests if r[0] == "POST"]
    await sink.close()


@pytest.mark.asyncio
async def test_wrong_model_fails_before_any_post(stand_in: _StandInServer) -> None:
    lifecycle = _StandInLifecycle(stand_in, model="other-model")
    sink = ServeChatSink(
        lifecycle=lifecycle,
        access=ServeAccess(ServeMode.DIRECT),
        settings=_settings(),
        poll_interval=0.002,
        stop_timeout=2.0,
    )
    sink.submit(_step(1))
    result = await sink.next_result()
    assert result.outcome is StepOutcome.FAILED
    assert result.error is not None and "publishes model" in result.error
    assert stand_in.requests == []
    await sink.close()


@pytest.mark.asyncio
async def test_model_check_401_fails(stand_in: _StandInServer) -> None:
    stand_in.models_override = lambda: (401, {"detail": "bad key"})
    sink = _sink(stand_in)
    sink.submit(_step(1))
    result = await sink.next_result()
    assert result.outcome is StepOutcome.FAILED
    assert result.error == "model check returned 401"
    await sink.close()


@pytest.mark.asyncio
async def test_cap_refuses_129th_open_call(stand_in: _StandInServer) -> None:
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def slow_reply(n: int) -> httpx.Response:
        if n == 1:
            entered.set()
            await gate.wait()
        return _StandInServer._ok(n)

    stand_in.reply = lambda n: httpx.Response(200, json={"choices": [], "usage": {}})
    lifecycle = _StandInLifecycle(stand_in)
    sink = _sink(stand_in, lifecycle)
    for position in range(MAX_OPEN_CHAT_CALLS):
        sink.submit(_step(position))
    assert sink.open_calls == MAX_OPEN_CHAT_CALLS
    with pytest.raises(RuntimeError, match="129"):
        sink.submit(_step(MAX_OPEN_CHAT_CALLS))
    results = [await sink.next_result() for _ in range(MAX_OPEN_CHAT_CALLS)]
    assert len(results) == MAX_OPEN_CHAT_CALLS
    assert sink.open_calls == 0
    await sink.close()


@pytest.mark.asyncio
async def test_error_and_malformed_responses_map_outcomes(
    stand_in: _StandInServer,
) -> None:
    responses = [
        httpx.Response(400, json={"detail": "bad request"}),
        httpx.Response(422, json={"detail": "unprocessable"}),
        httpx.Response(500, json={"detail": "boom"}),
        httpx.Response(502, json={"detail": "upstream"}),
        httpx.Response(409, json={"detail": "not running"}),
        httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]}),
        httpx.Response(
            200,
            json={"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        ),
        httpx.Response(200, json={"text": "not json"}),
        httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": None}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        ),
    ]
    counter = {"n": 0}

    def reply(n: int) -> httpx.Response:
        item = responses[counter["n"]]
        counter["n"] += 1
        return item

    sink = _sink(stand_in)
    by_pos: dict[int, Any] = {}
    for position in range(len(responses)):
        stand_in.reply = reply
        sink.submit(_step(position))
        result = await sink.next_result()
        by_pos[result.key.position] = result
    assert by_pos[0].outcome is StepOutcome.FAILED
    assert by_pos[1].outcome is StepOutcome.FAILED
    assert by_pos[2].outcome is StepOutcome.UNKNOWN
    assert by_pos[3].outcome is StepOutcome.UNKNOWN
    assert by_pos[4].outcome is StepOutcome.UNKNOWN
    assert by_pos[5].outcome is StepOutcome.UNKNOWN
    assert by_pos[5].usage is None
    assert by_pos[6].outcome is StepOutcome.FAILED
    assert by_pos[6].usage is not None
    assert by_pos[7].outcome is StepOutcome.UNKNOWN
    assert by_pos[8].outcome is StepOutcome.FAILED
    assert by_pos[8].usage is not None
    assert by_pos[8].usage.prompt_tokens == 5
    await sink.close()


@pytest.mark.asyncio
async def test_redirect_is_not_followed(stand_in: _StandInServer) -> None:
    stand_in.reply = lambda n: httpx.Response(307, headers={"Location": "/v1/moved"})
    sink = _sink(stand_in)
    sink.submit(_step(1))
    result = await sink.next_result()
    assert result.outcome is StepOutcome.UNKNOWN
    assert result.error == "chat request returned 307"
    posts = [r for r in stand_in.requests if r[0] == "POST"]
    assert len(posts) == 1
    assert posts[0][1] == "/v1/chat/completions"
    await sink.close()


@pytest.mark.asyncio
async def test_transport_error_is_unknown_without_retry(
    stand_in: _StandInServer,
) -> None:
    def reply(n: int) -> httpx.Response:
        raise httpx.ReadError("broken connection")

    stand_in.reply = reply

    class _DownLifecycle(_StandInLifecycle):
        async def retrieve(self, task_id: str) -> _Info:
            info = await super().retrieve(task_id)
            return info

    sink = _sink(stand_in)
    sink.submit(_step(1))
    result = await sink.next_result()
    assert result.outcome is StepOutcome.UNKNOWN
    assert result.error is not None and result.error.startswith("chat request failed:")
    assert stand_in.call_count == 1
    await sink.close()


@pytest.mark.asyncio
async def test_cancel_before_dispatch_is_failed_and_still_one_result(
    stand_in: _StandInServer,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    class _BlockedLifecycle(_StandInLifecycle):
        async def retrieve(self, task_id: str) -> _Info:
            entered.set()
            await release.wait()
            return await super().retrieve(task_id)

    lifecycle = _BlockedLifecycle(stand_in)
    sink = _sink(stand_in, lifecycle)
    sink.submit(_step(1))
    await entered.wait()
    sink.cancel(_key(1))
    release.set()
    result = await sink.next_result()
    assert result.key == _key(1)
    assert result.outcome is StepOutcome.FAILED
    assert not [r for r in stand_in.requests if r[0] == "POST"]
    await sink.close()


@pytest.mark.asyncio
async def test_cancel_in_flight_keeps_call_and_yields_unknown_once(
    stand_in: _StandInServer,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    original = _StandInServer._ok

    def reply(n: int) -> httpx.Response:
        return original(n)

    stand_in.reply = reply
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: _mock_reply(request, started, release)
        ),
        follow_redirects=False,
    )
    sink = _sink(stand_in, http_client=client)
    sink.submit(_step(1))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    sink.cancel(_key(1))
    result = await asyncio.wait_for(sink.next_result(), timeout=2.0)
    assert result.outcome is StepOutcome.UNKNOWN
    assert result.usage is None
    assert result.error == "chat call cancelled while in flight"
    assert sink.open_calls == 0
    release.set()
    await sink.close()


async def _mock_reply(
    request: httpx.Request, started: asyncio.Event, release: asyncio.Event
) -> httpx.Response:
    if request.method == "GET":
        return httpx.Response(200, json={"data": [{"id": _MODEL}]})
    started.set()
    await release.wait()
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": "late"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )


@pytest.mark.asyncio
async def test_close_refuses_while_calls_unsettled(stand_in: _StandInServer) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: _mock_reply(request, started, release)
        ),
        follow_redirects=False,
    )
    sink = _sink(stand_in, http_client=client)
    sink.submit(_step(1))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    with pytest.raises(RuntimeError, match="unsettled"):
        await sink.close()
    release.set()
    await sink.next_result()
    await sink.close()


@pytest.mark.asyncio
async def test_close_stops_and_verifies_terminal(stand_in: _StandInServer) -> None:
    lifecycle = _StandInLifecycle(stand_in, terminal_after=1)
    sink = _sink(stand_in, lifecycle)
    sink.submit(_step(1))
    await sink.next_result()
    await sink.close()
    assert lifecycle.stopped is True


@pytest.mark.asyncio
async def test_close_times_out_when_task_stays_dispatched(
    stand_in: _StandInServer,
) -> None:
    lifecycle = _StandInLifecycle(stand_in, terminal_after=0)
    sink = _sink(stand_in, lifecycle)
    sink.submit(_step(1))
    await sink.next_result()
    with pytest.raises(TimeoutError, match="did not stop"):
        await sink.close()


@pytest.mark.asyncio
async def test_close_without_submit_does_nothing(stand_in: _StandInServer) -> None:
    lifecycle = _StandInLifecycle(stand_in)
    sink = _sink(stand_in, lifecycle)
    await sink.close()
    assert lifecycle.stopped is False
    assert sink.handle is None


def test_python_step_is_rejected(stand_in: _StandInServer) -> None:
    sink = _sink(stand_in)
    with pytest.raises(TypeError):
        sink.submit(PythonStep(key=_key(1), inputs=([1],)))


@pytest.mark.asyncio
async def test_unknown_step_id_raises_keyerror(stand_in: _StandInServer) -> None:
    sink = _sink(stand_in)
    with pytest.raises(KeyError):
        sink.submit(_step(1, step_id="missing"))


@pytest.mark.asyncio
async def test_twelve_open_calls_all_settle_once(stand_in: _StandInServer) -> None:
    sink = _sink(stand_in)
    for position in range(12):
        sink.submit(_step(position))
    results = [await sink.next_result() for _ in range(12)]
    assert sorted(r.key.position for r in results) == list(range(12))
    assert all(r.outcome is StepOutcome.SUCCEEDED for r in results)
    assert sink.submitted == 12 and sink.settled == 12
    await sink.close()


def test_serve_task_spec_builds_proxy_workflow() -> None:
    spec = ServeTaskSpec(
        worker_id="wkr-gpu-1",
        model=_MODEL,
        revision="abc123",
        vllm={
            "max-num-batched-tokens": 2048,
            "prefix-match-unit": 32,
            "enable-mamba-shared-prefix-checkpoint": True,
            "default-chat-template-kwargs": {"enable_thinking": False},
            "cudagraph-metrics": False,
        },
        gpu_count=1,
        gpu_type="any",
    )
    workflow = spec.workflow("row-serve")
    hint = workflow["metadata"]["annotations"]["schedule_hint"]
    assert hint["selected_worker"] == {"selected": {"row-serve": "wkr-gpu-1"}}
    assert hint["allow_worker_fallback"] is False
    stage = workflow["spec"]["stages"][0]
    assert stage["name"] == "row-serve"
    serve_spec = stage["spec"]
    assert serve_spec["taskType"] == "serve"
    assert serve_spec["accessMode"] == "proxy"
    assert "apiKey" not in serve_spec
    assert serve_spec["resources"]["hardware"]["gpu"] == {"count": 1, "type": "any"}
    assert serve_spec["model"]["source"] == {"identifier": _MODEL, "revision": "abc123"}
    vllm = serve_spec["model"]["vllm"]
    assert vllm["max-num-batched-tokens"] == 2048
    assert vllm["prefix-match-unit"] == 32
    assert vllm["enable-mamba-shared-prefix-checkpoint"] is True
    assert vllm["cudagraph-metrics"] is False
    assert json.loads(vllm["default-chat-template-kwargs"]) == {
        "enable_thinking": False
    }


def test_proxy_and_direct_differ_only_in_access_urls() -> None:
    spec = ServeTaskSpec(worker_id="wkr-1", model=_MODEL)
    handle = ServeTaskHandle(workflow_id="wf", task_id="tsk")
    proxy_update = {"mode": "proxy", "api_key": "k", "model": _MODEL}
    direct_update = {
        "mode": "direct",
        "host": "10.0.0.5",
        "port": 32001,
        "api_key": "k",
        "model": _MODEL,
    }
    proxy = ServeAccess(ServeMode.PROXY, server_url="http://fm:8000")
    direct = ServeAccess(ServeMode.DIRECT)
    proxy_ep = proxy.resolve(handle, proxy_update)
    direct_ep = direct.resolve(handle, direct_update)
    assert (
        proxy.chat_url(proxy_ep)
        == "http://fm:8000/api/v1/serve/tasks/tsk/v1/chat/completions"
    )
    assert direct.chat_url(direct_ep) == "http://10.0.0.5:32001/v1/chat/completions"
    assert (
        proxy.models_url(handle, proxy_ep)
        == "http://fm:8000/api/v1/serve/tasks/tsk/v1/models"
    )
    assert direct.models_url(handle, direct_ep) == "http://10.0.0.5:32001/v1/models"
    assert proxy_ep.api_key == direct_ep.api_key == "k"
    with pytest.raises(ValueError, match="not proxy"):
        proxy.resolve(handle, direct_update)
    with pytest.raises(ValueError, match="not direct"):
        direct.resolve(handle, proxy_update)
    with pytest.raises(ValueError, match="no host"):
        direct.resolve(handle, {**direct_update, "host": None})
    with pytest.raises(ValueError, match="no port"):
        direct.resolve(handle, {**direct_update, "port": None})
    assert spec.workflow("n")["spec"]["stages"][0]["spec"]["accessMode"] == "proxy"
    direct_spec = ServeTaskSpec(
        worker_id="wkr-1", model=_MODEL, access_mode=ServeMode.DIRECT, port=32001
    )
    direct_spec_json = direct_spec.workflow("n")["spec"]["stages"][0]["spec"]
    assert direct_spec_json["accessMode"] == "direct"
    assert direct_spec_json["port"] == 32001


def test_chat_settings_conflict_and_body() -> None:
    with pytest.raises(ValueError, match="conflict"):
        ChatSettings(
            model=_MODEL, temperature=1.0, extra_sampling_params={"temperature": 0.5}
        )
    settings = ChatSettings(
        model=_MODEL,
        max_tokens=100,
        stop=["a"],
        extra_sampling_params={"spaces_between_special_tokens": False},
    )
    body = settings.request_body((StepMessage(role="system", content="s"),), seed=4)
    assert body == {
        "model": _MODEL,
        "stream": False,
        "max_tokens": 100,
        "stop": ["a"],
        "spaces_between_special_tokens": False,
        "messages": [{"role": "system", "content": "s"}],
        "seed": 4,
    }


@pytest.mark.asyncio
async def test_for_flowmesh_uses_sdk_lifecycle(stand_in: _StandInServer) -> None:
    from types import SimpleNamespace

    from lumilake_server.runtime.row_serve import _SdkLifecycle

    submitted: list[dict[str, Any]] = []
    stop_calls: list[str] = []

    class _FakeWorkflows:
        async def submit(self, workflow: dict[str, Any]) -> Any:
            submitted.append(workflow)
            return SimpleNamespace(
                workflow_id="wf-1",
                tasks=[SimpleNamespace(task_id="tsk-1")],
            )

    class _FakeTasks:
        stopped = False

        async def retrieve(self, task_id: str) -> Any:
            if self.stopped:
                return _Info("DONE")
            return _Info(
                "DISPATCHED",
                {
                    "mode": "direct",
                    "host": "127.0.0.1",
                    "port": stand_in.port,
                    "api_key": _KEY,
                    "model": _MODEL,
                },
            )

        async def stop(self, task_id: str) -> None:
            self.stopped = True
            stop_calls.append(task_id)

    fake_fm = SimpleNamespace(workflows=_FakeWorkflows(), tasks=_FakeTasks())
    spec = ServeTaskSpec(
        worker_id="wkr-gpu-1", model=_MODEL, access_mode=ServeMode.DIRECT
    )
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: (
                httpx.Response(200, json={"data": [{"id": _MODEL}]})
                if request.method == "GET"
                else httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "hi"}}],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                    },
                )
            )
        ),
        follow_redirects=False,
    )
    sink = ServeChatSink.for_flowmesh(
        fm=fake_fm,
        spec=spec,
        settings=_settings(),
        mode=ServeMode.DIRECT,
        direct_host="127.0.0.1",
        direct_port=stand_in.port,
        http_client=client,
        poll_interval=0.002,
        stop_timeout=2.0,
    )
    sink.submit(_step(1))
    result = await sink.next_result()
    assert result.outcome is StepOutcome.SUCCEEDED
    assert len(submitted) == 1
    workflow = submitted[0]
    assert "apiKey" not in workflow["spec"]["stages"][0]["spec"]
    assert workflow["metadata"]["annotations"]["schedule_hint"]["selected_worker"] == {
        "selected": {"row-serve": "wkr-gpu-1"}
    }
    assert sink.handle == ServeTaskHandle(workflow_id="wf-1", task_id="tsk-1")
    await sink.close()
    assert stop_calls == ["tsk-1"]
    assert isinstance(sink._lifecycle, _SdkLifecycle)


@pytest.mark.asyncio
async def test_api_key_comes_from_worker_update_and_no_replacement_adopted(
    stand_in: _StandInServer,
) -> None:
    sink = _sink(stand_in)
    assert sink.api_key is None
    sink.submit(_step(1))
    result = await sink.next_result()
    assert result.outcome is StepOutcome.SUCCEEDED
    assert sink.api_key == _KEY
    await sink.close()


@pytest.mark.asyncio
async def test_lost_or_changed_service_is_unknown(stand_in: _StandInServer) -> None:
    codes = [401, 403, 404, 409]
    counter = {"n": 0}

    def reply(n: int) -> httpx.Response:
        code = codes[counter["n"]]
        counter["n"] += 1
        return httpx.Response(code, json={"detail": "lost"})

    stand_in.reply = reply
    sink = _sink(stand_in)
    for position in range(len(codes)):
        sink.submit(_step(position))
    results = [await sink.next_result() for _ in codes]
    assert all(r.outcome is StepOutcome.UNKNOWN for r in results)
    assert all(r.usage is None for r in results)
    await sink.close()


@pytest.mark.asyncio
async def test_close_fails_when_task_ended_before_stop(
    stand_in: _StandInServer,
) -> None:
    class _EarlyExitLifecycle(_StandInLifecycle):
        async def retrieve(self, task_id: str) -> _Info:
            if self.stopped or self.retrieves > 0:
                return _Info("DONE")
            self.retrieves += 1
            return _Info(
                "DISPATCHED",
                {
                    "mode": self._mode,
                    "host": "127.0.0.1",
                    "port": self._stand_in.port,
                    "api_key": _KEY,
                    "model": self._model,
                },
            )

    lifecycle = _EarlyExitLifecycle(stand_in)
    sink = _sink(stand_in, lifecycle)
    sink.submit(_step(1))
    await sink.next_result()
    with pytest.raises(RuntimeError, match="ended before stop"):
        await sink.close()


@pytest.mark.asyncio
async def test_cancel_after_result_keeps_reply_and_usage(
    stand_in: _StandInServer,
) -> None:
    sink = _sink(stand_in)
    sink.submit(_step(1))
    result = await sink.next_result()
    sink.cancel(_key(1))
    assert result.outcome is StepOutcome.SUCCEEDED
    assert result.usage is not None
    assert result.value == ["reply-1"]
    await sink.close()
