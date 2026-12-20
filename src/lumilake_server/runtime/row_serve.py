"""Serve-route chat step sink for the per-row RepeatOp controller.

One dedicated FlowMesh ``serve`` task runs in proxy mode on the planned GPU
worker. The sink submits one non-streaming chat request per :class:`ChatStep`,
keeps at most 128 calls open, never retries or redirects a POST and maps every
submitted step to exactly one :class:`StepResult`. Proxy and direct access
differ only in the :class:`ServeMode` that :class:`ServeAccess` carries.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepMessage,
    StepOutcome,
    StepResult,
    StepUsage,
)

MAX_OPEN_CHAT_CALLS = 128
_DEFAULT_TTL_SECONDS = 3600.0
_DEFAULT_READINESS_TIMEOUT_SECONDS = 600.0
_PROXY_PREFIX = "/api/v1/serve/tasks"
_CONNECT_TIMEOUT_SECONDS = 10.0


class ServeTaskStatus(StrEnum):
    """FlowMesh task statuses a serve client observes."""

    PENDING = "PENDING"
    DISPATCHED = "DISPATCHED"
    CANCELLING = "CANCELLING"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    DONE = "DONE"


TERMINAL_SERVE_STATUSES: frozenset[str] = frozenset(
    {
        ServeTaskStatus.FAILED,
        ServeTaskStatus.CANCELLED,
        ServeTaskStatus.DONE,
    }
)


class ServeMode(StrEnum):
    """How the sink reaches the serve task's vLLM server."""

    PROXY = "proxy"
    DIRECT = "direct"


class ChatSettings(BaseModel):
    """Fixed settings of one plan chat step; ``seed`` arrives per step."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    min_tokens: int | None = None
    stop: str | list[str] | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    logprobs: int | None = None
    logit_bias: dict[str, int] | None = None
    n: int | None = None
    min_p: float | None = None
    ignore_eos: bool | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    extra_sampling_params: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _extras_do_not_override_typed(self) -> Self:
        if self.extra_sampling_params is None:
            return self
        typed = set(type(self).model_fields) - {"model", "extra_sampling_params"}
        conflicts = sorted(set(self.extra_sampling_params) & typed)
        if conflicts:
            raise ValueError(
                f"extra_sampling_params conflict with typed fields: {conflicts}"
            )
        return self

    def request_body(
        self, messages: tuple[StepMessage, ...], seed: int | None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "stream": False}
        for name in type(self).model_fields:
            if name in {"model", "extra_sampling_params"}:
                continue
            value = getattr(self, name)
            if value is not None:
                body[name] = value
        if self.extra_sampling_params is not None:
            body.update(self.extra_sampling_params)
        body["messages"] = [
            {"role": message.role, "content": message.content} for message in messages
        ]
        if seed is not None:
            body["seed"] = seed
        return body


class ServeTaskSpec(BaseModel):
    """The plan facts needed to start one serve task on the planned worker."""

    model_config = ConfigDict(extra="forbid")

    worker_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    revision: str | None = None
    vllm: dict[str, Any] = Field(default_factory=dict)
    gpu_count: int = Field(default=1, ge=1)
    gpu_type: str | None = None
    access_mode: ServeMode = ServeMode.PROXY
    port: int | None = Field(default=None, ge=1, le=65535)
    ttl_seconds: float = Field(default=_DEFAULT_TTL_SECONDS, gt=0)
    readiness_timeout_seconds: float = Field(
        default=_DEFAULT_READINESS_TIMEOUT_SECONDS, gt=0
    )

    @field_validator("vllm")
    @classmethod
    def _structured_flags_are_json(cls, value: dict[str, Any]) -> dict[str, Any]:
        rendered: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(item, list | dict):
                rendered[key] = json.dumps(item)
            else:
                rendered[key] = item
        return rendered

    def workflow(self, node_name: str) -> dict[str, Any]:
        """One serve workflow pinned to the planned worker.

        No ``apiKey`` is set: the worker generates a fresh random key each
        start, so a redispatched replacement serves with a different key.
        """
        source: dict[str, Any] = {"identifier": self.model}
        if self.revision is not None:
            source["revision"] = self.revision
        gpu: dict[str, Any] = {"count": self.gpu_count}
        if self.gpu_type is not None:
            gpu["type"] = self.gpu_type
        spec: dict[str, Any] = {
            "taskType": "serve",
            "accessMode": self.access_mode.value,
            "ttlSeconds": self.ttl_seconds,
            "readinessTimeoutSeconds": self.readiness_timeout_seconds,
            "resources": {"hardware": {"gpu": gpu}},
            "model": {
                "source": source,
                "vllm": dict(self.vllm),
            },
        }
        if self.port is not None:
            spec["port"] = self.port
        return {
            "apiVersion": "flowmesh/v1",
            "kind": "Workflow",
            "metadata": {
                "name": node_name,
                "annotations": {
                    "schedule_hint": {
                        "node_execution_order": [node_name],
                        "selected_worker": {"selected": {node_name: self.worker_id}},
                        "allow_worker_fallback": False,
                    }
                },
            },
            "spec": {"stages": [{"name": node_name, "spec": spec}]},
        }


class ServeTaskHandle(BaseModel):
    """Identifiers of one started serve task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    workflow_id: str
    task_id: str


class ServeEndpoint(BaseModel):
    """Where the dedicated server answers and with which key and model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_url: str
    api_key: str
    model: str


class ServeAccess:
    """Where the serve task's endpoint is reached; only the mode differs."""

    def __init__(
        self,
        mode: ServeMode,
        *,
        server_url: str | None = None,
        host: str | None = None,
        port: int | None = None,
    ) -> None:
        if mode is ServeMode.PROXY and not server_url:
            raise ValueError("proxy access needs a FlowMesh server URL")
        self.mode = mode
        self._server_url = server_url.rstrip("/") if server_url else ""
        self._host = host
        self._port = port

    def _base_url(self, handle: ServeTaskHandle, serve_update: dict[str, Any]) -> str:
        if self.mode is ServeMode.PROXY:
            return f"{self._server_url}{_PROXY_PREFIX}/{handle.task_id}"
        host = serve_update.get("host")
        port = serve_update.get("port")
        if not isinstance(host, str) or not host:
            raise ValueError("serve update has no host")
        if not isinstance(port, int) or isinstance(port, bool):
            raise ValueError("serve update has no port")
        return f"http://{host}:{port}"

    def models_url(self, handle: ServeTaskHandle, endpoint: "ServeEndpoint") -> str:
        return f"{endpoint.base_url}/v1/models"

    def chat_url(self, endpoint: "ServeEndpoint") -> str:
        return f"{endpoint.base_url}/v1/chat/completions"

    def resolve(
        self, handle: ServeTaskHandle, serve_update: dict[str, Any]
    ) -> ServeEndpoint:
        published = serve_update.get("mode")
        if published != self.mode.value:
            raise ValueError(
                f"serve update is in mode {published!r}, not {self.mode.value}"
            )
        key = serve_update.get("api_key")
        if not isinstance(key, str) or not key:
            raise ValueError("serve update has no api_key")
        model = serve_update.get("model")
        if not isinstance(model, str) or not model:
            raise ValueError("serve update has no model")
        return ServeEndpoint(
            base_url=self._base_url(handle, serve_update),
            api_key=key,
            model=model,
        )


class ServeLifecycle:
    """FlowMesh calls the sink needs; tests supply a local stand-in."""

    async def start(self, node_name: str) -> ServeTaskHandle:
        raise NotImplementedError

    async def retrieve(self, task_id: str) -> Any:
        raise NotImplementedError

    async def stop(self, task_id: str) -> None:
        raise NotImplementedError


class _SdkLifecycle(ServeLifecycle):
    def __init__(self, fm: Any, spec: ServeTaskSpec) -> None:
        self._fm = fm
        self._spec = spec

    async def start(self, node_name: str) -> ServeTaskHandle:
        response = await self._fm.workflows.submit(self._spec.workflow(node_name))
        return ServeTaskHandle(
            workflow_id=response.workflow_id, task_id=response.tasks[0].task_id
        )

    async def retrieve(self, task_id: str) -> Any:
        return await self._fm.tasks.retrieve(task_id)

    async def stop(self, task_id: str) -> None:
        await self._fm.tasks.stop(task_id)


class _CallState(StrEnum):
    READY = "ready"
    IN_FLIGHT = "in_flight"


class _OpenCall:
    def __init__(self, key: StepKey, task: asyncio.Task[StepResult]) -> None:
        self.key = key
        self.task = task
        self.state = _CallState.READY


class ServeChatSink:
    """``StepSink`` chat side over one dedicated FlowMesh serve task."""

    def __init__(
        self,
        *,
        lifecycle: ServeLifecycle,
        access: ServeAccess,
        settings: dict[str, ChatSettings],
        node_name: str = "row-serve",
        http_client: httpx.AsyncClient | None = None,
        poll_interval: float = 0.05,
        stop_timeout: float = 120.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._lifecycle = lifecycle
        self._access = access
        self._settings = dict(settings)
        self._node_name = node_name
        self._poll_interval = poll_interval
        self._stop_timeout = stop_timeout
        self._sleep = sleep
        self._owns_client = http_client is None
        self._client = http_client or _chat_http_client()
        self._open_calls: dict[StepKey, _OpenCall] = {}
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()
        self._submitted = 0
        self._settled_count = 0
        self._closed = False
        self._handle: ServeTaskHandle | None = None
        self._endpoint: ServeEndpoint | None = None
        self._ready_task: asyncio.Task[None] | None = None
        self._ready_error: BaseException | None = None

    @classmethod
    def for_flowmesh(
        cls,
        *,
        fm: Any,
        spec: ServeTaskSpec,
        settings: dict[str, ChatSettings],
        mode: ServeMode = ServeMode.PROXY,
        server_url: str | None = None,
        direct_host: str | None = None,
        direct_port: int | None = None,
        http_client: httpx.AsyncClient | None = None,
        poll_interval: float = 0.05,
        stop_timeout: float = 120.0,
    ) -> Self:
        access = ServeAccess(
            mode,
            server_url=server_url,
            host=direct_host,
            port=direct_port,
        )
        if spec.access_mode is not access.mode:
            raise ValueError(
                f"serve task access mode {spec.access_mode.value!r} does not match"
                f" {access.mode.value!r} access"
            )
        return cls(
            lifecycle=_SdkLifecycle(fm, spec),
            access=access,
            settings=settings,
            http_client=http_client,
            poll_interval=poll_interval,
            stop_timeout=stop_timeout,
        )

    @property
    def api_key(self) -> str | None:
        """The worker-generated key of the ready endpoint, once ready."""
        if self._endpoint is None:
            return None
        return self._endpoint.api_key

    @property
    def handle(self) -> ServeTaskHandle | None:
        return self._handle

    @property
    def open_calls(self) -> int:
        return len(self._open_calls)

    @property
    def submitted(self) -> int:
        return self._submitted

    @property
    def settled(self) -> int:
        return self._settled_count

    def submit(self, step: ChatStep | PythonStep) -> None:
        if isinstance(step, PythonStep):
            raise TypeError("serve chat sink accepts only chat steps")
        if self._closed:
            raise RuntimeError("serve sink is closed")
        if step.key in self._open_calls:
            raise ValueError(f"chat step {step.key} is already open")
        if len(self._open_calls) >= MAX_OPEN_CHAT_CALLS:
            raise RuntimeError(
                f"open chat call cap reached ({MAX_OPEN_CHAT_CALLS}); refusing 129th"
            )
        settings = self._settings.get(step.key.step_id)
        if settings is None:
            raise KeyError(f"no chat settings for step {step.key.step_id!r}")
        if self._ready_task is None:
            self._ready_task = asyncio.create_task(self._bring_up())
        self._submitted += 1
        loop = asyncio.get_running_loop()
        task = loop.create_task(self._run_call(step, settings))
        call = _OpenCall(key=step.key, task=task)
        self._open_calls[step.key] = call
        task.add_done_callback(lambda done: self._settled(call, done))

    def _settled(self, call: _OpenCall, done: asyncio.Task[StepResult]) -> None:
        if self._open_calls.get(call.key) is call:
            del self._open_calls[call.key]
        self._settled_count += 1
        if done.cancelled():
            result = _cancelled_result(call)
        else:
            error = done.exception()
            if error is not None:
                result = StepResult(
                    key=call.key,
                    outcome=StepOutcome.UNKNOWN,
                    value=[],
                    usage=None,
                    error=f"chat call failed: {type(error).__name__}",
                )
            else:
                result = done.result()
        self._results.put_nowait(result)

    async def _bring_up(self) -> None:
        try:
            handle = await self._lifecycle.start(self._node_name)
            self._handle = handle
            expected_model = self._expected_model()
            while True:
                info = await self._lifecycle.retrieve(handle.task_id)
                status = str(info.status)
                if status in TERMINAL_SERVE_STATUSES:
                    self._ready_error = RuntimeError(
                        f"serve task {handle.task_id} ended before ready: {status}"
                    )
                    return
                serve_update = _serve_update(info.latest_update)
                if status == ServeTaskStatus.DISPATCHED and serve_update is not None:
                    try:
                        endpoint = self._access.resolve(handle, serve_update)
                    except ValueError as exc:
                        self._ready_error = exc
                        return
                    if endpoint.model != expected_model:
                        self._ready_error = RuntimeError(
                            f"serve task publishes model {endpoint.model!r},"
                            f" plan needs {expected_model!r}"
                        )
                        return
                    error = await self._check_model(handle, endpoint)
                    if error is not None:
                        self._ready_error = error
                        return
                    self._endpoint = endpoint
                    return
                await self._sleep(self._poll_interval)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._ready_error = RuntimeError(
                f"serve task start failed: {type(exc).__name__}: {exc}"
            )

    def _expected_model(self) -> str:
        models = {setting.model for setting in self._settings.values()}
        if len(models) != 1:
            raise ValueError("serve settings must name one model")
        return next(iter(models))

    async def _check_model(
        self, handle: ServeTaskHandle, endpoint: ServeEndpoint
    ) -> RuntimeError | None:
        try:
            response = await self._client.get(
                self._access.models_url(handle, endpoint),
                headers={"Authorization": f"Bearer {endpoint.api_key}"},
                follow_redirects=False,
            )
        except httpx.HTTPError as exc:
            return RuntimeError(f"model check failed: {type(exc).__name__}")
        if response.status_code != 200:
            return RuntimeError(f"model check returned {response.status_code}")
        try:
            payload = response.json()
        except ValueError:
            return RuntimeError("model check returned non-JSON")
        entries = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(entries, list):
            return RuntimeError("model check has no data list")
        ids = [str(entry.get("id")) for entry in entries if isinstance(entry, dict)]
        if endpoint.model not in ids:
            return RuntimeError(f"model {endpoint.model!r} not served; got {ids}")
        return None

    async def _run_call(self, step: ChatStep, settings: ChatSettings) -> StepResult:
        call = self._open_calls[step.key]
        if self._ready_task is not None:
            await asyncio.shield(self._ready_task)
        if self._ready_error is not None:
            return StepResult(
                key=step.key,
                outcome=StepOutcome.FAILED,
                value=[],
                usage=None,
                error=str(self._ready_error),
            )
        if self._handle is None or self._endpoint is None:
            return StepResult(
                key=step.key,
                outcome=StepOutcome.FAILED,
                value=[],
                usage=None,
                error="serve endpoint not ready",
            )
        body = settings.request_body(step.messages, step.seed)
        url = self._access.chat_url(self._endpoint)
        call.state = _CallState.IN_FLIGHT
        try:
            response = await self._client.post(
                url,
                json=body,
                headers={"Authorization": f"Bearer {self._endpoint.api_key}"},
                follow_redirects=False,
            )
        except httpx.HTTPError as exc:
            return StepResult(
                key=step.key,
                outcome=StepOutcome.UNKNOWN,
                value=[],
                usage=None,
                error=f"chat request failed: {type(exc).__name__}",
            )
        return _map_chat_response(step.key, response)

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        """Request an early end; the call still yields one result.

        Cancelling the call's task aborts its in-flight HTTP request so a job
        cancel never waits for the longest generation. A reply that had already
        settled before the cancel keeps its result and usage.
        """
        call = self._open_calls.get(key)
        if call is None:
            return
        call.task.cancel()

    async def close(self) -> None:
        if self._closed:
            return
        if self._submitted != self._settled_count:
            raise RuntimeError(
                f"close called with {self._submitted - self._settled_count}"
                " unsettled chat calls"
            )
        self._closed = True
        if self._ready_task is not None and not self._ready_task.done():
            self._ready_task.cancel()
            try:
                await self._ready_task
            except asyncio.CancelledError:
                pass
        if self._handle is not None:
            await self._stop_and_verify(self._handle.task_id)
        if self._owns_client:
            await self._client.aclose()

    async def _stop_and_verify(self, task_id: str) -> None:
        info = await self._lifecycle.retrieve(task_id)
        status = str(info.status)
        if status in TERMINAL_SERVE_STATUSES:
            raise RuntimeError(
                f"serve task {task_id} ended before stop was requested: {status}"
            )
        await self._lifecycle.stop(task_id)
        deadline = asyncio.get_running_loop().time() + self._stop_timeout
        while True:
            info = await self._lifecycle.retrieve(task_id)
            if str(info.status) in TERMINAL_SERVE_STATUSES:
                return
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(
                    f"serve task {task_id} did not stop within {self._stop_timeout}s"
                )
            await self._sleep(self._poll_interval)


def _cancelled_result(call: _OpenCall) -> StepResult:
    if call.state is _CallState.READY:
        return StepResult(
            key=call.key,
            outcome=StepOutcome.FAILED,
            value=[],
            usage=None,
            error="chat call cancelled before dispatch",
        )
    return StepResult(
        key=call.key,
        outcome=StepOutcome.UNKNOWN,
        value=[],
        usage=None,
        error="chat call cancelled while in flight",
    )


def _chat_http_client() -> httpx.AsyncClient:
    """A client sized for the 128-credit cap with no response read timeout.

    A late reply still settles and charges, so the read timeout is unbounded;
    the controller owns deadlines and cancel aborts an in-flight request.
    Redirects are never followed.
    """
    return httpx.AsyncClient(
        follow_redirects=False,
        timeout=httpx.Timeout(None, connect=_CONNECT_TIMEOUT_SECONDS),
        limits=httpx.Limits(
            max_connections=MAX_OPEN_CHAT_CALLS,
            max_keepalive_connections=16,
        ),
    )


def _map_chat_response(key: StepKey, response: httpx.Response) -> StepResult:
    if response.status_code != 200:
        status = response.status_code
        outcome = (
            StepOutcome.FAILED
            if 400 <= status < 500 and status not in {401, 403, 404, 408, 409}
            else StepOutcome.UNKNOWN
        )
        return StepResult(
            key=key,
            outcome=outcome,
            value=[],
            usage=None,
            error=f"chat request returned {status}",
        )
    try:
        payload = response.json()
    except ValueError:
        return StepResult(
            key=key,
            outcome=StepOutcome.UNKNOWN,
            value=[],
            usage=None,
            error="chat response is not JSON",
        )
    if not isinstance(payload, dict):
        return StepResult(
            key=key,
            outcome=StepOutcome.UNKNOWN,
            value=[],
            usage=None,
            error="chat response is not an object",
        )
    choices = payload.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return StepResult(
            key=key,
            outcome=StepOutcome.UNKNOWN,
            value=[],
            usage=None,
            error="chat response has no usage",
        )
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if (
        isinstance(prompt_tokens, bool)
        or isinstance(completion_tokens, bool)
        or not isinstance(prompt_tokens, int)
        or not isinstance(completion_tokens, int)
    ):
        return StepResult(
            key=key,
            outcome=StepOutcome.UNKNOWN,
            value=[],
            usage=None,
            error="chat response usage is incomplete",
        )
    usage_value = StepUsage(
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
    )
    if not isinstance(content, str):
        return StepResult(
            key=key,
            outcome=StepOutcome.UNKNOWN,
            value=[],
            usage=usage_value,
            error="chat response has no text content",
        )
    return StepResult(
        key=key,
        outcome=StepOutcome.SUCCEEDED,
        value=[content],
        usage=usage_value,
        error=None,
    )


def _serve_update(latest_update: Any) -> dict[str, Any] | None:
    if not isinstance(latest_update, dict):
        return None
    serve = latest_update.get("serve")
    return serve if isinstance(serve, dict) else None
