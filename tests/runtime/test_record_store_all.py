"""Per-record store: records, reuse keys, membership and the structural phase."""

import asyncio
import atexit
import json
import logging
import posixpath
import shutil
import tempfile
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from flowmesh.models.result import (
    APIResult,
    DataRetrievalResult,
    InferenceResult,
    PythonResult,
)
from flowmesh.models.tasks import TaskStatusPage

from lumilake import envs
from lumilake_server.graphs import Graph
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime import python_step
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.record_store import (
    RecordEntry,
    key_text,
)
from lumilake_server.runtime.record_writer import (
    RecordWriter,
    lineage,
    read_entry,
    read_index,
)
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.reuse_planner import (
    ReusePlan,
    ReusePlanner,
)
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from lumilake_server.runtime.runtime_manager import (
    FlowmeshRuntimeManager,
)
from lumilake_server.utils.job_storage import ArchiveError, InMemoryJobStorage
from tests.runtime.runtime_manager.conftest import job_storage as job_storage


def w_code(fn: str, body: str) -> str:
    head = f"def {fn}(c):\n    import json\n    return ["
    return f"{head}{body} for r in map(json.loads, c[0])]\n"


def w_named(
    name: str,
    ops: list[dict[str, Any]],
    inputs: dict[str, Any],
    outputs: list[dict[str, Any]],
) -> dict[str, Any]:
    """One workflow document: its name, inputs, ops and outputs."""
    return {"name": name, "inputs": inputs, "ops": ops, "outputs": outputs}


w_LOG = logging.getLogger("test.record_store")


def w_op(op_id: str, op: str = "LambdaOp", **fields: Any) -> dict[str, Any]:
    mode = {} if op != "LambdaOp" else {"mode": "row"}
    return {"id": op_id, "op": op, **mode, **fields}


def w_keyed_op(op_id: str, source: str, fn: str, code: str) -> dict[str, Any]:
    key = {"node": source, "path": "id"}
    return w_op(op_id, inputs=[source], fn_name=fn, code=code, key=key)


w_CODE_KEYED = w_code("keyed", "{'id': r['id'], 'text': r['text'].upper()}")

w_CODE_SECOND = w_code("second", "{'id': r['id'], 'text': r['text'] + '!'}")

w_ROWS = ['{"id": "a", "text": "one"}', '{"id": "b", "text": "two"}']

w_WORKFLOW: dict[str, Any] = w_named(
    "keyed",
    [
        w_keyed_op("Mark", "Rows", "keyed", w_CODE_KEYED),
        w_keyed_op("Join", "Mark", "second", w_CODE_SECOND),
    ],
    {"Rows": list(w_ROWS)},
    [{"name": "joined", "ref": "Join"}],
)


def w_payload(inputs: dict[str, list[str]] | None = None) -> dict[str, Any]:
    workflow = yaml.safe_load(yaml.safe_dump(w_WORKFLOW))
    return workflow if inputs is None else {**workflow, "inputs": inputs}


def w_runtime_graph(
    payload: dict[str, Any], node_prefix: str | None = None, *, store: bool = True
) -> Any:
    spec = next(iter(parse_yaml_payload(payload).values()))
    compiled = Graph.from_entries(spec).compile(**spec.inputs)
    return RuntimeGraphBuilder().build(
        compiled, node_prefix=node_prefix, store_records=store
    )


def w_node_id(graph: Any, op_suffix: str) -> str:
    return next(i[0] for o, i in graph.dsl_to_runtime.items() if f"_{op_suffix}_" in o)


async def w_write(
    graph: Any,
    results: dict[str, Any],
    *,
    storage: InMemoryJobStorage | None = None,
    round_number: int = 0,
    job_id: str = "req-1",
    enabled: bool = True,
    raw: dict[str, Any] | None = None,
) -> tuple[InMemoryJobStorage, int]:
    """Store one batch; ``raw`` supplies an op's real response shape."""
    storage = storage or InMemoryJobStorage()
    writer = RecordWriter(storage=storage, enabled=enabled, logger=w_LOG)
    task_results = {
        f"task-{n}": {"items": [{"output": v, "value": v} for v in vs]}
        for n, vs in results.items()
    }
    task_results |= {f"task-{n}": v for n, v in (raw or {}).items()}
    written, publication = await writer.write(
        job_id=job_id,
        member_job_ids=[job_id],
        round_number=round_number,
        runtime_graph=graph,
        results=task_results,
        node_task_map={w_node_id(graph, n): f"task-{n}" for n in results},
    )
    await writer.publish(publication, job_id=job_id)
    return storage, sum(len(entries) for entries in written.values())


def w_entries(storage: InMemoryJobStorage, job_id: str = "req-1") -> list[RecordEntry]:
    index = read_index(storage, job_id)
    assert index is not None
    return [e for e in (read_entry(storage, i.digest) for i in index.entries) if e]


def w_declared_name(graph: Any, name: str) -> str:
    return graph.op_names[w_node_id(graph, name)]


def r_decisions(plan: ReusePlan) -> dict[str, tuple[str, str | None]]:
    return {d.op: (d.decision, d.reason) for d in plan.decisions}


def r_planner(storage: InMemoryJobStorage) -> ReusePlanner:
    return ReusePlanner(storage=storage, logger=r_LOG)


def r_planned(storage: InMemoryJobStorage, graph: Any, job_id="req-2", **kw: Any):
    """One plan over ``graph``, at round 0."""
    return r_planner(storage).plan(
        runtime_graph=graph, round_number=0, job_id=job_id, **kw
    )


def r_run_step(op: Any, inputs: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Run one dispatched op's generated step as its worker does, over upstreams,
    staging each upstream's items as a finished task reads them back."""
    plan = op.data_spec.plan
    blobs = [python_step.runtime_blob(), *python_step.literal_blobs(plan).values()]
    spec = python_step.flowmesh_spec(
        op.node_id, op.data_spec, {b.key: b for b in blobs}
    )
    for mounted in blobs:
        relative = mounted.mount_path.removeprefix(r_BLOBS_ROOT).lstrip("/")
        path = r_mount_root() / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(mounted.body)
    staged: dict[str, str] = {}
    for node, items in inputs.items():
        directory = Path(tempfile.mkdtemp(dir=r_mount_root()))
        (directory / "results.json").write_text(
            json.dumps({"task_id": "t", "result": {"items": items}})
        )
        staged[node] = str(directory)
    namespace: dict[str, Any] = {}
    exec(spec["code"].replace(r_BLOBS_ROOT, str(r_mount_root())), namespace)
    return namespace["main"](staged)["items"]


c_TAG = {
    "id": "Tag",
    "op": "LambdaOp",
    "inputs": ["Rows"],
    "mode": "row",
    "fn_name": "tag",
    "code": "def tag(c):\n    return {'id': c[0]['id'], 't': c[0]['t'].upper()}\n",
    "key": {"node": "Rows", "path": "id"},
}

c_CHAT = {
    "id": "Ask",
    "op": "LLMChatOp",
    "inputs": ["Tag"],
    "config": {"model": "m", "temperature": 0},
    "messages": [{"role": "user", "content": "x"}],
    "rowwise_template": "{v}",
    "rowwise_columns": [{"label": "v", "node": "Tag", "path": "items.output.t"}],
    "key": {"node": "Tag", "path": "id"},
}

c_AFTER = {
    "id": "After",
    "op": "LambdaOp",
    "inputs": ["Ask"],
    "mode": "row",
    "fn_name": "after",
    "code": "def after(c):\n    return str(c[0]) + '!'\n",
}

c_ROWS = [{"id": "a", "t": "x"}, {"id": "b", "t": "y"}]

c_RETRIEVED = [
    {"table": {"df": json.dumps({n: {"0": v} for n, v in r.items()})}} for r in c_ROWS
]

c_AMENDED = [c_ROWS[0], {"id": "b", "t": "z"}]


class c_Worker:
    """A fake model worker: a python step runs by its generated task code, a model op
    answers one text per live row, naming that row's own values, so a partial
    run stores the values a full run would."""

    def __init__(self) -> None:
        self.graph: Any = None
        self.submissions: list[list[str]] = []
        self.responses: dict[str, Any] = {}
        self.typed: dict[str, Any] = {}
        self.specs: list[dict[str, Any]] = []
        self.fail_first = False
        self.fail_after: int | None = None
        """Fail the first task of the sub-run whose index reaches this count."""
        self.submissions_failed = False
        self.retrieved: list[Any] = c_RETRIEVED
        self.cancelled: list[str] = []
        self.manager: Any = None
        """The manager the last run used, so a test reads its per-request maps."""

    def submit(self, graph: Any, task_yaml: str) -> tuple[str, list[str]]:
        self.graph = graph
        spec = yaml.safe_load(task_yaml)
        self.specs.append(spec)
        nodes = [node["name"] for node in spec["spec"]["graph"]["nodes"]]
        self.submissions.append(nodes)
        if (
            self.fail_after is not None
            and not self.submissions_failed
            and len(self.submissions) > self.fail_after
        ):
            self.submissions_failed = True
        done: dict[str, list[Any]] = {}
        for node in nodes:
            op = graph.nodes[node]
            if op.task_type == "data_retrieval":
                response = {"items": self.retrieved}
            elif op.task_type == "python":
                response = c_step(op, done)
            else:
                response = c_answer(op, done)
            self.responses[f"task-{node}"] = response
            self.typed[f"task-{node}"] = c_as_result(op, response)
            done[node] = response["items"]
        return f"wf-{len(self.submissions)}", [f"task-{node}" for node in nodes]


def c_python_result(response: dict[str, Any]) -> PythonResult:
    """A python step's typed result carrying the item list its task wrote."""
    return PythonResult(exit_code=0, value={"items": response["items"]})


def c_api_result(response: dict[str, Any]) -> APIResult:
    """A hosted chat's typed result: one group item whose ``rows`` carry the same
    per-row texts the task wrote, each in its own ``json`` choice."""
    return APIResult.model_validate(
        {
            "executor": "api",
            "method": "POST",
            "url": "http://model",
            "status_code": 200,
            "items": [
                {
                    "index": item.get("index", at),
                    "rows": [
                        {
                            "index": row_at,
                            "url": "http://model",
                            "status_code": 200,
                            "json": {
                                "choices": [{"message": {"content": row["text"]}}]
                            },
                        }
                        for row_at, row in enumerate(item.get("rows", []))
                    ],
                }
                for at, item in enumerate(response["items"])
            ],
        }
    )


def c_inference_result(model: str, items: list[dict[str, Any]]) -> InferenceResult:
    """A local model's typed result: each item grew its required row fields."""
    return InferenceResult.model_validate(
        {
            "model": model,
            "items": [
                {"index": at, "prompt": "", "finish_reason": "stop", **item}
                for at, item in enumerate(items)
            ],
        }
    )


def c_as_result(op: Any, response: dict[str, Any]) -> Any:
    """One response as the typed SDK result its task type returns on the wire."""
    if op.task_type == "python":
        return c_python_result(response)
    if op.task_type == "api":
        return c_api_result(response)
    if op.task_type == "data_retrieval":
        return DataRetrievalResult.model_validate(response)
    return c_inference_result("m", response["items"])


def c_step(op: Any, done: dict[str, list[Any]]) -> dict[str, Any]:
    """One python step's result, run by its generated task code over its stages."""
    stages = [
        entry.node
        for entry in op.data_spec.plan
        if entry.kind == "stage" and entry.values is None
    ]
    missing = [stage for stage in stages if stage not in done]
    if missing:
        raise AssertionError(f"{op.node_id} dispatched without {missing}")
    return {"items": r_run_step(op, {stage: done[stage] for stage in stages})}


def c_walk(item: Any, path: str) -> Any:
    """One upstream item's value at a node path."""
    for part in path.removeprefix("value.").removeprefix("items.").split("."):
        if part and isinstance(item, dict):
            item = item.get(part, item)
    return item


def c_answer(op: Any, done: Mapping[str, list[Any]]) -> dict[str, Any]:
    """One model op's response, one text per live row of its own spec naming that
    row's values; a one-value column broadcasts over the rows."""
    spec = op.data_spec
    reads = (
        [(column.node, column.path or "output") for column in spec.columns]
        if spec.type == "dataframe"
        else [(spec.node, "output")]
    )
    width = max(len(done[node]) for node, _ in reads)
    texts = [
        f"{op.node_id}:"
        + "|".join(
            str(c_walk(done[node][min(at, len(done[node]) - 1)], path))
            for node, path in reads
        )
        for at in range(width)
    ]
    if op.task_type == "api":
        return {"items": [{"rows": [{"text": text} for text in texts]}]}
    if spec.type == "dataframe":
        return {"items": [{"output": text} for text in texts]}
    prompt = [{"role": "user", "content": "x"}]
    return {"items": [{"output": t, "metadata": {"prompt": prompt}} for t in texts]}


@pytest.fixture
def c_worker() -> c_Worker:
    return c_Worker()


@pytest.fixture
def c_run(
    monkeypatch: pytest.MonkeyPatch, job_storage: InMemoryJobStorage, c_worker: c_Worker
) -> Callable[..., Awaitable[dict[str, Any]]]:
    """Run one job through the runtime manager against the fake worker."""
    build = FlowmeshRuntimeManager._build_task_spec

    async def _build(self: Any, info: RequestInfo, graph: Any, schedule: Any = None):
        c_worker.graph = graph
        return await build(self, info, graph, schedule)

    async def _submit(_self: Any, task_yaml: str, _id: str) -> tuple[str, list[str]]:
        return c_worker.submit(c_worker.graph, task_yaml)

    async def _retrieve(task_id: str) -> Any:
        return c_worker.typed[task_id]

    async def _done(_self: Any, status: dict[str, str], _id: str) -> bool:
        status.update(dict.fromkeys(status, "DONE"))
        if c_worker.fail_first or c_worker.submissions_failed:
            status[next(iter(status))] = "FAILED"
        return True

    async def _statuses(_self: Any, workflow_id: str, **_: Any) -> Any:
        rows = [
            {"task_id": task, "status": "DONE", "graph_node_name": task[5:]}
            for task in c_worker.responses
        ]
        return TaskStatusPage(rows=rows, next_cursor="0")

    async def _cancel(_self: Any, workflow_id: str) -> None:
        c_worker.cancelled.append(workflow_id)

    fm = SimpleNamespace(results=SimpleNamespace(retrieve=_retrieve))
    for name, value in (
        ("_build_task_spec", _build),
        ("_submit_workflow", _submit),
        ("update_task_status", _done),
        ("fetch_workflow_task_statuses", _statuses),
        ("_abort_workflow", _cancel),
        ("fm", property(lambda _self: fm)),
    ):
        monkeypatch.setattr(FlowmeshRuntimeManager, name, value)
    monkeypatch.setattr(envs, "LUMILAKE_POLL_INTERVAL_SECONDS", 0.0)

    async def _run(
        graph: Any,
        request_id: str,
        workers: dict[str, list[str]] | None = None,
        gpu_workers: set[str] | None = None,
        reuse: bool = True,
    ) -> dict[str, Any]:
        info = RequestInfo(
            request_id=request_id,
            runtime_graphs={"g": graph},
            data_profile_graphs={},
            store_records=True,
            reuse_records=reuse,
            member_reuse={request_id: reuse},
            gpu_worker_ids=set() if gpu_workers is None else gpu_workers,
        )
        info.runtime_graph = graph
        info.batch_id = "batch-1"
        info.output_node_map = {
            node: ("g", name) for node, name in graph.output_node_map.items()
        }
        schedule = Schedule(
            worker_assignment={"w": list(graph.nodes)} if workers is None else workers
        )
        c_worker.manager = FlowmeshRuntimeManager()
        result = await c_worker.manager.process_request(
            info, schedule, list(schedule.worker_assignment)
        )
        result["store_refusals"] = [
            *result["store_refusals"],
            *await c_worker.manager.publish_records(request_id),
        ]
        result["output_node_map"] = dict(info.output_node_map)
        return result

    return _run


def c_workflow(
    ops: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    out: str,
    extra: Sequence[dict[str, str]] = (),
    **inputs: Any,
) -> Any:
    return w_runtime_graph(
        {
            "name": "cycle",
            "inputs": {"Rows": [json.dumps(row) for row in rows], **inputs},
            "ops": ops,
            "outputs": [{"name": "out", "ref": out}, *extra],
        }
    )


def c_reasons(outputs: dict[str, Any]) -> dict[str, tuple[str, str | None]]:
    return {d.op: (d.decision, d.reason) for d in outputs["reuse_decisions"]}


def c_keys(storage: InMemoryJobStorage, job_id: str) -> dict[tuple[str, Any], str]:
    """Every record one job stored, addressed by op name and record key."""
    index = read_index(storage, job_id)
    assert index is not None
    return {(entry.op, entry.record): entry.digest for entry in index.entries}


w_CODE_LIST = "def keep(c):\n    return c[0]\n"


def w_rows(text: str = "ONE") -> dict[str, list[Any]]:
    row = {"id": "a", "text": text}
    return {"Mark": [row], "Join": [{**row, "text": text + "!"}]}


w_CODE_LIST = "def keep(c):\n    return c[0]\n"


r_LOG = logging.getLogger("t")


r_BLOBS_ROOT = posixpath.dirname(python_step.TASK_RUNTIME_MOUNT)
_MOUNT: dict[str, Path] = {}


def r_mount_root() -> Path:
    """A mount root under the system temp dir for the blobs a generated step reads."""
    if "root" not in _MOUNT:
        root = Path(tempfile.mkdtemp(prefix="lumilake-step-mounts-"))
        atexit.register(shutil.rmtree, root, True)
        _MOUNT["root"] = root
    return _MOUNT["root"]


# --- The nine behaviours this PR promises ---


@pytest.mark.asyncio
async def test_an_unchanged_keyed_rerun_serves_every_record(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A keyed workflow run again unchanged answers every op from the store on every
    record, and dispatches nothing."""
    ops: list[dict[str, Any]] = [c_TAG, c_CHAT, c_AFTER]
    await c_run(c_workflow(ops, c_ROWS, "After"), "req-1")
    before = len(c_worker.submissions)
    again = await c_run(c_workflow(ops, c_ROWS, "After"), "req-2")
    assert c_reasons(again) == {
        "Tag": ("hit", None),
        "Ask": ("hit", None),
        "After": ("hit", None),
    }
    assert c_worker.submissions[before:] == []
    assert read_index(job_storage, "req-2") is not None


@pytest.mark.asyncio
async def test_one_changed_row_recomputes_only_that_row(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """One changed input row misses alone; the model runs once for it, the other row
    is served, and the merged output equals a full run's."""
    ops: list[dict[str, Any]] = [c_TAG, c_CHAT, c_AFTER]

    async def once(rows: list[dict[str, Any]], job: str, reuse: bool = True):
        return await c_run(c_workflow(ops, rows, "After"), job, reuse=reuse)

    await once(c_ROWS, "req-1")
    first = c_keys(job_storage, "req-1")
    outputs = await once(c_AMENDED, "req-2")
    assert c_reasons(outputs)["Ask"] == ("miss", "partial records")
    (ask,) = [d for d in outputs["reuse_decisions"] if d.op == "Ask"]
    assert {o.record: o.decision for o in ask.outcomes} == {"a": "hit", "b": "miss"}
    stored = c_keys(job_storage, "req-2")
    assert (
        stored["Ask", "a"] == first["Ask", "a"]
        and stored["Ask", "b"] != first["Ask", "b"]
    )
    assert (
        outputs["flat_outputs"]
        == (await once(c_AMENDED, "req-full", False))["flat_outputs"]
    )


@pytest.mark.asyncio
async def test_a_whole_op_record_is_served_whole(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    job_storage: InMemoryJobStorage,
) -> None:
    """A list-mode step over an unkeyed input is one record, holding every row, and a
    rerun serves it whole."""
    workflow = w_named(
        "whole",
        [w_op("Keep", inputs=["Rows"], fn_name="keep", mode="list", code=w_CODE_LIST)],
        {"Rows": list(w_ROWS)},
        [{"name": "kept", "ref": "Keep"}],
    )
    await c_run(w_runtime_graph(workflow), "req-1")
    assert [record for _op, record in c_keys(job_storage, "req-1")] == [None]
    plan, sent = r_planned(job_storage, w_runtime_graph(workflow))
    assert r_decisions(plan)["Keep"] == ("hit", None)
    assert sent.nodes == {}


@pytest.mark.asyncio
async def test_a_key_clash_is_refused_and_nothing_is_stored(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    job_storage: InMemoryJobStorage,
) -> None:
    """Two different records under one key at one round store nothing, and the job
    reports the refusal with its results intact."""
    clash = {**c_TAG, "code": "def tag(c):\n    return {'id': 'k1', 't': c[0]['t']}\n"}
    outputs = await c_run(
        c_workflow([clash, c_CHAT, c_AFTER], c_ROWS, "After"), "req-1"
    )
    assert outputs["flat_outputs"]
    assert {(r.op, r.record, r.round) for r in outputs["store_refusals"]} == {
        ("Tag", "k1", 0)
    }
    assert read_index(job_storage, "req-1") is None


class c_RefusingArchive(InMemoryJobStorage):
    """An archive whose record writes fail, so a store publication fails after the
    computation succeeded."""

    def save_blob(self, key: str, data: bytes, content_type: str) -> str:
        if key.startswith("records/"):
            raise ArchiveError("archive unavailable")
        return super().save_blob(key, data, content_type)


@pytest.mark.asyncio
async def test_an_archive_failure_keeps_the_computed_result(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store write that fails in the archive warns and skips the records; the
    job's own result still stands."""
    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: c_RefusingArchive(),
    )
    outputs = await c_run(
        c_workflow([c_TAG, c_CHAT, c_AFTER], c_AMENDED, "After"), "req-1"
    )
    assert outputs["flat_outputs"]


c_SPLIT = {
    "id": "Split",
    "op": "LambdaOp",
    "inputs": ["Tag"],
    "mode": "expand",
    "fn_name": "split",
    "code": "def split(c):\n    return [c[0]['t'], c[0]['t'] + 'z']\n",
}

c_ASK_SPLIT = {**c_CHAT, "inputs": ["Split"], "id": "Ask", "key": None}
c_ASK_SPLIT.pop("key")
c_ASK_SPLIT["rowwise_columns"] = [
    {"label": "v", "node": "Split", "path": "items.output"}
]


@pytest.mark.asyncio
async def test_a_partial_expand_keeps_its_child_counts(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A reusing job's expand stores each parent's child count, so the next run
    serves the whole expansion instead of dispatching it again."""
    ops: list[dict[str, Any]] = [c_TAG, c_SPLIT, c_ASK_SPLIT]
    graph = c_workflow(ops, c_ROWS, "Ask")
    await c_run(graph, "req-1")
    records = c_keys(job_storage, "req-1")
    assert any(str(record).endswith("\x1fcount") for _op, record in records)
    before = len(c_worker.submissions)
    outputs = await c_run(graph, "req-2")
    assert c_reasons(outputs)["Split"] == ("hit", None)
    split = w_node_id(graph, "Split")
    assert not [
        node for run in c_worker.submissions[before:] for node in run if node == split
    ]


@pytest.mark.asyncio
async def test_a_refusal_in_the_main_run_stores_nothing_of_the_job(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    job_storage: InMemoryJobStorage,
) -> None:
    """A clash in the main run refuses the job's whole publication: the phase's
    records and index rows are not saved either."""
    clash = {**c_TAG, "code": "def tag(c):\n    return {'id': 'k1', 't': c[0]['t']}\n"}
    outputs = await c_run(
        c_workflow([clash, c_CHAT, c_AFTER], c_ROWS, "After"), "req-1"
    )
    assert outputs["flat_outputs"]
    assert {(r.op, r.record) for r in outputs["store_refusals"]} == {("Tag", "k1")}
    assert read_index(job_storage, "req-1") is None


@pytest.mark.asyncio
async def test_a_later_failed_batch_publishes_nothing_of_the_job(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """Two batches store one job: the first succeeds, the second fails, and the
    job publishes none of the first batch's records, so nothing answers another job."""
    graph = c_workflow([c_TAG, c_CHAT, c_AFTER], c_ROWS, "After")
    before = len(c_worker.submissions)
    c_worker.fail_after = before + 2
    with pytest.raises(Exception):
        await c_run(graph, "req-1")
    c_worker.fail_after = None
    assert read_index(job_storage, "req-1") is None
    plan, _ = r_planned(job_storage, graph, job_id="req-2")
    assert plan.hits == {}


@pytest.mark.asyncio
async def test_a_failed_job_stores_nothing(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A job whose main run fails after a level ran keeps none of its deferred
    records, so a fresh plan serves nothing from it."""
    graph = c_workflow([c_TAG, c_CHAT, c_AFTER], c_AMENDED, "After")
    before = len(c_worker.submissions)
    c_worker.fail_after = before + 2
    with pytest.raises(Exception):
        await c_run(graph, "req-1")
    c_worker.fail_after = None
    assert read_index(job_storage, "req-1") is None
    plan, _ = r_planned(job_storage, graph)
    assert plan.hits == {}


def test_a_conflicting_value_refuses_the_second_jobs_records() -> None:
    """Two jobs computing different values at one signature: the first stores, the
    second's publication is refused, and the stored record keeps its value."""
    storage = InMemoryJobStorage()
    graph = w_runtime_graph(w_payload())
    mark_name = w_declared_name(graph, "Mark")
    first = {"Mark": [{"id": "a", "text": "X"}], "Join": [{"id": "a", "text": "X!"}]}
    second = {"Mark": [{"id": "a", "text": "Y"}], "Join": [{"id": "a", "text": "Y!"}]}
    asyncio.run(w_write(graph, first, storage=storage, job_id="req-1"))
    stored = {e.address.op: e for e in w_entries(storage, "req-1")}

    writer = RecordWriter(storage=storage, enabled=True, logger=w_LOG)
    _, publication = asyncio.run(
        writer.write(
            job_id="req-2",
            member_job_ids=["req-2"],
            round_number=0,
            runtime_graph=graph,
            results={
                f"task-{name}": {"items": [{"output": v, "value": v}]}
                for name, vs in second.items()
                for v in vs
            },
            node_task_map={w_node_id(graph, n): f"task-{n}" for n in second},
        )
    )
    conflicts = asyncio.run(writer.publish(publication, job_id="req-2"))
    assert [conflict.op for conflict in conflicts] == [mark_name]
    assert read_index(storage, "req-2") is None
    reread = read_entry(storage, stored[mark_name].digest)
    assert reread is not None and reread.value == stored[mark_name].value


@pytest.mark.asyncio
async def test_a_lineage_read_walks_a_stored_chain() -> None:
    """A stored record's lineage walks back through the records it read."""
    storage = InMemoryJobStorage()
    graph = w_runtime_graph(w_payload())
    await w_write(graph, w_rows(), storage=storage, job_id="req-1")
    index = read_index(storage, "req-1")
    assert index is not None
    chain = lineage(
        storage,
        index=index,
        op=w_declared_name(graph, "Join"),
        record="a",
        round_number=0,
    )
    assert [entry.address.op for entry in chain] == [
        w_declared_name(graph, "Join"),
        w_declared_name(graph, "Mark"),
    ]


@pytest.mark.asyncio
async def test_a_reusing_job_reports_its_decisions(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
) -> None:
    """A reusing job reports one decision per op, each with its records."""
    await c_run(c_workflow([c_TAG, c_CHAT, c_AFTER], c_ROWS, "After"), "req-1")
    outputs = await c_run(
        c_workflow([c_TAG, c_CHAT, c_AFTER], c_AMENDED, "After"), "req-2"
    )
    decisions = {d.op: d for d in outputs["reuse_decisions"]}
    assert set(decisions) == {"Tag", "Ask", "After"}
    assert decisions["Tag"].decision == "hit"
    assert decisions["Ask"].reason == "partial records"


def test_a_number_and_its_text_stay_two_record_keys() -> None:
    """The store names a record by its value's type as well as its text, so a number 1
    and the text "1" never share a record, while an ordinary id stays readable."""
    assert key_text(1) != key_text("1")
    assert key_text(1) == key_text(1)
    assert key_text("a") == "a"


@pytest.mark.asyncio
async def test_reuse_without_store_is_refused(
    job_storage: InMemoryJobStorage,
) -> None:
    """`reuse: true` without `store: true` is refused at submit: there is no store."""
    from lumilake_server.schemas.record import RecordFlags

    with pytest.raises(Exception, match="reuse"):
        RecordFlags(store=False, reuse=True)
