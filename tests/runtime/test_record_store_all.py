"""Per-record store: records, reuse keys, membership and the structural phase."""

import asyncio
import atexit
import json
import logging
import posixpath
import shutil
import tempfile
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from flowmesh.models.result import InferenceResult, PythonResult
from flowmesh.models.tasks import TaskStatusPage

from lumilake import envs
from lumilake_server.graphs import Graph
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime import python_step, record_writer
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.record_store import (
    EffectVersions,
    RecordAddress,
    RecordEntry,
    RecordRealization,
    RecordSource,
    digest_of,
    entry_digest,
)
from lumilake_server.runtime.record_writer import (
    Publication,
    RecordWriter,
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

w_LOG = logging.getLogger("test.record_store")


def w_op(op_id: str, op: str = "LambdaOp", **fields: Any) -> dict[str, Any]:
    mode = {} if op != "LambdaOp" else {"mode": "row"}
    return {"id": op_id, "op": op, **mode, **fields}


def w_runtime_graph(
    payload: dict[str, Any], node_prefix: str | None = None, *, store: bool = True
) -> Any:
    spec = next(iter(parse_yaml_payload(payload).values()))
    compiled = Graph.from_entries(spec).compile(**spec.inputs)
    return RuntimeGraphBuilder().build(
        compiled, node_prefix=node_prefix, store_records=store
    )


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

c_CHAT2 = {
    "id": "Again",
    "op": "LLMChatOp",
    "inputs": ["Ask"],
    "config": {"model": "m", "temperature": 0},
    "messages": [{"role": "user", "content": "x"}],
    "rowwise_template": "{v}",
    "rowwise_columns": [{"label": "v", "node": "Ask", "path": "items.output"}],
    "key": {"node": "Ask", "path": "id"},
}

c_AFTER2 = {
    "id": "Then",
    "op": "LambdaOp",
    "inputs": ["Again"],
    "mode": "row",
    "fn_name": "then",
    "code": "def then(c):\n    return str(c[0]) + '?'\n",
}

c_CHAIN: list[dict[str, Any]] = [c_TAG, c_CHAT, c_AFTER]

c_ROWS = [{"id": "a", "t": "x"}, {"id": "b", "t": "y"}]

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
        self.fail_after: int | None = None
        """Fail the first task of the sub-run whose index reaches this count."""
        self.submissions_failed = False
        self.manager: Any = None
        """The manager the last run used, so a test reads its per-request maps."""

    def submit(self, graph: Any, task_yaml: str) -> tuple[str, list[str]]:
        self.graph = graph
        spec = yaml.safe_load(task_yaml)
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
            if op.task_type == "python":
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
        if c_worker.submissions_failed:
            status[next(iter(status))] = "FAILED"
        return True

    async def _statuses(_self: Any, workflow_id: str, **_: Any) -> Any:
        rows = [
            {"task_id": task, "status": "DONE", "graph_node_name": task[5:]}
            for task in c_worker.responses
        ]
        return TaskStatusPage(rows=rows, next_cursor="0")

    fm = SimpleNamespace(results=SimpleNamespace(retrieve=_retrieve))
    for name, value in (
        ("_build_task_spec", _build),
        ("_submit_workflow", _submit),
        ("update_task_status", _done),
        ("fetch_workflow_task_statuses", _statuses),
        ("fm", property(lambda _self: fm)),
    ):
        monkeypatch.setattr(FlowmeshRuntimeManager, name, value)
    monkeypatch.setattr(envs, "LUMILAKE_POLL_INTERVAL_SECONDS", 0.0)

    async def _run(
        graph: Any,
        request_id: str,
        reuse: bool = True,
        batch: str = "batch-1",
        publish: bool = True,
        manager: FlowmeshRuntimeManager | None = None,
        members: set[str] | None = None,
    ) -> dict[str, Any]:
        info = RequestInfo(
            request_id=f"exec-{request_id}",
            runtime_graphs={"g": graph},
            data_profile_graphs={},
            member_request_ids={request_id} if members is None else members,
            store_records=True,
            reuse_records=reuse,
            member_reuse={request_id: reuse},
            member_rounds={request_id: 0},
        )
        info.runtime_graph = graph
        info.batch_id = batch
        info.output_node_map = {
            node: ("g", name) for node, name in graph.output_node_map.items()
        }
        schedule = Schedule(worker_assignment={"w": list(graph.nodes)})
        c_worker.manager = FlowmeshRuntimeManager() if manager is None else manager
        result = await c_worker.manager.process_request(
            info, schedule, list(schedule.worker_assignment)
        )
        if publish:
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


# --- The behaviours this PR promises ---


c_SPLIT = {
    "id": "Split",
    "op": "LambdaOp",
    "inputs": ["Tag"],
    "mode": "expand",
    "fn_name": "split",
    "code": "def split(c):\n    return [c[0]['t'], c[0]['t'] + 'z']\n",
}

c_ASK_SPLIT = {**c_CHAT, "inputs": ["Split"], "id": "Ask"}
c_ASK_SPLIT.pop("key")
c_ASK_SPLIT["rowwise_columns"] = [
    {"label": "v", "node": "Split", "path": "items.output"}
]

c_CLASH = {**c_TAG, "code": "def tag(c):\n    return {'id': 'k1', 't': c[0]['t']}\n"}

c_GROUP = {
    "id": "Group",
    "op": "LambdaOp",
    "inputs": ["Tag"],
    "mode": "reduce",
    "by": "g",
    "fn_name": "group",
    "code": "def group(rows):\n    return len(rows)\n",
}


def c_group_tag() -> dict[str, Any]:
    """A row tag that carries its row's group, so a reduce can group on it."""
    return {
        **c_TAG,
        "code": (
            "def tag(c):\n"
            "    return {'id': c[0]['id'], 't': c[0]['t'], 'g': c[0]['g']}\n"
        ),
    }


@pytest.mark.asyncio
async def test_an_unchanged_rerun_serves_every_record(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A keyed workflow run again unchanged answers every op from the store on every
    record; an unkeyed whole-op step is one record served whole."""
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

    # A store-only rerun recomputes each record to the same value and still
    # indexes it, so its own lineage reads them.
    await c_run(c_workflow(ops, c_ROWS, "After"), "req-3", reuse=False)
    assert read_index(job_storage, "req-3") is not None

    workflow = {
        "name": "whole",
        "inputs": {
            "Rows": ['{"id": "a", "text": "one"}', '{"id": "b", "text": "two"}']
        },
        "ops": [
            w_op("Keep", inputs=["Rows"], fn_name="keep", mode="list", code=w_CODE_LIST)
        ],
        "outputs": [{"name": "kept", "ref": "Keep"}],
    }
    await c_run(w_runtime_graph(workflow), "req-4")
    assert [record for _op, record in c_keys(job_storage, "req-4")] == [None]
    plan, sent = r_planned(job_storage, w_runtime_graph(workflow))
    assert r_decisions(plan)["Keep"] == ("hit", None)
    assert sent.nodes == {}


@pytest.mark.asyncio
async def test_one_changed_row_recomputes_only_that_row(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """One changed input row misses alone; the model runs once for it, the other row
    is served, the job reports one decision per op, and its merged output equals a
    full run's."""

    async def once(rows: list[dict[str, Any]], job: str, reuse: bool = True):
        return await c_run(c_workflow(c_CHAIN, rows, "After"), job, reuse=reuse)

    await once(c_ROWS, "req-1")
    first = c_keys(job_storage, "req-1")
    outputs = await once(c_AMENDED, "req-2")
    assert c_reasons(outputs) == {
        "Tag": ("hit", None),
        "Ask": ("miss", "partial records"),
        "After": ("miss", "partial records"),
    }
    stored = c_keys(job_storage, "req-2")
    assert stored["Ask", "a"] == first["Ask", "a"]
    assert stored["Ask", "b"] != first["Ask", "b"]
    full = await once(c_AMENDED, "req-full", False)
    assert outputs["flat_outputs"] == full["flat_outputs"]


@pytest.mark.asyncio
async def test_a_changed_parent_reruns_its_expand_and_serves_the_other_parents_rows(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A changed parent under an expand misses its children; the unchanged parent's
    children and the rows below them are served, the expand reruns whole, and its
    stored child counts serve an unchanged rerun whole."""
    amended = [c_ROWS[0], {"id": "b", "t": "y!"}]
    expand: list[dict[str, Any]] = [c_TAG, c_SPLIT, c_ASK_SPLIT, c_AFTER]

    async def once(rows: list[dict[str, Any]], job: str):
        return await c_run(c_workflow(expand, rows, "After"), job)

    await once(c_ROWS, "req-1")
    first = c_keys(job_storage, "req-1")
    outputs = await once(amended, "req-2")
    assert c_reasons(outputs) == {
        "Tag": ("hit", None),
        "Split": ("hit", None),
        "Ask": ("miss", "partial records"),
        "After": ("miss", "partial records"),
    }
    (ask,) = [d for d in outputs["reuse_decisions"] if d.op == "Ask"]
    assert (ask.reason, ask.records) == ("partial records", 2)
    stored = c_keys(job_storage, "req-2")
    assert [stored["Ask", record] for record in ("a\x1f0", "a\x1f1")] == [
        first["Ask", "a\x1f0"],
        first["Ask", "a\x1f1"],
    ]
    assert stored["Ask", "b\x1f0"] != first["Ask", "b\x1f0"]
    assert any(str(record).endswith("\x1fcount") for _op, record in first)
    before = len(c_worker.submissions)
    assert c_reasons(await once(c_ROWS, "req-3"))["Split"] == ("hit", None)
    assert c_worker.submissions[before:] == []


@pytest.mark.asyncio
async def test_a_reduce_rerun_serves_group_one_and_group_text_one_as_two_records(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A reduce groups a number 1 and the text "1" apart. Each group's record key is
    spelled the way the wrapper spells it, so a rerun answers every group from the
    store and dispatches nothing."""
    rows: list[dict[str, Any]] = [
        {"id": "a", "t": "x", "g": 1},
        {"id": "b", "t": "y", "g": 1},
        {"id": "c", "t": "z", "g": "1"},
    ]
    graph = c_workflow([c_group_tag(), c_GROUP], rows, "Group")
    await c_run(graph, "req-1")
    groups = {record for op, record in c_keys(job_storage, "req-1") if op == "Group"}
    assert groups == {"1", '"1"'}
    before = len(c_worker.submissions)
    assert c_reasons(await c_run(graph, "req-2"))["Group"] == ("hit", None)
    assert c_worker.submissions[before:] == []


@pytest.mark.asyncio
async def test_a_second_model_level_plans_from_the_first_levels_drafted_rows(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
) -> None:
    """Two model levels on one changed row: the second level plans from the rows the
    first drafted, so its own chat answers the unchanged row and recomputes one."""
    rows: list[dict[str, Any]] = [{"id": "c", "t": "p"}, {"id": "d", "t": "q"}]
    amended = [rows[0], {"id": "d", "t": "r"}]

    async def once(changed: list[dict[str, Any]], job: str):
        return await c_run(
            c_workflow([*c_CHAIN, c_CHAT2, c_AFTER2], changed, "Then"), job
        )

    await once(rows, "req-l1")
    second = await once(amended, "req-l2")
    assert c_reasons(second) == {
        "Tag": ("hit", None),
        "Ask": ("miss", "partial records"),
        "After": ("miss", "partial records"),
        "Again": ("miss", "partial records"),
        "Then": ("miss", "partial records"),
    }
    (again,) = [d for d in second["reuse_decisions"] if d.op == "Again"]
    assert (again.decision, again.reason, again.records) == (
        "miss",
        "partial records",
        1,
    )


class c_RefusingArchive(InMemoryJobStorage):
    """An archive whose record writes fail, so a store publication fails after the
    computation succeeded."""

    def save_blob(self, key: str, data: bytes, content_type: str) -> str:
        if key.startswith("records/"):
            raise ArchiveError("archive unavailable")
        return super().save_blob(key, data, content_type)


@pytest.mark.asyncio
async def test_a_job_publishes_once_at_its_success_boundary(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job publishes at its success boundary only: a clash, a failed batch, an
    archive failure or a failed record stores nothing."""
    graph = c_workflow(c_CHAIN, c_ROWS, "After")
    refused = await c_run(c_workflow([c_CLASH, *c_CHAIN[1:]], c_ROWS, "After"), "req-1")
    assert refused["flat_outputs"]
    refusal = {(r.op, r.record, r.round) for r in refused["store_refusals"]}
    assert refusal == {("Tag", "k1", 0)}
    assert read_index(job_storage, "req-1") is None

    c_worker.fail_after = len(c_worker.submissions) + 2
    with pytest.raises(Exception):
        await c_run(graph, "req-2")
    c_worker.fail_after = None
    c_worker.submissions_failed = False
    assert read_index(job_storage, "req-2") is None
    plan, _ = r_planned(job_storage, graph, job_id="req-3")
    assert plan.hits == {}

    # A later sub-run that emits a failed record's marker refuses the whole job too:
    # its failure is already in its own result.
    failing: dict[str, Any] = {
        "id": "Parse",
        "op": "ParseOp",
        "inputs": ["Tag"],
        "format": "json",
        "on_fail": "marker",
    }
    plain: dict[str, Any] = {**c_TAG, "code": "def tag(c):\n    return 'no json'\n"}
    await c_run(graph, "req-4")
    assert read_index(job_storage, "req-4") is not None
    failing_parse = c_workflow(
        [plain, c_CHAT, failing],
        c_AMENDED,
        "Ask",
        extra=[{"name": "parsed", "ref": "Parse"}],
    )
    assert (await c_run(failing_parse, "req-5"))["flat_outputs"]
    assert read_index(job_storage, "req-5") is None

    monkeypatch.setattr(
        "lumilake_server.runtime.runtime_manager.get_job_storage",
        lambda: c_RefusingArchive(),
    )
    assert (await c_run(graph, "req-6"))["flat_outputs"]


@pytest.mark.asyncio
async def test_two_concurrent_publishes_of_one_digest_save_once(
    job_storage: InMemoryJobStorage,
) -> None:
    """Two jobs computing different values at one signature: one publishes, the other
    is refused, and the stored value is the publisher's."""
    address = RecordAddress(op="Ask", record="a")

    def publication(value: str, job: str) -> Publication:
        entry = RecordEntry(
            digest=entry_digest(
                spec_digest="s",
                address=address,
                input_digests=[],
                input_values=[],
                realization=RecordRealization(),
                versions=EffectVersions(),
            ),
            address=address,
            spec_digest="s",
            value=value,
            value_digest=digest_of(value),
            source=RecordSource(job=job, task_id=f"task-{job}"),
            written_at=0.0,
        )
        made = Publication()
        made.add(entry, [(job, 0)], {})
        return made

    writer = RecordWriter(storage=job_storage, enabled=True, logger=w_LOG)
    results = await asyncio.gather(
        writer.publish(publication("A", "req-a"), job_id="req-a"),
        writer.publish(publication("B", "req-b"), job_id="req-b"),
    )
    assert sorted(len(found) for found in results) == [0, 1]
    (publisher,) = [value for value, found in zip("AB", results) if found == []]
    stored = read_entry(job_storage, publication("A", "req-a").entries[0].digest)
    assert stored is not None and stored.value == publisher


@pytest.mark.asyncio
async def test_a_failed_save_lands_before_the_lock_frees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One save raises while a sibling save is held mid-write: the publish keeps the
    lock until the sibling lands, so a job computing another value at its digest is
    refused, and the stored value is the sibling's. The gate holds the sibling's
    write, so the check never depends on timing."""
    # The module lock binds to the first loop that waits on it, and each test gets a
    # fresh loop, so this test takes one bound to its own.
    monkeypatch.setattr(record_writer, "_PUBLISH_LOCK", asyncio.Lock())
    address = RecordAddress(op="Ask", record="a")
    opened = threading.Event()
    blocked = threading.Event()

    def entry(digest: str, value: str, job: str) -> RecordEntry:
        return RecordEntry(
            digest=digest,
            address=address,
            spec_digest="s",
            value=value,
            value_digest=digest_of(value),
            source=RecordSource(job=job, task_id=f"task-{job}"),
            written_at=0.0,
        )

    class _Archive(InMemoryJobStorage):
        def save_blob(self, key: str, data: bytes, content_type: str) -> str:
            if key.endswith("boom.json"):
                raise ArchiveError("archive unavailable")
            if key.endswith("slow.json"):
                blocked.set()
                assert opened.wait(5), "gate never opened"
            return super().save_blob(key, data, content_type)

    async def _wait(event: threading.Event) -> None:
        for _ in range(500):
            if event.is_set():
                return
            await asyncio.sleep(0.01)
        raise TimeoutError("event never set")

    archive = _Archive()
    writer = RecordWriter(storage=archive, enabled=True, logger=w_LOG)
    both = Publication()
    both.add(entry("slow", "A", "req-1"), [("req-1", 0)], {})
    both.add(entry("boom", "X", "req-1"), [("req-1", 0)], {})
    first = asyncio.create_task(writer.publish(both, job_id="req-1"))
    await _wait(blocked)
    later = Publication()
    later.add(entry("slow", "B", "req-2"), [("req-2", 0)], {})
    second = asyncio.create_task(writer.publish(later, job_id="req-2"))
    await asyncio.wait({second}, timeout=0.2)
    assert not second.done()
    opened.set()
    with pytest.raises(ArchiveError):
        await asyncio.wait_for(first, 5)
    assert [c.record for c in await asyncio.wait_for(second, 5)] == ["a"]
    stored = read_entry(archive, "slow")
    assert stored is not None and stored.value == "A"


@pytest.mark.asyncio
async def test_a_refused_batch_keeps_the_jobs_publication_failed(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    job_storage: InMemoryJobStorage,
) -> None:
    """A refused batch marks the job's publication failed, so a later batch of the
    same job publishes nothing; a batch's members each publish only their own
    records."""
    manager = FlowmeshRuntimeManager()
    first = await c_run(
        c_workflow([c_CLASH, c_CHAT], c_ROWS, "Ask"),
        "req-1",
        publish=False,
        manager=manager,
    )
    assert {(r.op, r.record) for r in first["store_refusals"]} == {("Tag", "k1")}
    second = await c_run(
        c_workflow([c_TAG, c_CHAT], c_ROWS, "Ask"),
        "req-1",
        batch="batch-2",
        manager=manager,
    )
    assert second["flat_outputs"]
    assert read_index(job_storage, "req-1") is None

    manager = FlowmeshRuntimeManager()
    await c_run(
        c_workflow([c_TAG, c_CHAT], c_ROWS, "Ask"),
        "req-a",
        publish=False,
        manager=manager,
        members={"req-a", "req-b"},
    )
    assert await manager.publish_records("req-b") == []
    assert read_index(job_storage, "req-a") is None
    assert len(c_keys(job_storage, "req-b")) == 4
