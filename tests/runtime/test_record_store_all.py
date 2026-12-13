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
from unittest.mock import AsyncMock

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
from lumilake_server.data_specs import (
    ColumnPlanEntry,
    NodeRead,
    PlanKind,
    PythonData,
    parse_data_spec,
)
from lumilake_server.graphs import Graph
from lumilake_server.ops import RecordKey
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.runtime import python_step
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.record_store import (
    RecordEntry,
    address_object_name,
    canonical_json,
    digest_of,
    entry_object_name,
    op_spec_digest,
)
from lumilake_server.runtime.record_writer import (
    NodeRecords,
    RecordWriter,
    _key_marked_join_rows,
    index_object_name,
    lineage,
    read_entry,
    read_index,
    resolve_plans,
)
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.reuse_planner import (
    ItemWrapping,
    ReusePlan,
    ReusePlanner,
    read_address_entry,
    records_from_entries,
    served_column,
    served_records,
    without_hits,
    writer_records,
)
from lumilake_server.runtime.runtime_graph import RuntimeGraphBuilder
from lumilake_server.runtime.runtime_manager import (
    FlowmeshRuntimeManager,
    _generated_steps,
    _served_for_level,
    _sub_graph,
    _with_between_steps,
    _with_generated,
)
from lumilake_server.runtime.sensitive import REDACTED_TOKEN_PLACEHOLDER
from lumilake_server.utils.job_storage import InMemoryJobStorage
from tests.runtime.runtime_manager.conftest import job_storage as job_storage
from tests.runtime.runtime_manager.conftest import serve


def w_code(fn: str, body: str) -> str:
    head = f"def {fn}(c):\n    import json\n    return ["
    return f"{head}{body} for r in map(json.loads, c[0])]\n"


w_CODE_KEYED = w_code("keyed", "{'id': r['id'], 'text': r['text'].upper()}")
w_CODE_CONSTANT = w_code("constant", "{'id': r['id'], 'text': 'SAME'}")
w_CODE_SECOND = w_code("second", "{'id': r['id'], 'text': r['text'] + '!'}")


def w_named(
    name: str,
    ops: list[dict[str, Any]],
    inputs: dict[str, Any],
    outputs: list[dict[str, Any]],
) -> dict[str, Any]:
    """One workflow document: its name, inputs, ops and outputs."""
    return {"name": name, "inputs": inputs, "ops": ops, "outputs": outputs}


w_CODE_LIST = "def keep(c):\n    return c[0]\n"
w_ROWS = ['{"id": "a", "text": "one"}', '{"id": "b", "text": "two"}']
w_LOG = logging.getLogger("test.record_store")


def w_op(op_id: str, op: str = "LambdaOp", **fields: Any) -> dict[str, Any]:
    mode = {} if op != "LambdaOp" else {"mode": "row"}
    return {"id": op_id, "op": op, **mode, **fields}


def w_keyed_op(op_id: str, source: str, fn: str, code: str) -> dict[str, Any]:
    key = {"node": source, "path": "id"}
    return w_op(op_id, inputs=[source], fn_name=fn, code=code, key=key)


w_WORKFLOW: dict[str, Any] = w_named(
    "keyed",
    [
        w_keyed_op("Mark", "Rows", "keyed", w_CODE_KEYED),
        w_keyed_op("Join", "Mark", "second", w_CODE_SECOND),
    ],
    {"Rows": list(w_ROWS)},
    [{"name": "joined", "ref": "Join"}],
)

_PATHS_WORKFLOW: dict[str, Any] = w_named(
    "paths",
    [
        w_op(
            "Mark",
            inputs=["Rows"],
            fn_name="mark",
            code="def mark(c):\n    import json\n    return json.loads(c[0][0])\n",
        ),
        *[
            w_op(
                f"Ask{f}",
                "LLMChatOp",
                inputs=["Mark"],
                config={"model": "m"},
                messages=[{"role": "user", "content": "hi"}],
                rowwise_template="{v}",
                rowwise_columns=[
                    {"label": "v", "node": "Mark", "path": f"items.output.{f}"}
                ],
            )
            for f in ("X", "Y")
        ],
    ],
    {"Rows": ['{"id": "a", "x": "1", "y": "2"}']},
    [{"name": "x", "ref": "AskX"}, {"name": "y", "ref": "AskY"}],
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
    written = await writer.write(
        job_id=job_id,
        member_job_ids=[job_id],
        round_number=round_number,
        runtime_graph=graph,
        results=task_results,
        node_task_map={w_node_id(graph, n): f"task-{n}" for n in results},
    )
    return storage, sum(len(entries) for entries in written.values())


def w_entries(storage: InMemoryJobStorage, job_id: str = "req-1") -> list[RecordEntry]:
    index = read_index(storage, job_id)
    assert index is not None
    return [e for e in (read_entry(storage, i.digest) for i in index.entries) if e]


def w_keys(entries: list[RecordEntry]) -> dict[tuple[str, str | None], str]:
    return {(e.address.op, e.address.record): e.digest for e in entries}


async def w_store(
    graph: Any, results: dict[str, Any], **kwargs: Any
) -> list[RecordEntry]:
    storage, _ = await w_write(graph, results, **kwargs)
    return w_entries(storage, kwargs.get("job_id", "req-1"))


def w_indexed(storage: InMemoryJobStorage, job_id: str) -> list[Any]:
    return sorted(w_keys(w_entries(storage, job_id)))


def w_declared_name(graph: Any, name: str) -> str:
    return graph.op_names[w_node_id(graph, name)]


w_TWO_ROWS = [{"id": "a", "text": "ONE"}, {"id": "b", "text": "TWO"}]

w_INDEXED_TWO_ROWS = [("Join", "a"), ("Join", "b"), ("Mark", "a"), ("Mark", "b")]


def w_joined(row: dict[str, Any]) -> dict[str, Any]:
    return {**row, "text": row["text"] + "!"}


def w_rows(text: str = "ONE") -> dict[str, list[Any]]:
    row = {"id": "a", "text": text}
    return {"Mark": [row], "Join": [{**row, "text": text + "!"}]}


w_BROADCAST_WORKFLOW: dict[str, Any] = {
    **w_WORKFLOW,
    "inputs": {"Rows": list(w_ROWS), "Cfg": ["shared"]},
    "ops": [w_WORKFLOW["ops"][0], {**w_WORKFLOW["ops"][1], "inputs": ["Mark", "Cfg"]}],
}


@pytest.fixture
def graph() -> Any:
    return w_runtime_graph(w_payload())


@pytest.mark.asyncio
async def test_writer_stores_one_entry_per_keyed_row(graph: Any) -> None:
    """Each keyed row is one entry, and an object parses back to itself."""
    results = {"Mark": w_TWO_ROWS, "Join": [w_joined(r) for r in w_TWO_ROWS]}
    storage, written = await w_write(graph, results)
    entries = w_entries(storage)
    assert written == 4 == len(entries)
    join, mark = w_declared_name(graph, "Join"), w_declared_name(graph, "Mark")
    assert sorted(w_keys(entries)) == w_INDEXED_TWO_ROWS
    body, _ = storage.load_blob(entry_object_name(entries[0].digest))
    assert RecordEntry.from_body(body).digest == entries[0].digest
    index = read_index(storage, "req-1")
    assert index is not None and index.rounds() == [0]
    chain = lineage(storage, index=index, op=join, record="a", round_number=0)
    named = [(e.address.op, e.source.task_id) for e in chain]
    assert named == [(join, "task-Join"), (mark, "task-Mark")]


@pytest.mark.asyncio
async def test_slices_of_one_job_store_equal_digests() -> None:
    """One job run whole and sliced stores the same records under one key."""
    rows = [{"id": json.loads(row)["id"], "text": "X"} for row in w_ROWS]
    entries = await w_store(w_runtime_graph(w_payload()), {"Mark": rows, "Join": rows})
    whole = w_keys(entries)
    for index, row in enumerate(rows):
        graph = w_runtime_graph(
            w_payload({"Rows": [w_ROWS[index]]}), node_prefix=f"slice-{index}"
        )
        stored = w_keys(await w_store(graph, {"Mark": [row], "Join": [row]}))
        assert stored == {key: whole[key] for key in stored}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "constant", [False, True], ids=["value-changed", "input-changed"]
)
async def test_signature_follows_the_inputs(constant: bool) -> None:
    """A consumer's key moves with its input record's key or value."""
    stored = []
    for round_index in ("first", "second"):
        literal = "changed" if constant and round_index == "second" else "one"
        payload = w_payload({"Rows": [json.dumps({"id": "a", "text": literal})]})
        if constant:
            payload["ops"][0].update(fn_name="constant", code=w_CODE_CONSTANT)
        graph = w_runtime_graph(payload)
        text = "SAME" if constant else round_index.upper()
        stored.append(w_keys(await w_store(graph, w_rows(text))))
    mark, join = w_declared_name(graph, "Mark"), w_declared_name(graph, "Join")
    first, second = stored
    assert (first[mark, "a"] == second[mark, "a"]) is not constant
    assert first[join, "a"] != second[join, "a"]
    rounds = [
        {e.digest for e in await w_store(graph, w_rows(), round_number=n)}
        for n in (1, 2)
    ]
    assert rounds[0].isdisjoint(rounds[1])


@pytest.mark.asyncio
async def test_failed_record_keys_on_its_own_inputs(graph: Any) -> None:
    """A failed record keeps its address and keys on the inputs it read."""
    join = w_declared_name(graph, "Join")
    fail = {"_fail": {"reason": "boom"}}
    cases = [("one", fail), ("two", json.dumps(fail)), ("one", {"id": "a"})]
    entries = []
    for literal, value in cases:
        rows = {"Mark": [{"id": "a", "text": "SAME"}], "Join": [value]}
        graph = w_runtime_graph(
            w_payload({"Rows": [json.dumps({"id": "a", "text": literal})]})
        )
        entries.append(
            next(e for e in await w_store(graph, rows) if e.address.op == join)
        )
    first, second, ok = entries
    assert (first.status, first.address.record) == ("failed", "a")
    assert first.input_digests != second.input_digests
    assert len({first.digest, second.digest, ok.digest}) == 3


def test_an_unlisted_workflow_input_keys_from_any_position() -> None:
    """A workflow input the keyed op does not list still keys it, read last."""
    payload = w_payload()
    payload["ops"][0] = {**payload["ops"][0], "key": {"node": "Cases", "path": "id"}}
    payload["inputs"]["Cases"] = ["c1"]
    spec = next(iter(parse_yaml_payload(payload).values()))
    cases_id = next(op_id for op_id, e in spec.ops.items() if e.declared_id == "Cases")
    ops = {k: v for k, v in spec.ops.items() if k != cases_id}
    ops[cases_id] = spec.ops[cases_id]
    built = Graph.from_entries(type(spec)(ops=ops, inputs=spec.inputs)).as_dict()
    mark = next(op for op in built.values() if op.declared_id == "Mark")
    assert mark.key is not None and mark.key.node == cases_id


def test_a_key_on_an_op_it_does_not_read_is_refused() -> None:
    """A key reads its declared op's rows, so naming an unread op is refused."""
    payload = w_payload()
    payload["ops"][0] = {**payload["ops"][0], "key": {"node": "Join", "path": "id"}}
    with pytest.raises(
        ValueError, match="op 'Mark' key reads 'Join', which is not one of its inputs"
    ):
        w_runtime_graph(payload)


def w_list_graph(key: dict[str, str] | None = None) -> Any:
    payload = w_payload()
    keep = w_op("Keep", inputs=["Mark"], fn_name="keep", mode="list", code=w_CODE_LIST)
    payload["ops"].append({**keep, **({} if key is None else {"key": key})})
    payload["outputs"].append({"name": "kept", "ref": "Keep"})
    return w_runtime_graph(payload)


@pytest.mark.asyncio
async def test_whole_op_record_names_every_input_row() -> None:
    """A list-mode Lambda's one record names every input row."""
    keys = []
    for second in ("TWO", "CHANGED"):
        graph = w_list_graph()
        rows = [*w_TWO_ROWS[:1], {**w_TWO_ROWS[1], "text": second}]
        keys.append(w_keys(await w_store(graph, {"Mark": rows, "Keep": [rows]})))
    mark, keep = w_declared_name(graph, "Mark"), w_declared_name(graph, "Keep")
    assert keys[0][mark, "a"] == keys[1][mark, "a"]
    assert keys[0][keep, None] != keys[1][keep, None]
    broadcast = w_runtime_graph(w_BROADCAST_WORKFLOW)
    rows = [w_joined(r) for r in w_TWO_ROWS]
    entries = await w_store(broadcast, {"Mark": rows, "Join": rows})
    name = w_declared_name(broadcast, "Join")
    assert len({e.digest for e in entries if e.address.op == name}) == 2
    kept = w_list_graph({"node": "Mark", "path": "id"})
    storage, _ = await w_write(kept, {"Mark": w_TWO_ROWS, "Keep": [w_TWO_ROWS[1]]})
    name = w_declared_name(kept, "Keep")
    assert [k for k in w_indexed(storage, "req-1") if k[0] == name] == [(name, "b")]


def w_paths_graph(**changes: Any) -> Any:
    graph = w_runtime_graph(_PATHS_WORKFLOW)
    for field in ("AskX", "AskY"):
        node = w_node_id(graph, field)
        graph.nodes[node] = graph.nodes[node].model_copy(update=changes)
    return graph


def w_hosted(seed: int) -> Any:
    body = {"json": {"model": "m", "messages": "{{prompt}}", "seed": seed}}
    return w_paths_graph(
        task_type="api", model_spec={}, inference_spec={}, api_spec=body
    )


w_HOSTED_ROWS = [{"json": {"choices": [{"message": {"content": t}}]}} for t in "LR"]
w_HOSTED = {"task_type": "api", "items": [{"rows": w_HOSTED_ROWS}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["op", "input", "literal"])
async def test_a_keyed_chat_writes_one_record_per_row(source: str) -> None:
    """A keyed chat stores one record per row, keyed from a node, an input or a
    literal."""
    if source == "literal":
        rows_in = {"Mark": w_TWO_ROWS, "Join": w_TWO_ROWS}
        stored = []
        for graph in map(w_literal_rows_graph, ("second", "CHANGED")):
            join = w_declared_name(graph, "Join")
            entries = await w_store(graph, rows_in)
            stored.append(
                {e.address.record: e.digest for e in entries if e.address.op == join}
            )
        assert stored[0]["a"] == stored[1]["a"] and stored[0]["b"] != stored[1]["b"]
        return
    if source == "op":
        graph = w_hosted(0)
        mark = w_node_id(graph, "Mark")
        graph.record_keys[w_node_id(graph, "AskX")] = RecordKey(node=mark, path="id")
        marks = {"Mark": [{"id": "a"}, {"id": "b"}], "AskX": ["LEFT", "RIGHT"]}
        storage, _ = await w_write(graph, marks, raw={"AskX": w_HOSTED})
        chat = w_declared_name(graph, "AskX")
    else:
        spec = w_chat({"v": {"data": {"type": "list", "items": list(w_ROWS)}}})
        graph = w_runtime_graph(
            {
                "name": "chat",
                "inputs": {"Cases": list(w_ROWS)},
                "ops": [spec],
                "outputs": [{"name": "o", "ref": "Ask"}],
            }
        )
        storage, _ = await w_write(graph, {"Ask": ["LEFT", "RIGHT"]})
        chat = w_declared_name(graph, "Ask")
    keys = [k for k in w_indexed(storage, "req-1") if k[0] == chat]
    assert keys == [(chat, "a"), (chat, "b")]


async def w_asked(graph: Any, job_id: str = "req-1") -> RecordEntry:
    entries = await w_store(graph, {"AskX": ["hi"]}, job_id=job_id)
    return next(e for e in entries if e.address.record is None)


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_a_draw_no_seed_reproduces_gets_its_own_key() -> None:
    """A draw no seed pins names its production; a hosted call's seed pins it."""
    unseeded = w_paths_graph(task_type="inference", inference_spec={"temperature": 0.7})
    runs = [await w_asked(unseeded, job) for job in ("req-one", "req-two")]
    draws = [f"{job}/task-AskX" for job in ("req-one", "req-two")]
    assert [e.realization.production for e in runs] == draws
    by_seed = [await w_asked(w_hosted(seed)) for seed in (7, 8)]
    assert [e.realization.seed for e in by_seed] == [7, 8]
    seeded = {e.digest for e in by_seed}
    assert len(seeded) == 2 and seeded.isdisjoint(e.digest for e in runs)
    same = [await w_asked(w_hosted(7), job) for job in ("req-one", "req-two")]
    assert {(e.realization.seed, e.realization.production) for e in same} == {(7, None)}
    assert len({e.digest for e in same}) == 1


def test_a_seed_entry_digests_differently_from_a_data_entry() -> None:
    """A plan entry tagged as a seed names a column the step draws with, not one
    it reads, so it hashes as its own computation."""
    graph = w_runtime_graph(w_WORKFLOW)
    node = graph.nodes[w_node_id(graph, "Join")]
    spec = node.data_spec
    assert isinstance(spec, PythonData)
    seeded = spec.plan[0].model_copy(update={"role": "seed"})
    drawn = node.model_copy(
        update={"data_spec": spec.model_copy(update={"plan": [seeded]})}
    )
    assert op_spec_digest(drawn, graph.op_names) != op_spec_digest(node, graph.op_names)


def w_chat(sources: dict[str, Any]) -> dict[str, Any]:
    return w_op(
        "Ask",
        "LLMChatOp",
        inputs=["Cases"],
        config={"model": "m"},
        messages=[{"role": "user", "content": "hi"}],
        rowwise_template="{v}",
        rowwise_columns=[{"label": label, **data} for label, data in sources.items()],
        key={"node": "Cases", "path": "id"},
    )


def w_literal_rows_graph(second: str) -> Any:
    payload = w_payload()
    rows = [w_ROWS[0], json.dumps({"id": "b", "text": second})]
    payload["ops"][1] = {
        **w_chat({"v": {"data": {"type": "list", "items": rows}}}),
        "id": "Join",
        "inputs": ["Mark"],
        "key": {"node": "Rows", "path": "id"},
    }
    return w_runtime_graph(payload)


@pytest.mark.asyncio
async def test_a_record_is_written_once(graph: Any) -> None:
    """A second job keeps the first job's object; an unversioned record, a
    store that is off and a redacted value behave as documented."""
    storage, digests = InMemoryJobStorage(), []
    for job in ("req-one", "req-two"):
        await w_write(
            graph, {"Mark": [{"id": "a", "text": "ONE"}]}, storage=storage, job_id=job
        )
        digests.append(w_entries(storage, job)[0].digest)
    assert digests[0] == digests[1]
    stored = read_entry(storage, digests[0])
    assert stored is not None and stored.source.job == "req-one"
    off, written = await w_write(graph, {"Mark": [{"id": "a"}]}, enabled=False)
    assert (written, read_index(off, "req-1")) == (0, None)
    mark = w_node_id(graph, "Mark")
    retrieval = {"task_type": "data_retrieval", "model_spec": {}, "inference_spec": {}}
    graph.nodes[mark] = graph.nodes[mark].model_copy(update=retrieval)
    entries = await w_store(graph, {"Mark": [{"id": "a", "text": "ONE"}]})
    assert all(e.versions.unversioned for e in entries)
    raw = {"id": "a", "body": {"Authorization": "Bearer sk-live"}}
    (entry,) = await w_store(graph, {"Mark": [raw]})
    assert REDACTED_TOKEN_PLACEHOLDER in json.dumps(entry.value)
    assert entry.value_digest == digest_of(raw)


w_COMPOSITE_KEY = """\
name: composite-key
inputs: {Rows: %s}
ops:
  - {id: Pairs, op: LambdaOp, inputs: [Rows], mode: row, fn_name: read,
     key: {node: Rows, path: [patient, trial]}, code: "lambda c: json.loads(c[0])"}
outputs: [{name: pairs, ref: Pairs}]
"""


@pytest.mark.asyncio
async def test_a_key_of_several_paths_stores_one_record_per_composite() -> None:
    """A key naming several paths keys a row by those paths' values in order, so
    two rows sharing the second path but not the first are two records."""
    rows = [{"patient": "p1", "trial": "t1"}, {"patient": "p2", "trial": "t1"}]
    payload = yaml.safe_load(w_COMPOSITE_KEY % [json.dumps(row) for row in rows])
    storage, _ = await w_write(w_runtime_graph(payload), {"Pairs": rows})
    assert [e.address.record for e in w_entries(storage)] == [
        canonical_json(["p1", "t1"]),
        canonical_json(["p2", "t1"]),
    ]


r_THIRD_CODE = (
    "def third(c):\n    import json\n    rows = [json.loads(v) for v in c[0]]\n"
    "    return [{'id': r['id'], 'text': r['text'] + '?'} for r in rows]\n"
)
r_CHANGED_CODE = r_THIRD_CODE.replace("+ '?'", "+ '!!'")
_FOUR_OPS: dict[str, Any] = {
    **w_WORKFLOW,
    "ops": [
        *w_WORKFLOW["ops"],
        {
            "id": "Final",
            "op": "LambdaOp",
            "inputs": ["Join"],
            "fn_name": "third",
            "mode": "row",
            "code": r_THIRD_CODE,
            "key": {"node": "Join", "path": "id"},
        },
    ],
    "outputs": [{"name": "final", "ref": "Final"}],
}
r_ROWS = {
    "Mark": [{"id": "a", "text": "ONE"}, {"id": "b", "text": "TWO"}],
    "Join": [{"id": "a", "text": "ONE!"}, {"id": "b", "text": "TWO!"}],
    "Final": [{"id": "a", "text": "ONE!?"}, {"id": "b", "text": "TWO!?"}],
}

r_LOG = logging.getLogger("t")
r_BASE_ROWS = [{"id": "a", "q": "one"}, {"id": "b", "q": "two"}]


def r_changed(workflow: dict[str, Any]) -> dict[str, Any]:
    """The workflow with its last op's code changed."""
    ops = [*workflow["ops"][:-1], {**workflow["ops"][-1], "code": r_CHANGED_CODE}]
    return {**workflow, "ops": ops}


def r_read_at(graph: Any, node: str, path: str) -> Any:
    """The op reading its first served column at ``path``."""
    assert isinstance(spec := graph.nodes[node].data_spec, PythonData)
    entry = spec.plan[0].model_copy(update={"path": path})
    return graph.nodes[node].model_copy(
        update={"data_spec": spec.model_copy(update={"plan": [entry]})}
    )


def r_node(graph: Any, name: str) -> str:
    return next(node for node in graph.nodes if graph.op_names.get(node) == name)


def r_chat_graph(rows: list[dict[str, Any]], seeds: list[int] | None = None) -> Any:
    """The keyed workflow's middle op as a chat keyed by each row's ``id``."""
    graph = w_runtime_graph(_FOUR_OPS)
    join = r_node(graph, "Join")
    items = [json.dumps(row) for row in rows]
    data_spec: dict[str, Any] = {
        "type": "dataframe",
        "columns": [{"label": "q", "data": {"type": "list", "items": items}}],
        "messages": [{"role": "user", "content": "{q}"}],
    }
    if seeds is not None:
        data_spec["seeds"] = seeds
    graph.nodes[join] = graph.nodes[join].model_copy(
        update={
            "dependencies": (),
            "task_type": "inference",
            "model_spec": {},
            "inference_spec": {"temperature": 0},
            "data_spec": parse_data_spec("inference", data_spec),
        }
    )
    return graph


async def r_run(
    storage: InMemoryJobStorage,
    workflow: dict[str, Any],
    results: dict[str, Any],
    job_id: str,
    *,
    served: dict[str, Any] | None = None,
    graph: Any = None,
    content_nodes: frozenset[str] = frozenset(),
    task_ids: dict[str, str] | None = None,
    items: dict[str, list[Any]] | None = None,
    fail: Callable[[str, Mapping[str, Any]], str | None] | None = None,
    held: dict[str, RecordEntry] | None = None,
) -> None:
    """Write one job's finished tasks the way dispatch does; ``items`` are raw
    items, and ``fail`` names the records whose task failed, written as a marker
    carrying the reason it returns."""
    graph = w_runtime_graph(workflow) if graph is None else graph
    names = r_names(graph)
    raw = items or {}
    if fail is not None:
        raw = {
            n: [r_markered(names[n], item, fail) for item in v] for n, v in raw.items()
        }
    tasks = {
        f"task-{n}": {"items": [{"output": r} for r in v]} for n, v in results.items()
    }
    tasks |= {f"task-{n}": {"items": v} for n, v in raw.items()}
    await RecordWriter(storage=storage, enabled=True, logger=r_LOG).write(
        job_id=job_id,
        member_job_ids=[job_id],
        round_number=0,
        runtime_graph=graph,
        node_task_map=task_ids
        or {
            node: f"task-{name}"
            for node, name in names.items()
            if name in {**results, **raw}
        },
        results=tasks,
        served=served,
        content_nodes=content_nodes,
        held=held,
    )


def r_markered(
    op: str,
    item: Mapping[str, Any],
    fail: Callable[[str, Mapping[str, Any]], str | None],
) -> Mapping[str, Any]:
    """One task item with its output replaced by a marker when ``fail`` names it."""
    reason = fail(op, item)
    if reason is None:
        return item
    return {**item, "output": {"_fail": {"op": op, "reason": reason}}}


def r_reusing(graph: Any) -> RequestInfo:
    """A reusing request over ``graph`` that stores what it runs."""
    info = RequestInfo(
        request_id="req-2",
        runtime_graphs={"g": graph},
        data_profile_graphs={},
        store_records=True,
        reuse_records=True,
        member_reuse={"req-2": True},
    )
    info.runtime_graph = graph
    info.batch_id = "batch-1"
    info.output_node_map = dict.fromkeys(graph.output_node_map, ("g", "x"))
    return info


def r_read_sub_run(monkeypatch: pytest.MonkeyPatch, graph: Any, response: Any = None):
    """Patch a read sub-run over ``graph``: one read task, done, answering it."""
    read = r_node(graph, "Read")
    if response is not None:
        response = DataRetrievalResult.model_validate(response)
    serve(monkeypatch, {"task-read": "PENDING" if response is None else "DONE"})
    names = ("_submit_workflow", "_resolve_task_node_maps", "_read_task_result")
    answers = (("wf-sub", ["task-read"]), ({"task-read": read}, {read: "task-read"}))
    for name, answer in zip(names, (*answers, response)):
        monkeypatch.setattr(
            FlowmeshRuntimeManager, name, AsyncMock(return_value=answer)
        )
    monkeypatch.setattr(envs, "LUMILAKE_POLL_INTERVAL_SECONDS", 0.0)
    return read


def r_decisions(plan: ReusePlan) -> dict[str, tuple[str, str | None]]:
    return {d.op: (d.decision, d.reason) for d in plan.decisions}


def r_planner(storage: InMemoryJobStorage) -> ReusePlanner:
    return ReusePlanner(storage=storage, logger=r_LOG)


def r_planned(storage: InMemoryJobStorage, graph: Any, job_id="req-2", **kw: Any):
    """One plan over ``graph``, at round 0."""
    return r_planner(storage).plan(
        runtime_graph=graph, round_number=0, job_id=job_id, **kw
    )


class r_Cycle:
    """One storage across the three runs a reuse test needs: a full run that
    stores, a changed run that plans, computes its dispatched steps as a worker
    does and stores, and an unchanged run that plans again."""

    def __init__(self, storage: InMemoryJobStorage) -> None:
        self.storage = storage
        self.run = 0
        self.items: dict[str, list[Any]] = {}

    async def full(
        self,
        workflow: dict[str, Any],
        fail: Callable[[str, Mapping[str, Any]], str | None] | None = None,
    ) -> Any:
        """Run 1: every python step of the workflow, run as its worker does over
        its upstreams, written the way dispatch writes it. ``fail(op, item)``
        names the records whose task failed, which the writer receives as a
        marker carrying the reason it returns."""
        self.run += 1
        self.items = self._steps(w_runtime_graph(workflow))
        await self._write(w_runtime_graph(workflow), workflow, fail=fail)
        return self.plan(workflow)

    def plan(self, workflow: dict[str, Any]) -> Any:
        """Plan ``workflow`` against what the runs so far stored."""
        return r_planned(
            self.storage, w_runtime_graph(workflow), job_id=f"req-{self.run + 1}"
        )

    def serves(self, workflow: dict[str, Any], op: str, whole: bool = False) -> None:
        """Assert the next plan answers ``op`` whole; ``whole`` adds that it
        dispatches nothing."""
        plan, dispatched = self.plan(workflow)
        node = r_node(w_runtime_graph(workflow), op)
        assert plan.hits.get(node), r_decisions(plan)
        assert node not in dispatched.nodes
        if whole:
            assert dispatched.nodes == {}

    async def rerun(self, workflow: dict[str, Any]) -> Any:
        """Run 2: plan, run every step the plan left in the graph over its
        upstreams as its worker does, and store this run's own items under the
        live keys."""
        plan, dispatched = self.plan(workflow)
        self.run += 1
        items = self._steps(dispatched)
        self.items |= items
        await self._write(dispatched, workflow, writer_records(plan, {}))
        return plan, dispatched, items

    async def _write(
        self,
        graph: Any,
        workflow: dict[str, Any],
        served: dict[str, Any] | None = None,
        fail: Callable[[str, Mapping[str, Any]], str | None] | None = None,
    ) -> None:
        await r_run(
            self.storage,
            workflow,
            {},
            f"req-{self.run}",
            graph=graph,
            served=served,
            items=self.items,
            task_ids={node: f"task-{node}" for node in self.items},
            fail=fail,
        )

    def _steps(self, graph: Any) -> dict[str, list[Any]]:
        """Every python step of ``graph``, run in dependency order as its worker
        does, by node id."""
        ran: dict[str, list[Any]] = {}
        for node in graph.topological_order():
            if node not in graph.nodes:
                continue
            op = graph.nodes[node]
            if not isinstance(op.data_spec, PythonData):
                continue
            upstreams = {dep: ran[dep] for dep in op.dependencies if dep in ran}
            ran[node] = r_run_step(op, upstreams)
        return ran


def r_names(graph: Any) -> dict[str, str]:
    """Each dispatched node's op name."""
    return {node: graph.op_names.get(node, node) for node in graph.nodes}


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


r_BLOBS_ROOT = posixpath.dirname(python_step.TASK_RUNTIME_MOUNT)
_MOUNT: dict[str, Path] = {}


def r_mount_root() -> Path:
    """A mount root under the system temp dir for the blobs a generated step reads."""
    if "root" not in _MOUNT:
        root = Path(tempfile.mkdtemp(prefix="lumilake-step-mounts-"))
        atexit.register(shutil.rmtree, root, True)
        _MOUNT["root"] = root
    return _MOUNT["root"]


@pytest.mark.asyncio
async def test_one_changed_op_reruns_only_it_and_its_descendants() -> None:
    """Changing the last op misses it alone, and a resubmission hits everywhere."""
    storage = InMemoryJobStorage()
    await r_run(storage, _FOUR_OPS, r_ROWS, "req-1")
    changed = r_changed(_FOUR_OPS)
    graph = w_runtime_graph(changed)
    planner = r_planner(storage)
    plan, dispatched = planner.plan(runtime_graph=graph, round_number=0, job_id="req-2")
    assert r_decisions(plan) == {
        "Mark": ("hit", None),
        "Join": ("hit", None),
        "Final": ("miss", "spec changed"),
    }
    assert list(dispatched.nodes) == [r_node(graph, "Final")]
    await r_run(
        storage,
        changed,
        {"Final": r_ROWS["Final"]},
        "req-2",
        served=served_records(plan),
    )
    again, _ = planner.plan(runtime_graph=graph, round_number=0, job_id="req-3")
    assert {d.decision for d in again.decisions} == {"hit"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rows", "seeds", "expected"),
    [
        (r_BASE_ROWS, None, ("hit", None)),
        (
            [{"id": "a", "q": "X"}, {"id": "b", "q": "two"}],
            None,
            ("miss", "partial records"),
        ),
        ([{"q": "x"}, {"q": "y"}], None, ("miss", "unkeyed row")),
        (r_BASE_ROWS, [7, 9], ("hit", None)),
    ],
)
async def test_a_chat_op_hits_on_its_record_keys(
    rows: list[dict[str, str]],
    seeds: list[int] | None,
    expected: tuple[str, str | None],
) -> None:
    """The chat op hits when every row is keyed and its per-row seeds match; a
    changed row, an unkeyed row or another seed misses."""
    storage = InMemoryJobStorage()
    await r_run(
        storage, _FOUR_OPS, r_ROWS, "req-1", graph=r_chat_graph(r_BASE_ROWS, seeds)
    )
    plan, _ = r_planner(storage).plan(
        runtime_graph=r_chat_graph(rows, seeds), round_number=0, job_id="req-2"
    )
    assert r_decisions(plan)["Join"] == expected


r_SEEDED_CHAT: dict[str, Any] = {
    "name": "seeded",
    "inputs": {"Q": ["Q1", "Q2"], "Train": ['{"t": "x"}']},
    "ops": [
        {
            "id": "Seeds",
            "op": "LambdaOp",
            "mode": "aligned",
            "inputs": ["Q"],
            "fn_name": "seeds",
            "code": "def seeds(c):\n    return [7, 9]",
        },
        {
            "id": "Ask",
            "op": "LLMChatOp",
            "inputs": ["Seeds", "Q"],
            "config": {"model": "m"},
            "messages": [{"role": "user", "content": "hi"}],
            "rowwise_template": "{q}",
            "rowwise_columns": [{"label": "q", "node": "Q"}],
            "rowwise_seed": {"node": "Seeds", "path": "items.output"},
        },
        {
            "id": "Final",
            "op": "LambdaOp",
            "mode": "row",
            "inputs": ["Train"],
            "fn_name": "final",
            "code": "def final(c):\n    return c[0]",
        },
    ],
    "outputs": [{"name": "final", "ref": "Final"}],
}


@pytest.mark.asyncio
async def test_an_output_wrapped_seed_producer_lets_its_chat_hit() -> None:
    """A seed column read from an OUTPUT-wrapped producer keeps its typed value,
    so the chat's realization reproduces and the rerun serves it."""
    graph = w_runtime_graph(r_SEEDED_CHAT)
    storage = InMemoryJobStorage()
    await r_run(
        storage,
        r_SEEDED_CHAT,
        {"Final": ["z"]},
        "req-1",
        graph=graph,
        items={
            "Seeds": [{"output": 7}, {"output": 9}],
            "Ask": [{"output": "A1"}, {"output": "A2"}],
        },
    )
    plan, _ = r_planned(storage, graph)
    assert r_decisions(plan) == {
        "Seeds": ("hit", None),
        "Final": ("hit", None),
        "Ask": ("hit", None),
    }, r_decisions(plan)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    [7, True, None, '{"a": 1}', {"a": 1}, ["a"], "plain", 0.5],
    ids=["int", "bool", "null", "json-text", "dict", "list", "text", "float"],
)
async def test_a_row_steps_served_item_equals_its_live_item(value: Any) -> None:
    """A served row step's item is the live one, typed ``value`` under it."""
    graph = w_runtime_graph(w_WORKFLOW)
    join = r_node(graph, "Join")
    text = value if isinstance(value, str) else json.dumps(value)
    graph.nodes[join] = r_read_at(graph, join, "value")
    items = {"Mark": [{"output": text, "value": value}] * 2}
    storage = InMemoryJobStorage()
    await r_run(storage, w_WORKFLOW, {"Mark": [value] * 2}, "req-1", items=items)
    plan, sent = r_planned(storage, graph)
    served = sent.nodes[join].data_spec
    assert r_decisions(plan)["Mark"] == ("hit", None)
    assert isinstance(served, PythonData) and served.plan[0].values == [value, value]


_MARK_OP: dict[str, Any] = {
    "id": "Mark",
    "op": "LambdaOp",
    "inputs": ["Rows"],
    "mode": "row",
    "fn_name": "mark",
    "code": "lambda c: json.loads(c[0][0])",
    "key": {"node": "Rows", "path": "id"},
}


class r_CountingStorage(InMemoryJobStorage):
    """An in-memory store that records which threads loaded each blob key."""

    def __init__(self) -> None:
        super().__init__()
        self.read_threads: dict[str, list[int]] = {}

    def load_blob(self, key: str) -> tuple[bytes, str]:
        self.read_threads.setdefault(key, []).append(threading.get_ident())
        return super().load_blob(key)


@pytest.mark.asyncio
async def test_an_all_hit_request_dispatches_no_task(
    monkeypatch: pytest.MonkeyPatch, job_storage: InMemoryJobStorage
) -> None:
    """A fully answered request submits nothing and indexes what it served."""
    graph = w_runtime_graph(w_WORKFLOW)
    await r_run(
        job_storage, w_WORKFLOW, {k: r_ROWS[k] for k in ("Mark", "Join")}, "req-1"
    )
    schedule = Schedule(worker_assignment={"w": list(graph.nodes)})

    async def _never(*_: Any) -> tuple[str, list[str]]:
        raise AssertionError("an all-hit request must submit nothing")

    monkeypatch.setattr(FlowmeshRuntimeManager, "_submit_workflow", _never)
    outputs = await FlowmeshRuntimeManager().process_request(
        r_reusing(graph), schedule, worker_ids=["w"]
    )
    index = read_index(job_storage, "req-2")
    assert outputs["flat_outputs"] == {
        r_node(graph, "Join"): [json.dumps(row) for row in r_ROWS["Join"]]
    }
    decisions = [(d.op, d.decision) for d in outputs["reuse_decisions"]]
    assert decisions == [("Mark", "hit"), ("Join", "hit")]
    assert index is not None and {e.op for e in index.entries} == {"Mark", "Join"}


def r_list_workflow(consume_suffix: str) -> dict[str, Any]:
    """A list-mode Lambda producing one output per element, read whole by a
    second list-mode Lambda, so both ops are whole-op records."""
    expand = "def expand(c):\n    return [json.loads(v)['id'] for v in c[0]]\n"
    use = f"def consume(c):\n    return [str(v) + {consume_suffix!r} for v in c[0]]\n"
    ops = [
        {"id": "Expand", "inputs": ["Rows"], "fn_name": "expand", "code": expand},
        {"id": "Consume", "inputs": ["Expand"], "fn_name": "consume", "code": use},
    ]
    return {
        "name": "lists",
        "inputs": {"Rows": ['{"id": "a"}', '{"id": "b"}']},
        "ops": [{"op": "LambdaOp", "mode": "list", **o} for o in ops],
        "outputs": [{"name": "consumed", "ref": "Consume"}],
    }


@pytest.mark.asyncio
async def test_a_whole_op_hit_feeds_its_consumer_the_same_column() -> None:
    """A list-mode producer hit answers its consumer with one value per item."""
    ran = {"Expand": ["ab", 3]}
    await r_run(storage := InMemoryJobStorage(), r_list_workflow("!"), ran, "req-1")
    graph = w_runtime_graph(r_list_workflow("?"))
    plan, dispatched = r_planned(storage, graph)
    assert r_decisions(plan) == dict(Expand=("hit", None), Consume=("miss", "no entry"))
    (consumer,) = dispatched.nodes.values()
    assert isinstance(consumer.data_spec, PythonData)
    (entry,), (hit,) = consumer.data_spec.plan, plan.hits.values()
    staged = ColumnPlanEntry(kind=PlanKind.STAGE, node="x")
    served = served_column(hit, staged, ItemWrapping.OUTPUT, False)
    assert entry.values == served == ["ab", 3]
    run = PythonData(plan=[entry], code="", fn_name="", timeout_s=60)
    blob = python_step.runtime_blob()
    assert "inputs" not in python_step.flowmesh_spec("Consume", run, {blob.key: blob})


r_STEPS = "def prompt(c):\n    import json\n    rows = [json.loads(v) for v in c[0]]\n"
r_RETURN = "    return [{'id': r['id'], 'q': '/' + r['text']} for r in rows]\n"
r_KEY_CODE = "def key(c):\n    return [json.loads(v)['text'] for v in c[0]]\n"
r_INPUT = [json.dumps({"id": "a", "text": "one"})]
r_ROWS_KEY = {"node": "Rows", "path": "id"}
_CONFIG, _SPEAK = {"model": "m", "temperature": 0}, {"role": "user", "content": "hi"}
_READER, _ONE = {"role": "user", "content": "Read"}, [{"id": "a", "q": "/one"}]


def r_lambda(op_id: str, src: list[str], fn: str, code: str) -> dict[str, Any]:
    """One row Lambda op as YAML names it."""
    return {"id": op_id, "op": "LambdaOp", "inputs": src, "fn_name": fn, "code": code}


def r_op(op_id: str, src: list[str], fn: str, code: str, mode: str) -> dict[str, Any]:
    """One Lambda op in the given mode as YAML names it."""
    return {**r_lambda(op_id, src, fn, code), "mode": mode}


def r_pipeline(
    name: str,
    ops: list[dict[str, Any]],
    output: str,
    rows: list[str] | None = None,
) -> dict[str, Any]:
    """A one-input workflow whose ops are ``ops`` and whose output is ``output``."""
    return {
        "name": name,
        "inputs": {"Rows": rows or ['{"id": "p1"}', '{"id": "p2"}']},
        "ops": ops,
        "outputs": [{"name": name, "ref": output}],
    }


r_DECODE = "lambda c: [json.loads(v) for v in c[0]]"
r_NOTES = {**r_op("Notes", ["Rows"], "notes", r_DECODE, "row")}
r_NOTES |= {"key": {"node": "Rows", "path": ["pid", "nctid"]}}
r_NOTE = "lambda c: [r['note'] for r in c[0]]"
r_ASK = {**r_op("Ask", ["Notes"], "ask", r_NOTE, "row")}
r_ASK |= {"key": {"node": "Notes", "path": "nctid"}}


def r_ask(op: str, inputs: list[str], **fields: Any) -> dict[str, Any]:
    """One model op over ``inputs`` as YAML names it."""
    return {"op": op, "inputs": inputs, "config": _CONFIG, **fields}


r_SQL = {"type": "lumid", "mode": "sql", "template": "SELECT 1 ORDER BY 1"}
r_PARAM_SPEC = {
    **r_SQL,
    "template": "SELECT 1 WHERE {k} ORDER BY 1",
    "params": [{"label": "k"}],
}
r_READ = {"id": "Read", "op": "DataRetrievalOp", "data_spec": r_SQL}
r_READ_ASK = {"id": "Ask"} | r_ask("LLMChatOp", ["Read"], messages=[_READER])
_RAG: dict[str, Any] = w_named(
    "rag",
    [r_READ, r_READ_ASK],
    {},
    [{"name": "x", "ref": "Ask"}],
)
r_CHAIN_ROWS = {
    "Read": r_ROWS["Mark"],
    "Join": r_ROWS["Join"],
    "Final": r_ROWS["Final"],
}

_READ_CHAIN: dict[str, Any] = w_named(
    "read",
    [
        r_READ,
        r_lambda("Join", ["Read"], "second", w_CODE_SECOND),
        r_lambda("Final", ["Join"], "third", r_THIRD_CODE),
    ],
    {},
    [{"name": "final", "ref": "Final"}],
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("returned", "join", "final"),
    [
        (r_ROWS["Mark"], ("hit", None), ("hit", None)),
        (
            [{**r_ROWS["Mark"][0], "text": "X"}, r_ROWS["Mark"][1]],
            ("miss", "input changed"),
            ("miss", "upstream miss"),
        ),
    ],
)
async def test_an_unversioned_read_rekeys_only_what_changed(
    returned: list[dict[str, str]], join: Any, final: Any
) -> None:
    """Consumers key on the read's value, so unchanged rows still hit."""
    graph = w_runtime_graph(_READ_CHAIN)
    read = r_node(graph, "Read")
    await r_run(
        storage := InMemoryJobStorage(), _READ_CHAIN, r_CHAIN_ROWS, "req-1", graph=graph
    )
    content = {read: NodeRecords(keyed=False, values=returned, keys=None)}
    plan, _ = r_planned(storage, graph, content_values=content)
    assert r_decisions(plan) == dict(
        Read=("miss", "unversioned upstream"), Join=join, Final=final
    )


def r_keyed_read_graph() -> Any:
    """A keyed sql retrieval whose consumer reads one row per ``case_id``."""
    workflow = {
        "name": "keyed-read",
        "ops": [
            {
                "id": "Read",
                "op": "DataRetrievalOp",
                "data_spec": {
                    **r_SQL,
                    "template": "SELECT case_id FROM cases ORDER BY case_id",
                    "key": {"column": "case_id"},
                },
            },
            r_READ_ASK,
        ],
        "outputs": [{"name": "answer", "ref": "Ask"}],
    }
    return w_runtime_graph(workflow)


_KEYED_TAG: dict[str, Any] = w_named(
    "keyed-tag",
    [
        {
            **r_READ,
            "data_spec": {
                **r_SQL,
                "template": "SELECT case_id, t FROM cases ORDER BY case_id",
                "key": {"column": "case_id"},
            },
        },
        {
            "id": "Tag",
            "op": "LambdaOp",
            "inputs": ["Read"],
            "mode": "row",
            "fn_name": "tag",
            "code": (
                "def tag(c):\n    import json\n"
                "    return json.loads(c[0][0])['t'].upper()\n"
            ),
            "key": {"node": "Read", "path": "case_id"},
        },
    ],
    {},
    [{"name": "tag", "ref": "Tag"}],
)


@pytest.mark.asyncio
async def test_a_reuse_sub_run_refuses_a_repeated_retrieval_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A repeated key in a re-ran retrieval's rows fails its consumer's job the
    same way the full run's arrival check does."""
    graph = r_keyed_read_graph()
    read = r_node(graph, "Read")
    response = {
        "items": [{"table": {"df": json.dumps({"case_id": {"0": "c1", "1": "c1"}})}}]
    }
    r_read_sub_run(monkeypatch, graph, response)
    with pytest.raises(RuntimeError, match="repeated at row 0 of item 0 and row 1"):
        await FlowmeshRuntimeManager()._run_unversioned_reads(
            r_reusing(graph), Schedule(worker_assignment={"w": [read]})
        )


_TWO_READS: dict[str, Any] = w_named(
    "two-reads",
    [
        {
            **r_READ,
            "data_spec": {
                **r_SQL,
                "template": "SELECT tid, patient, nctid FROM trials ORDER BY tid",
                "key": {"column": "tid"},
            },
        },
        {
            "id": "Scores",
            "op": "DataRetrievalOp",
            "data_spec": {
                **r_SQL,
                "template": (
                    "SELECT sid, patient, nctid, score FROM scores ORDER BY sid"
                ),
                "key": {"column": "sid"},
            },
        },
        {
            "id": "Merge",
            "op": "JoinOp",
            "inputs": ["Read", "Scores"],
            "by": ["patient", "nctid"],
        },
    ],
    {},
    [{"name": "merged", "ref": "Merge"}],
)


_LIST_JOIN: dict[str, Any] = w_named(
    "list-join",
    [
        r_op("Blocks", ["Rows"], "blocks", "lambda c: c[0]", "list"),
        r_lambda("Keyed", ["Rows"], "keyed", "lambda row: row[0]")
        | {"key": {"node": "Rows", "path": "id"}},
        {
            "id": "Gated",
            "op": "JoinOp",
            "inputs": ["Blocks", "Keyed"],
            "by": ["patient"],
        },
    ],
    {"Rows": ['{"id": "p1"}', '{"id": "p2"}', '{"id": "p3"}']},
    [{"name": "gated", "ref": "Gated"}],
)


@pytest.mark.asyncio
async def test_a_read_that_is_an_output_comes_back(monkeypatch: Any) -> None:
    """A retrieval that is an output comes back from the sub-run's response."""
    workflow = {**_READ_CHAIN, "outputs": [{"name": "rows", "ref": "Read"}]}
    rows = {
        name: {str(i): row[name] for i, row in enumerate(r_ROWS["Mark"])}
        for name in r_ROWS["Mark"][0]
    }
    table = {"df": json.dumps(rows)}
    answer = {"items": [{"run_id": "r", "table": table}]}
    manager = FlowmeshRuntimeManager()
    graph = w_runtime_graph(workflow)
    info = r_reusing(graph)
    read = r_read_sub_run(monkeypatch, graph, answer)
    await manager._run_unversioned_reads(
        info, Schedule(worker_assignment={"w": [read]})
    )
    info.runtime_graph = graph.model_copy(
        update={
            "output_node_map": {},
            "nodes": {},
            "node_order": [],
            "output_paths": {},
        }
    )
    manager._reuse_read_outputs["req-2"] = await manager._aggregate_read_outputs(info)
    flat: dict[str, Any] = {}
    manager._add_reused_outputs(info, ReusePlan(), flat)
    assert flat == {read: [json.dumps(table)]}


_CLASSIFY: dict[str, Any] = w_named(
    "classify",
    [
        {**r_lambda("Key", ["Rows"], "key", r_KEY_CODE), "key": r_ROWS_KEY},
        {"id": "Rank"}
        | r_ask("ClassificationOp", ["Key", "Cands"], query="Key", candidates="Cands")
        | {"config": {"model": "org/reranker"}},
    ],
    {"Rows": r_INPUT, "Cands": ["c1"]},
    [{"name": "labels", "ref": "Rank"}],
)


_PARAM_READ: dict[str, Any] = {
    **_RAG,
    "ops": [
        r_lambda("Key", [], "key", "def key(c):\n    return ['a']\n"),
        {**r_READ, "inputs": ["Key"], "data_spec": r_PARAM_SPEC},
        r_READ_ASK,
    ],
}


def r_tag_workflow(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """One keyed row step over a literal input, so its own step reads the rows."""
    tag = r_op("Tag", ["Rows"], "tag", "lambda c: c[0]['t'].upper()", "row")
    tag["key"] = {"node": "Rows", "path": "id"}
    return r_pipeline("tag", [tag], "Tag", [json.dumps(row) for row in rows])


@pytest.mark.asyncio
async def test_a_partial_runs_spec_digest_equals_a_full_runs() -> None:
    """A literal column's extra fields, and the served slot beside it, stay out of
    one rule, so a partial run's op digests the same op a full run would."""
    rows = [{"id": "a", "t": "x"}, {"id": "b", "t": "y"}]
    amended = [rows[0], {"id": "b", "t": "y!"}]
    storage = InMemoryJobStorage()
    stored = r_with_tag_entry(r_tag_workflow(rows))
    await r_run(
        storage,
        r_tag_workflow(rows),
        {"Tag": ["X", "Y"]},
        "req-1",
        graph=stored,
    )
    graph = r_with_tag_entry(r_tag_workflow(amended))
    tag = r_node(graph, "Tag")
    plan, dispatched = r_planned(storage, graph)
    assert r_decisions(plan)["Tag"] == ("miss", "partial records"), r_decisions(plan)
    full = resolve_plans(graph, graph.topological_order())[tag].spec_digest
    partial = resolve_plans(dispatched, dispatched.topological_order())[tag].spec_digest
    assert partial == full


def r_with_tag_entry(workflow: dict[str, Any]) -> Any:
    """The tag graph with a labelled, flattening literal entry a slot could clone."""
    graph = w_runtime_graph(workflow)
    tag = r_node(graph, "Tag")
    spec = graph.nodes[tag].data_spec
    assert isinstance(spec, PythonData)
    entry = spec.plan[0].model_copy(update={"label": "v", "flatten": True})
    graph.nodes[tag] = graph.nodes[tag].model_copy(
        update={"data_spec": spec.model_copy(update={"plan": [entry]})}
    )
    return graph


_REDUCE_OPS: list[dict[str, Any]] = [
    {**r_op("Tag", ["Rows"], "tag", "lambda row: row[0]", "row")}
    | {"key": {"node": "Rows", "path": "id"}},
    {
        **r_op(
            "Rank", ["Tag"], "rank", "lambda rows: [r[0]['id'] for r in rows]", "reduce"
        ),
        "by": "patient",
    },
]
r_REDUCE_ROWS = [
    {"id": "t1", "patient": "p1", "meta": {"p": 1}},
    {"id": "t2", "patient": "p2", "meta": {"p": 2}},
    {"id": "t3", "patient": "p3", "meta": {"p": 3}},
]


def r_reduce_workflow(
    rows: list[dict[str, Any]], by: str = "patient", changed: bool = False
) -> dict[str, Any]:
    """The reduce fixture over ``rows``, grouped by ``by``, with a per-row
    literal list beside it so every column must stay at live width; ``changed``
    alters the last literal, which changes one group's inputs alone."""
    tag, rank = _REDUCE_OPS
    weights = ["w1", "w2", "w3!"] if changed else ["w1", "w2", "w3"]
    return r_pipeline(
        "reduce-reuse",
        [
            tag,
            {"id": "Weights", "op": "DataOp", "inputs": [], "data": weights},
            {**rank, "by": by, "inputs": ["Tag", "Weights"]},
        ],
        "Rank",
        [json.dumps(row) for row in rows],
    )


@pytest.mark.parametrize("by", ["patient", "meta"])
@pytest.mark.asyncio
async def test_a_reduce_cycle_merges_one_changed_group(by: str) -> None:
    """A reduce over a served input whose last per-row literal changes: run 2
    recomputes that row's group only and emits every live group in group order,
    so its output equals a full run's and it stores that group, and run 3 serves
    the reduce whole. ``by`` spells a group key as a string and as an object,
    which take different spelling paths, and the literal stays at live width
    beside the served column. Covers findings 1, 4, 5 and 8."""
    rows = r_REDUCE_ROWS
    cycle = r_Cycle(InMemoryJobStorage())
    await cycle.full(r_reduce_workflow(rows, by))
    changed = r_reduce_workflow(rows, by, changed=True)
    plan, _, items = await cycle.rerun(changed)
    rank_id = r_node(w_runtime_graph(r_reduce_workflow(rows, by)), "Rank")
    assert r_decisions(plan)["Rank"] == ("miss", "partial group records"), r_decisions(
        plan
    )
    slots = plan.partial[rank_id].groups
    assert slots is not None
    assert [slot.served is not None for slot in slots] == [True, True, False]
    assert {entry.digest for entry in plan.partial[rank_id].stored} <= set(plan.held)
    full_graph = w_runtime_graph(changed)
    tag_id = r_node(full_graph, "Tag")
    full = r_run_step(
        full_graph.nodes[rank_id],
        {tag_id: r_run_step(full_graph.nodes[tag_id], {})},
    )
    assert [(item["key"], item["output"]) for item in items[rank_id]] == [
        (item["key"], item["output"]) for item in full
    ]
    cycle.serves(changed, "Rank")
    moved = [*rows[:2], {**rows[2], "id": "t3b"}]
    plan, _ = r_planned(
        cycle.storage, w_runtime_graph(r_reduce_workflow(moved, by, changed=True))
    )
    assert r_decisions(plan)["Rank"] == ("miss", "input dispatched"), r_decisions(plan)


@pytest.mark.asyncio
async def test_a_row_cycle_stores_every_record_and_a_third_run_hits() -> None:
    """A row op whose two live keys miss in the middle: run 2 computes just those
    and writes every key, so run 3 serves the op whole. Covers finding 4."""
    rows = [
        {"id": "a", "t": "x"},
        {"id": "b", "t": "y"},
        {"id": "c", "t": "z"},
    ]
    amended = [rows[0], {"id": "b", "t": "y!"}, {"id": "c", "t": "z!"}]
    cycle, workflow = r_Cycle(InMemoryJobStorage()), r_tag_workflow(amended)
    await cycle.full(r_tag_workflow(rows))
    plan, _, items = await cycle.rerun(workflow)
    assert r_decisions(plan)["Tag"] == ("miss", "partial records"), r_decisions(plan)
    stored = [r_stored_entry(cycle.storage, "req-2", "Tag", r) for r in "abc"]
    tag = r_node(w_runtime_graph(workflow), "Tag")
    assert {item["key"] for item in items[tag]} == {"a", "b", "c"}
    full = r_run_step(w_runtime_graph(workflow).nodes[tag], {})
    by_key = {str(entry.address.record): entry.value for entry in stored}
    assert [by_key[record] for record in sorted(by_key)] == [
        item["value"] for item in full
    ]
    cycle.serves(workflow, "Tag", whole=True)


def r_stored_entry(
    storage: InMemoryJobStorage, job_id: str, op: str, record: str | None
) -> RecordEntry:
    """One job's stored entry for one record."""
    index = read_index(storage, job_id)
    assert index is not None
    (found,) = index.find(op=op, record=record, round_number=0)
    entry = read_entry(storage, found.digest)
    assert entry is not None
    return entry


r_EXPAND_READ: dict[str, Any] = w_named(
    "expand-read",
    [
        {
            "id": "Read",
            "op": "DataRetrievalOp",
            "data_spec": {
                "type": "lumid",
                "mode": "sql",
                "template": "SELECT cid, n FROM cases ORDER BY cid",
                "key": {"column": "cid"},
            },
        },
        {
            "id": "Spread",
            "op": "LambdaOp",
            "inputs": ["Read"],
            "mode": "expand",
            "fn_name": "spread",
            "code": "def spread(c):\n    return [{'n': i} for i in range(2)]\n",
        },
    ],
    {},
    [{"name": "out", "ref": "Spread"}],
)


def _expand_read_records(keys: list[str], n: int = 1) -> NodeRecords:
    """One re-ran keyed read's records, one row per key."""
    rows = [{"cid": key, "n": n} for key in keys]
    return NodeRecords(
        keyed=True,
        values=rows,
        keys=list(keys),
        items=[{"table": {"df": "{}"}} for _ in keys],
        content=True,
    )


def _expand_read_nodes(graph: Any) -> tuple[str, str]:
    read = next(n for n, op in graph.nodes.items() if op.task_type == "data_retrieval")
    spread = next(n for n in graph.nodes if graph.op_names.get(n) == "Spread")
    return read, spread


async def _store_expand_children(
    storage: InMemoryJobStorage,
    graph: Any,
    keys: list[str],
    items: list[dict[str, Any]],
) -> None:
    """One storing run of the read and the expand, the read's rows served."""
    read, spread = _expand_read_nodes(graph)
    await RecordWriter(storage=storage, enabled=True, logger=w_LOG).write(
        job_id="req-1",
        member_job_ids=["req-1"],
        round_number=0,
        runtime_graph=graph,
        node_task_map={spread: "task-Spread"},
        results={"task-Spread": {"items": items}},
        served={read: _expand_read_records(keys)},
        content_nodes={read},
    )


def r_sampling(graph: Any) -> Any:
    """The chat sampling with no seed, so nothing reproduces its draw."""
    join = r_node(graph, "Join")
    graph.nodes[join] = graph.nodes[join].model_copy(
        update={"inference_spec": {"temperature": 0.7}, "samples": True}
    )
    return graph


@pytest.mark.asyncio
async def test_an_unseeded_sampling_keyed_chat_names_no_realization() -> None:
    """A keyed chat that draws fresh each run and binds no seed cannot reproduce a
    record's draw, so every record misses ``no realization`` rather than naming a
    changed realization the op never had."""
    storage = InMemoryJobStorage()
    await r_run(
        storage, _FOUR_OPS, r_ROWS, "req-1", graph=r_sampling(r_chat_graph(r_BASE_ROWS))
    )
    plan, _ = r_planned(storage, r_sampling(r_chat_graph(r_BASE_ROWS)))
    (join,) = [d for d in plan.decisions if d.op == "Join"]
    assert join.reason == "no realization", join
    assert {outcome.reason for outcome in join.outcomes} == {"no realization"}


@pytest.mark.asyncio
async def test_a_seed_list_of_another_length_names_no_realization() -> None:
    """A per-row seed list with one entry for two rows reproduces no draw, so the
    chat misses ``no realization`` instead of raising and dropping the plan."""
    storage = InMemoryJobStorage()
    await r_run(
        storage, _FOUR_OPS, r_ROWS, "req-1", graph=r_chat_graph(r_BASE_ROWS, [7, 9])
    )
    plan, _ = r_planned(storage, r_chat_graph(r_BASE_ROWS, [7]))
    (join,) = [d for d in plan.decisions if d.op == "Join"]
    assert join.reason == "no realization", join


@pytest.mark.asyncio
async def test_an_expand_missing_one_parents_children_names_partial_children() -> None:
    """A parent whose count the store holds but whose children it does not keeps the
    children it has and misses the rest as ``partial children``."""
    graph = w_runtime_graph(r_EXPAND_READ)
    storage = InMemoryJobStorage()
    # c1 expands to two children; c2's parent expands to none, so its count is 0.
    await _store_expand_children(
        storage,
        graph,
        ["c1", "c2"],
        [
            {"parent": 0, "child": 0, "output": {"n": 0}},
            {"parent": 0, "child": 1, "output": {"n": 1}},
        ],
    )
    graph2 = w_runtime_graph(r_EXPAND_READ)
    read, _ = _expand_read_nodes(graph2)
    # c2's own row changed, so its count no longer answers while c1's children do.
    changed = _expand_read_records(["c1", "c2"])
    changed.values[1] = {"cid": "c2", "n": 2}
    plan2 = r_planned(storage, graph2, content_values={read: changed})[0]
    assert r_decisions(plan2)["Spread"] == ("miss", "partial children")


@pytest.mark.asyncio
async def test_an_expand_whose_parents_all_read_no_children_names_no_children() -> None:
    """A live parent whose count reads zero has no child to serve, so the expand
    misses as ``no children`` rather than answering an empty hit."""
    graph = w_runtime_graph(r_EXPAND_READ)
    storage = InMemoryJobStorage()
    await _store_expand_children(
        storage,
        graph,
        ["c1", "c2"],
        [
            {"parent": 0, "child": 0, "output": {"n": 0}},
            {"parent": 0, "child": 1, "output": {"n": 1}},
        ],
    )
    graph2 = w_runtime_graph(r_EXPAND_READ)
    read, _ = _expand_read_nodes(graph2)
    plan = r_planned(
        storage, graph2, content_values={read: _expand_read_records(["c2"])}
    )[0]
    assert r_decisions(plan)["Spread"] == ("miss", "no children")


@pytest.mark.asyncio
async def test_a_list_step_declaring_a_served_input_key_misses_at_run_time() -> None:
    """A keyed list step takes its key from an input the store serves, but its
    records are what it emits, so the store cannot say them without running it."""
    workflow = w_named(
        "list-key",
        [
            {
                "id": "Grow",
                "op": "LambdaOp",
                "inputs": ["Rows"],
                "mode": "list",
                "fn_name": "grow",
                "code": "def grow(c):\n    return list(c[0])\n",
                "key": {"node": "Rows", "path": "id"},
            }
        ],
        {"Rows": ['{"id": "a"}', '{"id": "b"}']},
        [{"name": "out", "ref": "Grow"}],
    )
    graph = w_runtime_graph(workflow)
    storage = InMemoryJobStorage()
    await r_run(storage, workflow, {"Grow": [["x"]]}, "req-1")
    plan, _ = r_planned(storage, graph)
    assert r_decisions(plan)["Grow"] == ("miss", "records decided at run time")


@pytest.mark.asyncio
async def test_a_stored_list_read_whole_by_a_non_python_op_is_refused() -> None:
    """A completion reads a stored list step's whole output, which no scalar value
    fills in place, so the step stays dispatched rather than served."""
    workflow = w_named(
        "whole-ref",
        [
            {
                "id": "Tag",
                "op": "LambdaOp",
                "inputs": ["Rows"],
                "mode": "row",
                "fn_name": "tag",
                "code": "def tag(c):\n    return c[0]\n",
                "key": {"node": "Rows", "path": "id"},
            },
            {
                "id": "Fold",
                "op": "LambdaOp",
                "inputs": ["Tag"],
                "mode": "list",
                "fn_name": "fold",
                "code": "def fold(c):\n    return list(c[0])\n",
            },
            {
                "id": "Look",
                "op": "LLMCompletionOp",
                "inputs": ["Fold"],
                "config": {"model": "m"},
                "prompt": "Fold",
            },
        ],
        {"Rows": ['{"id": "a"}', '{"id": "b"}']},
        [{"name": "out", "ref": "Look"}],
    )
    graph = w_runtime_graph(workflow)
    storage = InMemoryJobStorage()
    await r_run(
        storage,
        workflow,
        {
            "Tag": [{"id": "a"}, {"id": "b"}],
            "Fold": [["x"]],
            "Look": ["y"],
        },
        "req-1",
    )
    plan, _ = r_planned(storage, graph)
    assert r_decisions(plan)["Fold"] == ("miss", "read by a non-literal op")


@pytest.mark.asyncio
async def test_a_held_record_is_registered_without_a_store_read() -> None:
    """A demoted hit is dispatched: the plan's entries register its records with
    no read, while a record this run drew otherwise reads once and forks."""
    graph = r_chat_graph(r_BASE_ROWS)
    join, mark = r_node(graph, "Join"), r_node(graph, "Mark")
    node = graph.nodes[join]
    read = {"seeds": NodeRead(node=mark, path="value.items.value")}
    graph.nodes[join] = node.model_copy(
        update={"data_spec": node.data_spec.model_copy(update=read)}
    )
    storage = r_CountingStorage()
    items = {"Mark": [{"output": str(n), "value": n} for n in (7, 9)]}
    await r_run(storage, _FOUR_OPS, {"Join": []}, "req-1", graph=graph, items=items)
    plan, dispatched = r_planned(storage, graph)
    held = {e.address.record: e for e in plan.held.values() if e.address.op == "Mark"}
    assert r_decisions(plan)["Mark"] == ("miss", "read by dispatched 'Join'")
    storage.read_threads.clear()
    await r_run(
        storage,
        graph,
        {"Mark": [7, 10], "Join": ["A", "B"]},
        "req-2",
        graph=dispatched,
        served=served_records(plan),
        held=plan.held,
    )
    assert entry_object_name(held["a"].digest) not in storage.read_threads
    assert entry_object_name(held["b"].digest) in storage.read_threads
    index = read_index(storage, "req-2")
    assert index is not None
    forked = {row.record: row.digest for row in index.entries if row.op == "Mark"}
    assert forked["a"] == held["a"].digest and forked["b"] != held["b"].digest


k_JOINED = """\
name: keys
ops:
  - {id: Trials, op: DataRetrievalOp, data_spec: {type: lumid, mode: sql,
     template: "SELECT nctid, title FROM trials ORDER BY nctid", key: {column: nctid}}}
  - {id: Extra, op: DataOp, data: ['{"nctid": "N1"}']}
  - {id: Merge, op: JoinOp, inputs: [Trials, Extra], by: nctid}
outputs:
  - {name: merged, ref: Merge}
"""

k_COMPOSITE = """\
name: composite
ops:
  - {id: T, op: DataRetrievalOp, data_spec: {type: lumid, mode: sql, key: {column: tid},
     template: "SELECT tid, nctid, arm FROM trials ORDER BY tid"}}
  - {id: E, op: DataRetrievalOp, data_spec: {type: lumid, mode: sql, key: {column: rid},
     template: "SELECT rid, nctid, arm, score FROM scores ORDER BY rid"}}
  - {id: L, op: DataOp, data: %s}
  - {id: M, op: JoinOp, inputs: [T, E, L], by: [nctid, arm]}
outputs:
  - {name: merged, ref: M}
"""

k_BROADCAST = """\
name: broadcast
inputs: {Docs: %s, Extra: %s}
ops:
  - {id: D, op: LambdaOp, inputs: [Docs], mode: row, fn_name: read,
     code: "lambda c: json.loads(c[0])"}
  - {id: E, op: LambdaOp, inputs: [Extra], mode: row, fn_name: read,
     code: "lambda c: json.loads(c[0])"}
  - {id: M, op: JoinOp, inputs: [D, E], by: %s, cardinality: one_to_many,
     row_key: %s}
outputs: [{name: merged, ref: M}]
"""

k_UNKEYED = """\
name: unkeyed
ops:
  - id: Trials
    op: DataRetrievalOp
    data_spec: {type: lumid, mode: sql,
     template: SELECT nctid FROM trials ORDER BY nctid}
outputs:
  - {name: rows, ref: Trials}
"""

k_GROUPED = """\
name: groups
inputs: {K: ["a"]}
ops:
  - {id: Pairs, op: LambdaOp, inputs: [K], mode: list, fn_name: p, code: "lambda c: c"}
  - {id: Rank, op: LambdaOp, inputs: [Pairs], mode: reduce, by: patient,
     fn_name: r, code: "lambda rows: rows"}
  - {id: Count, op: LambdaOp, inputs: [Rank], mode: row, fn_name: c,
     code: "lambda row: row"}
outputs: [{name: counted, ref: Count}]
"""

k_LITERAL_GROUPS = """\
name: literal
inputs: {K: %s}
ops:
  - {id: Rank, op: LambdaOp, inputs: [K], mode: reduce, by: id, fn_name: rank,
     code: "def rank(rows): return [r['id'] for r in rows]"}
outputs:
  - {name: ranked, ref: Rank}
"""

k_ROWS = [
    {"nctid": "N1", "title": "aspirin"},
    {"nctid": "N2", "title": "statins"},
]

k_PAIRS = [
    {"patient": "p1", "trial": "t1"},
    {"patient": "p1", "trial": "t2"},
    {"patient": "p2", "trial": "t1"},
]

k_GROUPS = [
    {"output": ["t1", "t2"], "key": "p1", "members": [0, 1]},
    {"output": ["t1"], "key": "p2", "members": [2]},
]


def k_graph(text: str) -> tuple[Any, dict[str, str]]:
    """The runtime graph and each declared op's runtime node id."""
    spec = next(iter(parse_yaml_payload(text).values()))
    runtime = RuntimeGraphBuilder().build(
        Graph.from_entries(spec).compile(**spec.inputs), store_records=True
    )
    return runtime, {name: node_id for node_id, name in runtime.op_names.items()}


def k_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    columns: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        for name, value in row.items():
            columns.setdefault(name, {})[str(index)] = value
    return {"table": {"df": json.dumps(columns)}}


def k_items(*rows: Any) -> dict[str, Any]:
    """A task's items, one output per row."""
    return {"items": [{"output": row} for row in rows]}


def k_rows_text(rows: list[dict[str, Any]]) -> str:
    """Rows as the JSON text a workflow-input literal carries."""
    return repr([json.dumps(row) for row in rows])


async def k_write(
    built: tuple[Any, dict[str, str]], tasks: dict[str, Any], run: str = "req-1"
) -> InMemoryJobStorage:
    graph, node_of = built
    storage = InMemoryJobStorage()
    await RecordWriter(
        storage=storage, enabled=True, logger=logging.getLogger("test.keys")
    ).write(
        job_id=run,
        member_job_ids=[run],
        round_number=0,
        runtime_graph=graph,
        node_task_map={node_of[op]: f"task-{node_of[op]}-{run}" for op in tasks},
        results={f"task-{node_of[op]}-{run}": value for op, value in tasks.items()},
    )
    return storage


def k_entries(storage: InMemoryJobStorage, run: str = "req-1") -> list[RecordEntry]:
    index = read_index(storage, run)
    assert index is not None
    found = [read_entry(storage, item.digest) for item in index.entries]
    return [entry for entry in found if entry is not None]


def k_records(entries: list[RecordEntry], op: str) -> dict[str, RecordEntry]:
    """One op's keyed entries by key."""
    return {
        entry.address.record: entry
        for entry in entries
        if entry.address.op == op and entry.address.record is not None
    }


async def k_records_of(
    built: tuple[Any, dict[str, str]],
    tasks: dict[str, Any],
    op: str,
    run: str = "req-1",
) -> dict[str, RecordEntry]:
    """One op's entries from a fresh write of ``tasks``."""
    return k_records(k_entries(await k_write(built, tasks, run), run), op)


@pytest.mark.asyncio
async def test_an_unkeyed_retrieval_is_versioned_by_its_value() -> None:
    """An unkeyed retrieval is one whole-op record versioned by its value."""
    entries = k_entries(
        await k_write(k_graph(k_UNKEYED), {"Trials": {"items": [k_table(k_ROWS)]}})
    )
    (entry,) = [e for e in entries if e.address.op == "Trials"]
    assert entry.address.record is None
    assert entry.versions.value_version == entry.value_digest


@pytest.mark.asyncio
async def test_a_keyed_retrieval_writes_one_entry_per_key() -> None:
    """A keyed retrieval writes one entry per row key, stable across runs."""
    graph = k_graph(k_JOINED)
    first = await k_records_of(
        graph, {"Trials": {"items": [k_table(k_ROWS)]}}, "Trials"
    )
    again = await k_records_of(
        graph, {"Trials": {"items": [k_table(k_ROWS)]}}, "Trials", "req-2"
    )
    assert sorted(first) == ["N1", "N2"]
    assert all(entry.versions.unversioned for entry in first.values())
    assert {k: e.digest for k, e in first.items()} == {
        k: e.digest for k, e in again.items()
    }
    amended = await k_records_of(
        graph,
        {"Trials": {"items": [k_table([k_ROWS[0], {"nctid": "N2", "title": "s!"}])]}},
        "Trials",
    )
    assert amended["N1"].digest == first["N1"].digest
    assert amended["N2"].digest != first["N2"].digest


@pytest.mark.asyncio
async def test_a_join_reads_each_further_input_at_its_own_join_key() -> None:
    """Each further input is read at its own row for the output's ``by`` values."""
    trials = [
        {"tid": "t1", "nctid": "N1", "arm": "a"},
        {"tid": "t2", "nctid": "N1", "arm": "b"},
        {"tid": "t3", "nctid": "N2", "arm": "a"},
    ]
    scores = [
        {"rid": "r9", "nctid": "N1", "arm": "b", "score": 4},
        {"rid": "r8", "nctid": "N1", "arm": "a", "score": 3},
        {"rid": "r7", "nctid": "N2", "arm": "a", "score": 7},
    ]
    notes = [{"nctid": "N1", "arm": "a", "note": "x"}, {"nctid": "N2", "arm": "a"}]
    merged = [{**row, "score": score} for row, score in zip(trials, (3, 4, 7))]

    async def stored(
        extra: list[dict[str, Any]], note_rows: list[dict[str, Any]], run: str
    ) -> dict[str, RecordEntry]:
        return await k_records_of(
            k_graph(k_COMPOSITE % k_rows_text(note_rows)),
            {
                "T": {"items": [k_table(trials)]},
                "E": {"items": [k_table(extra)]},
                "M": k_items(*merged),
            },
            "M",
            run,
        )

    base = await stored(scores, notes, "req-1")
    assert sorted(base) == ['["N1","a"]', '["N1","b"]', '["N2","a"]']
    amended = [{**scores[0], "score": 9}, *scores[1:]]
    after = await stored(amended, notes, "req-2")
    assert [key for key in base if after[key].digest != base[key].digest] == [
        '["N1","b"]'
    ]
    noted = await stored(scores, [{**notes[0], "note": "z"}, notes[1]], "req-3")
    assert [key for key in base if noted[key].digest != base[key].digest] == [
        '["N1","a"]'
    ]
    reversed_ = await stored(scores, notes[::-1], "req-4")
    assert all(reversed_[key].digest == base[key].digest for key in base)
    rows_of = {row["rid"]: row for row in amended}
    assert after['["N1","b"]'].input_digests[1] == digest_of({"value": rows_of["r9"]})
    assert after['["N1","b"]'].input_values[1] == digest_of(rows_of["r9"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("by", "row_key", "docs", "extra", "keys"),
    [
        (
            "doc",
            "[doc, id]",
            [{"id": 1, "doc": "a"}, {"id": 2, "doc": "a"}],
            [{"doc": "a", "n": 1}],
            ['["a",1]', '["a",2]'],
        ),
        (
            "[unit]",
            "[unit, rid]",
            [
                {"unit": "u1", "rid": "r1"},
                {"unit": "u1", "rid": "r2"},
                {"unit": "u2", "rid": "r3"},
            ],
            [{"unit": "u1", "total": 30}, {"unit": "u2", "total": 3}],
            ['["u1","r1"]', '["u1","r2"]', '["u2","r3"]'],
        ),
    ],
    ids=["one-path", "composite"],
)
async def test_a_broadcast_join_keys_each_row_by_its_row_key(
    by: str, row_key: str, docs: list[dict[str, Any]], extra: list[Any], keys: list[str]
) -> None:
    """Rows of one ``by`` value stay apart: each is one record at its row_key."""
    entries = await k_records_of(
        k_graph(k_BROADCAST % (k_rows_text(docs), k_rows_text(extra), by, row_key)),
        {"D": k_items(*docs), "M": k_items(*docs)},
        "M",
    )
    assert sorted(entries) == keys
    assert len({entry.digest for entry in entries.values()}) == len(keys)


@pytest.mark.asyncio
async def test_a_reduce_group_names_its_members_and_feeds_a_lambda() -> None:
    """A reduce group is its ``by`` value and names the members it read."""
    graph = k_graph(k_GROUPED)
    tasks = {
        "Pairs": k_items(*k_PAIRS),
        "Rank": {"items": k_GROUPS},
        "Count": k_items({"n": 2}, {"n": 1}),
    }
    stored = await k_records_of(graph, tasks, "Rank")
    assert [(key, len(set(entry.member_keys))) for key, entry in stored.items()] == [
        ("p1", 2),
        ("p2", 1),
    ]
    assert sorted(await k_records_of(graph, tasks, "Count")) == ["p1", "p2"]


@pytest.mark.asyncio
async def test_a_refused_duplicate_key_batch_stores_nothing() -> None:
    """Two drafts sharing a key are refused before either is saved, so the store
    holds no record a later run could probe."""
    graph, node_of = k_graph(k_LITERAL_GROUPS % k_rows_text([{"id": 1}, {"id": "1"}]))
    results = {
        "Rank": {
            "items": [
                {"output": [1], "key": 1, "members": [0]},
                {"output": [2], "key": "1", "members": [1]},
            ]
        }
    }
    storage = InMemoryJobStorage()
    with pytest.raises(ValueError, match="two records under key '1'"):
        await RecordWriter(
            storage=storage, enabled=True, logger=logging.getLogger("test.keys")
        ).write(
            job_id="req-1",
            member_job_ids=["req-1"],
            round_number=0,
            runtime_graph=graph,
            node_task_map={node_of["Rank"]: "task"},
            results={"task": results["Rank"]},
        )
    assert storage._blobs == {}


@pytest.mark.asyncio
async def test_an_identical_repeated_key_is_one_record_not_a_clash() -> None:
    """A node that emits the same keyed record twice stores it once: a repeat with
    the same value is one record written twice, not two records under one key."""
    graph, node_of = k_graph(k_LITERAL_GROUPS % k_rows_text([{"id": 1}, {"id": "1"}]))
    same = {"output": [1], "key": 1, "members": [0]}
    storage = InMemoryJobStorage()
    await RecordWriter(
        storage=storage, enabled=True, logger=logging.getLogger("test.keys")
    ).write(
        job_id="req-1",
        member_job_ids=["req-1"],
        round_number=0,
        runtime_graph=graph,
        node_task_map={node_of["Rank"]: "task"},
        results={"task": {"items": [same, {**same, "key": "1"}]}},
    )
    index = read_index(storage, "req-1")
    assert index is not None
    assert [(row.op, row.record) for row in index.entries] == [("Rank", "1")]


@pytest.mark.asyncio
async def test_a_refused_two_node_batch_stores_nothing() -> None:
    """A key clash in the second node refuses the batch before any node is
    committed, so the first node's entries never reach the store and a fresh
    plan serves nothing."""
    pairs: list[dict[str, Any]] = [
        {"pair": "a", "patient": 1, "trial": "t1"},
        {"pair": "b", "patient": "1", "trial": "t2"},
    ]
    storage = InMemoryJobStorage()
    built = m_graph(m_GROUPED, K=pairs)
    with pytest.raises(ValueError, match="two records under key '1'"):
        await m_write(
            storage,
            built,
            {
                "Pairs": m_outputs(m_pairs(pairs)),
                "Rank": [
                    {"output": ["t1"], "key": 1, "members": [0]},
                    {"output": ["t2"], "key": "1", "members": [1]},
                ],
            },
        )
    assert storage._blobs == {}
    assert m_rows(m_plan(storage, m_graph(m_GROUPED, K=pairs))["Pairs"]) == [
        ("a", "miss", "no entry"),
        ("b", "miss", "no entry"),
    ]


m_LOG = logging.getLogger("test.membership")

m_PAIRS = [
    {"pair": "p1t1", "patient": "p1", "trial": "t1"},
    {"pair": "p1t2", "patient": "p1", "trial": "t2"},
    {"pair": "p2t1", "patient": "p2", "trial": "t1"},
]
m_RANKED = [
    {"output": ["t1", "t2"], "key": "p1", "members": [0, 1]},
    {"output": ["t1"], "key": "p2", "members": [2]},
]
m_PAIRS_OP = """\
  - {id: Pairs, op: LambdaOp, inputs: [K], mode: row, fn_name: p,
     key: {node: K, path: pair}, code: "lambda row: json.loads(row[0])"}"""

m_GROUPED = f"""\
name: groups
inputs: {{K: []}}
ops:
{m_PAIRS_OP}
  - {{id: Rank, op: LambdaOp, inputs: [Pairs], mode: reduce, by: patient,
     fn_name: r, code: "lambda rows: rows"}}
outputs: [{{name: ranked, ref: Rank}}]
"""

m_JOIN = """\
name: joined
inputs: {Docs: []}
ops:
  - {id: D, op: LambdaOp, inputs: [Docs], mode: row, fn_name: r,
     key: {node: Docs, path: id}, code: "lambda row: json.loads(row[0])"}
  - {id: X, op: DataOp, data: ['{"id": "a", "v": 1}', '{"id": "b", "v": 1}']}
  - {id: M, op: JoinOp, inputs: [D, X], by: id}
outputs: [{name: merged, ref: M}]
"""

m_PYTHON_IMAGE = """\
name: imaged
inputs: {K: []}
ops:
  - {id: Pairs, op: LambdaOp, inputs: [K], mode: row, fn_name: p,
     key: {node: K, path: pair}, code: "lambda row: json.loads(row[0])",
     image: %s}
  - {id: Rank, op: LambdaOp, inputs: [Pairs], mode: row, fn_name: r,
     code: "lambda row: json.loads(row[0])"}
  - {id: Summary, op: LambdaOp, inputs: [Rank], mode: row, fn_name: s,
     code: "lambda row: json.loads(row[0])"}
outputs: [{name: summary, ref: Summary}]
"""

m_BROADCAST = """\
name: broadcast
inputs: {Docs: []}
ops:
  - {id: D, op: LambdaOp, inputs: [Docs], mode: row, fn_name: r,
     key: {node: Docs, path: id}, code: "lambda row: json.loads(row[0])"}
  - {id: E, op: DataOp, data: ['{"unit": "u1", "n": 1}']}
  - {id: M, op: JoinOp, inputs: [D, E], by: unit, cardinality: one_to_many,
     row_key: [unit, id]}
outputs: [{name: merged, ref: M}]
"""

m_DOCS = [{"id": "a"}, {"id": "b"}]


def m_graph(text: str, **rows: list[dict[str, Any]]) -> tuple[Any, dict[str, str]]:
    """The runtime graph over each input's rows and each op name's node id."""
    spec = next(iter(parse_yaml_payload(text).values()))
    values = {name: [json.dumps(r) for r in items] for name, items in rows.items()}
    runtime = RuntimeGraphBuilder().build(
        Graph.from_entries(spec).compile(**values), store_records=True
    )
    return runtime, {name: node for node, name in runtime.op_names.items()}


async def m_write(
    storage: InMemoryJobStorage,
    built: tuple[Any, dict[str, str]],
    items: dict[str, Any],
) -> None:
    """Write one job's finished nodes, each op's already-shaped task items."""
    graph, node_of = built
    await RecordWriter(storage=storage, enabled=True, logger=m_LOG).write(
        job_id="req-1",
        member_job_ids=["req-1"],
        round_number=0,
        runtime_graph=graph,
        node_task_map={node_of[name]: f"task-{name}" for name in items},
        results={f"task-{name}": {"items": rows} for name, rows in items.items()},
    )


def m_plan(storage: InMemoryJobStorage, built: tuple[Any, dict[str, str]]) -> Any:
    """Each op's decision on a fresh job over ``built``."""
    plan, _ = ReusePlanner(storage=storage, logger=m_LOG).plan(
        runtime_graph=built[0], round_number=0, job_id="req-2"
    )
    return {decision.op: decision for decision in plan.decisions}


def m_rows(decision: Any) -> list[tuple[str | None, str, str | None]]:
    """Each record's key, decision and reason, as the report lists them."""
    return [(row.record, row.decision, row.reason) for row in decision.outcomes]


def m_pairs(rows: list[dict[str, Any]]) -> list[str]:
    return [json.dumps(row) for row in rows]


def m_outputs(values: list[Any]) -> list[dict[str, Any]]:
    """Each value as a task item carrying it under ``output``."""
    return [{"output": value} for value in values]


def test_a_deleted_member_misses_only_its_group() -> None:
    """Dropping one pair's row misses its group and leaves the other group served."""
    storage = InMemoryJobStorage()
    asyncio.run(
        m_write(
            storage,
            m_graph(m_GROUPED, K=m_PAIRS),
            {"Pairs": m_outputs(m_pairs(m_PAIRS)), "Rank": m_RANKED},
        )
    )
    kept = [row for row in m_PAIRS if row["pair"] != "p1t2"]
    ranked = m_plan(storage, m_graph(m_GROUPED, K=kept))["Rank"]
    assert m_rows(ranked) == [("p1", "miss", "membership changed"), ("p2", "hit", None)]


def test_an_added_row_misses_alone_and_a_dependent_names_its_cause() -> None:
    """A row this run added misses alone; the join above it names the cause it
    missed for, so a reader sees why the chain ran."""
    storage = InMemoryJobStorage()
    asyncio.run(
        m_write(
            storage,
            m_graph(m_JOIN, Docs=[{"id": "a"}]),
            {
                "D": m_outputs([json.dumps({"id": "a", "v": 1})]),
                "M": m_outputs([{"id": "a", "v": 1}]),
            },
        )
    )
    outcomes = m_plan(storage, m_graph(m_JOIN, Docs=m_DOCS))
    assert m_rows(outcomes["D"]) == [("a", "hit", None), ("b", "miss", "no entry")]
    assert m_rows(outcomes["M"]) == [(None, "miss", "upstream miss: no entry")]
    assert outcomes["D"].records == 1


def test_a_changed_op_image_misses_its_records_and_every_dependent() -> None:
    """A standalone task's declared image is the version its records ran with, so
    a different image misses those records with ``version changed``, and each
    dependent, however deep, names that same cause rather than ``upstream miss``."""
    storage = InMemoryJobStorage()
    asyncio.run(
        m_write(
            storage,
            m_graph(m_PYTHON_IMAGE % "ghcr.io/x/py:one", K=m_PAIRS),
            {
                "Pairs": m_outputs(m_pairs(m_PAIRS)),
                "Rank": m_outputs(m_pairs(m_PAIRS)),
                "Summary": m_outputs(m_pairs(m_PAIRS)),
            },
        )
    )
    outcomes = m_plan(storage, m_graph(m_PYTHON_IMAGE % "ghcr.io/x/py:two", K=m_PAIRS))
    assert m_rows(outcomes["Pairs"]) == [
        ("p1t1", "miss", "version changed"),
        ("p1t2", "miss", "version changed"),
        ("p2t1", "miss", "version changed"),
    ]
    assert m_rows(outcomes["Rank"]) == [
        (None, "miss", "upstream miss: version changed")
    ]
    assert m_rows(outcomes["Summary"]) == [
        (None, "miss", "upstream miss: version changed")
    ]


def test_a_row_key_join_hits_each_of_its_rows_on_the_next_run() -> None:
    """A join whose record key is its ``row_key`` looks its further inputs up by
    its ``by`` key, as its writer does, so a rerun hits every row."""
    storage = InMemoryJobStorage()
    docs = [{"id": "a", "unit": "u1"}, {"id": "b", "unit": "u1"}]
    built = m_graph(m_BROADCAST, Docs=docs)
    asyncio.run(
        m_write(
            storage,
            built,
            {
                "D": m_outputs(m_pairs(docs)),
                "M": m_outputs([{**row, "n": 1} for row in docs]),
            },
        )
    )
    assert m_rows(m_plan(storage, built)["M"]) == [
        ('["u1","a"]', "hit", None),
        ('["u1","b"]', "hit", None),
    ]


def test_a_corrupt_address_object_raises_instead_of_reading_as_absent() -> None:
    """An address object that does not parse is a fault, not a missing pointer,
    so a probe raises rather than reporting the record as never written."""
    storage = InMemoryJobStorage()
    storage.save_blob(
        address_object_name("scope", "p1", 0), b"not json", "application/json"
    )
    with pytest.raises(ValueError):
        read_address_entry(storage, "scope", "p1", 0)


c_TAG = {
    "id": "Tag",
    "op": "LambdaOp",
    "inputs": ["Rows"],
    "mode": "row",
    "fn_name": "tag",
    "code": "def tag(c):\n    return {'id': c[0]['id'], 't': c[0]['t'].upper()}\n",
    "key": {"node": "Rows", "path": "id"},
}
c_COMPLETION = {
    "id": "Ask",
    "op": "LLMCompletionOp",
    "inputs": ["Tag"],
    "config": {"model": "m", "temperature": 0},
    "prompt": "Tag",
    "key": {"node": "Tag", "path": "id"},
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
c_HOSTED = {
    **c_CHAT,
    "config": {
        "model": "m",
        "temperature": 0,
        "api": {"url": "http://llm", "authorization": "tok"},
    },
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


def c_node(graph: Any, name: str) -> str:
    """The runtime node an op name lowered to."""
    return next(node for node, op in graph.op_names.items() if op == name)


def c_runs(c_worker: c_Worker, before: int, nodes: Sequence[str]) -> dict[str, int]:
    """How many sub-runs since ``before`` held each node."""
    subs = c_worker.submissions[before:]
    return {node: sum(1 for sub in subs if node in sub) for node in nodes}


def _index_keys(
    storage: InMemoryJobStorage, job_id: str
) -> list[tuple[str, str | None]]:
    """One job index's (op, record) rows, so a test reads what it listed."""
    index = read_index(storage, job_id)
    assert index is not None
    return [(row.op, row.record) for row in index.entries]


def c_keys(storage: InMemoryJobStorage, job_id: str) -> dict[tuple[str, Any], str]:
    """Every record one job stored, addressed by op name and record key."""
    index = read_index(storage, job_id)
    assert index is not None
    return {(entry.op, entry.record): entry.digest for entry in index.entries}


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [c_CHAT, c_HOSTED, c_COMPLETION])
async def test_a_partial_model_cycle_keeps_every_live_record(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    job_storage: InMemoryJobStorage,
    c_worker: c_Worker,
    model: dict[str, Any],
) -> None:
    """A keyed chat, hosted chat or completion serves its unchanged rows: run 2
    computes only the changed row and merges it back, run 3 hits every op and
    dispatches nothing, and the reader's output equals a full run's."""
    ops = [c_TAG, model, c_AFTER]

    async def once(rows: list[dict[str, Any]], request_id: str, reuse: bool = True):
        return await c_run(c_workflow(ops, rows, "After"), request_id, reuse=reuse)

    await once(c_ROWS, "req-1")
    first = c_keys(job_storage, "req-1")
    outputs = await once(c_AMENDED, "req-2")
    assert c_reasons(outputs)["Ask"] == ("miss", "partial records"), c_reasons(outputs)
    stored = c_keys(job_storage, "req-2")
    assert stored["Ask", "a"] == first["Ask", "a"]
    assert stored["Ask", "b"] != first["Ask", "b"]
    assert {record for op, record in stored if op == "After"} == {"a", "b"}
    assert (
        outputs["flat_outputs"]
        == (await once(c_AMENDED, "req-full", False))["flat_outputs"]
    )
    submitted = len(c_worker.submissions)
    again = await once(c_AMENDED, "req-3")
    assert [d.decision for d in again["reuse_decisions"]] == ["hit"] * 3
    assert c_worker.submissions[submitted:] == []


@pytest.mark.asyncio
async def test_a_chats_key_resolves_through_its_pass_through_step(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A chat that inherits its key reads a served producer through a generated
    pass-through step. The writer keys that step's producer, so the chat stores
    one record per key rather than one whole record."""
    inheriting = {k: v for k, v in c_CHAT.items() if k != "key"}
    reworded = {**inheriting, "rowwise_template": "{v}?"}
    await c_run(c_workflow([c_TAG, inheriting, c_AFTER], c_ROWS, "After"), "req-1")
    graph = c_workflow([c_TAG, reworded, c_AFTER], c_ROWS, "After")
    plan, _ = r_planned(job_storage, graph)
    ask = c_node(graph, "Ask")
    dispatched = without_hits(graph, plan)
    wave = [ask]
    kept = _with_generated(dispatched, plan, wave)
    kept = _with_between_steps(dispatched, kept, plan)
    level = _sub_graph(dispatched, kept)
    level.record_keys.clear()
    results = {
        f"task-{node}": {
            "items": (
                [{"output": value, "value": value} for value in ("A", "B")]
                if node == ask
                else []
            )
        }
        for node in level.node_order
    }
    storage = InMemoryJobStorage()
    written = await RecordWriter(storage=storage, enabled=True, logger=w_LOG).write(
        job_id="req-2",
        member_job_ids=["req-2"],
        round_number=0,
        runtime_graph=level,
        node_task_map={node: f"task-{node}" for node in level.node_order},
        results=results,
        served=writer_records(plan, {}),
        alias=_generated_steps(plan),
        deferred=True,
    )
    records = [entry.address.record for entry in written[ask]]
    assert records == ["a", "b"], records


def test_a_levels_writer_receives_a_re_ran_reads_records() -> None:
    """A level's writer is handed the reads this run re-ran beside the store's hits,
    so it names such a row by the value returned, as the storing run did."""
    runtime = w_runtime_graph(_RAG)
    read = next(
        node for node, op in runtime.nodes.items() if op.task_type != "inference"
    )
    content = {
        read: NodeRecords(
            keyed=False,
            values=[{"content": ["state"]}],
            keys=[None],
            content=True,
        )
    }
    served = _served_for_level(ReusePlan(), {}, runtime, content)
    assert served[read] is content[read]


@pytest.mark.asyncio
async def test_a_reduce_over_a_served_list_mode_op_hits_its_groups(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A reduce over a list-mode producer the store answers whole groups that
    producer's rows, so an identical rerun hits its groups instead of reporting
    'unkeyed row'."""
    grow = {
        "id": "Grow",
        "op": "LambdaOp",
        "inputs": ["Tag"],
        "mode": "list",
        "fn_name": "grow",
        "code": (
            "def grow(c):\n" "    return [{'id': r['id'], 'v': r['t']} for r in c[0]]\n"
        ),
    }
    fold = {
        "id": "Fold",
        "op": "LambdaOp",
        "inputs": ["Grow"],
        "mode": "reduce",
        "by": "id",
        "fn_name": "fold",
        "code": "def fold(rows):\n    return [dict(r) for r in rows]\n",
    }
    ops: list[dict[str, Any]] = [c_TAG, grow, fold]
    await c_run(c_workflow(ops, c_ROWS, "Fold"), "req-1")
    again = await c_run(c_workflow(ops, c_ROWS, "Fold"), "req-2")
    assert c_reasons(again)["Fold"] == ("hit", None), c_reasons(again)
    assert read_index(job_storage, "req-2") is not None


@pytest.mark.asyncio
async def test_a_refused_key_clash_reaches_the_job(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A key clash refuses the store write but not the job: the job's results
    stand and its response names the op, key and round, so the submitter
    learns reuse is off and the job stays out of the lineage."""
    clash = {**c_TAG, "code": "def tag(c):\n    return {'id': 'k1', 't': c[0]['t']}\n"}
    graph = c_workflow([clash, c_CHAT, c_AFTER], c_ROWS, "After")
    outputs = await c_run(graph, "req-1")
    assert outputs["flat_outputs"], "the job still produced its results"
    refusals = {(row.op, row.record, row.round) for row in outputs["store_refusals"]}
    assert refusals == {("Tag", "k1", 0)}, refusals
    assert all(
        "two records under key 'k1'" in row.reason for row in outputs["store_refusals"]
    )
    assert read_index(job_storage, "req-1") is None


@pytest.mark.asyncio
async def test_a_row_step_below_a_partly_served_chat_is_placed_per_record(
    c_run: Callable[..., Awaitable[dict[str, Any]]], c_worker: c_Worker
) -> None:
    """A keyed row step directly below a partly served chat serves its unchanged
    row and computes only the changed one, as the chat does."""
    ops: list[dict[str, Any]] = [c_TAG, c_CHAT, c_AFTER]
    await c_run(c_workflow(ops, c_ROWS, "After"), "req-1")
    outputs = await c_run(c_workflow(ops, c_AMENDED, "After"), "req-2")
    (after,) = [d for d in outputs["reuse_decisions"] if d.op == "After"]
    assert after.decision == "miss", after
    assert {outcome.record: outcome.decision for outcome in after.outcomes} == {
        "a": "hit",
        "b": "miss",
    }


@pytest.mark.asyncio
async def test_a_generated_step_lands_on_a_cpu_worker(
    c_run: Callable[..., Awaitable[dict[str, Any]]], c_worker: c_Worker
) -> None:
    """A partial chat's generated steps land on the CPU worker whose nodes the
    store answered, while the chat keeps its GPU worker."""
    await c_run(c_workflow([c_TAG, c_CHAT], c_ROWS, "Ask"), "req-1")
    graph = c_workflow([c_TAG, c_CHAT], c_AMENDED, "Ask")
    ask = c_node(graph, "Ask")
    split = {"gpu": [ask], "cpu": [node for node in graph.nodes if node != ask]}
    await c_run(graph, "req-2", split, {"gpu"})
    selected = c_worker.specs[-1]["metadata"]["annotations"]["schedule_hint"][
        "selected_worker"
    ]["selected"]
    generated = [
        node for node in selected if "/pass/" in node or node.endswith("/merge")
    ]
    assert generated, selected
    assert all(selected[node] == ["cpu"] for node in generated), selected
    assert selected[ask] == ["gpu"], selected[ask]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ops", "reason"),
    [
        ([c_TAG, c_COMPLETION], "value not servable"),
        ([c_TAG, {**c_TAG, "id": "Ask"}], "partial records"),
        (
            [c_TAG, c_CHAT, {**c_COMPLETION, "id": "Ask2", "inputs": ["Ask"]}],
            "value not servable",
        ),
    ],
)
async def test_a_partly_served_output_runs_under_its_own_id(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    ops: list[dict[str, Any]],
    reason: str,
) -> None:
    """A python output step keeps its own id and partial run; a completion output
    runs in full."""
    out = ops[-1]["id"]
    await c_run(c_workflow(ops, c_ROWS, out), "req-1")
    before = len(c_worker.submissions)
    outputs = await c_run(c_workflow(ops, c_AMENDED, out), "req-2")
    assert c_reasons(outputs)[out] == ("miss", reason), c_reasons(outputs)
    ((node, (_, name)),) = outputs["output_node_map"].items()
    assert name == "out" and not node.endswith("/merge"), node
    assert sum(1 for sub in c_worker.submissions[before:] if node in sub) == 1
    if ops[-1]["op"] != "LambdaOp":
        assert outputs["chat_histories"][node] == [
            [{"role": "user", "content": "x"}, {"role": "assistant", "content": t}]
            for t in outputs["flat_outputs"][node]
        ]


c_CFGSTEP = {
    "id": "Cfg",
    "op": "LambdaOp",
    "inputs": ["Config"],
    "mode": "row",
    "fn_name": "cfg",
    "code": "def cfg(c):\n    return {'id': 'shared', 'v': c[0]}\n",
}
_CFG: dict[str, tuple[dict[str, Any], list[str], str, str]] = {
    "broadcast": (c_CFGSTEP, ['"shared"'], "items.output.v", '"shared"'),
    "whole_op": (
        {
            **c_CFGSTEP,
            "mode": "list",
            "code": (
                "def cfg(c):\n    import json\n"
                "    return [json.loads(v) for v in c[0]]\n"
            ),
        },
        ['"x"', '"y"'],
        "items.output",
        "y",
    ),
}
"""The ``Cfg`` step beside the chat's row column: its input, its ``items`` path and
the value the changed row reads. A rowwise step keyed on one input value
stores one entry that broadcasts; a list-mode step stores its whole row list."""


c_ASK_Y = {**c_CHAT, "id": "AskY", "rowwise_template": "{v}-y"}
c_BOTH = {**c_AFTER, "id": "Both", "inputs": ["AskX", "AskY"]}
c_SPLIT = {
    "id": "Split",
    "op": "LambdaOp",
    "inputs": ["Tag"],
    "mode": "expand",
    "fn_name": "split",
    "code": "lambda c: [{'id': c[0]['id'] + str(i), 'n': i} for i in range(2)]",
}


@pytest.mark.asyncio
async def test_a_join_over_an_unkeyed_expand_stores_whole_join_rows(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """An expand over an unkeyed parent keeps no per-row keys, so its join's rows
    carry their own ``by`` values; the storing run keeps the expand's one
    whole-op record beside one entry per join row and does not crash."""
    ops = [
        {
            "id": "Spread",
            "op": "LambdaOp",
            "inputs": ["Rows"],
            "mode": "expand",
            "fn_name": "spread",
            "code": "def spread(c):\n"
            "    return [{'id': c[0]['id'] + str(i)} for i in range(2)]\n",
        },
        {
            "id": "Side",
            "op": "LambdaOp",
            "inputs": ["Rows"],
            "mode": "row",
            "fn_name": "tag",
            "code": (
                "def tag(c):\n"
                "    return {'id': c[0]['id'], 't': c[0]['t'].upper()}\n"
            ),
        },
        {"id": "SideRow", "op": "JoinOp", "inputs": ["Spread", "Side"], "by": "id"},
    ]
    graph = c_workflow(ops, c_ROWS, "SideRow")
    await c_run(graph, "req-1")
    index = read_index(job_storage, "req-1")
    assert index is not None
    stored = {(row.op, row.record) for row in index.entries}
    assert ("Spread", None) in stored, stored
    assert {record for op, record in stored if op == "SideRow"} == {
        "a0",
        "a1",
        "b0",
        "b1",
    }


def test_a_one_row_keyed_join_input_keeps_its_fallback_key() -> None:
    """A keyed first input of a join holding exactly one row is not a whole-op
    record, so a row without its own ``by`` value still falls back to that key."""
    workflow = w_named(
        "one-row-join",
        [
            {
                "id": "Spread",
                "op": "LambdaOp",
                "inputs": ["Rows"],
                "mode": "row",
                "fn_name": "spread",
                "code": "def spread(c):\n    return c[0]\n",
                "key": {"node": "Rows", "path": "id"},
            },
            {
                "id": "Side",
                "op": "LambdaOp",
                "inputs": ["Rows"],
                "mode": "row",
                "fn_name": "side",
                "code": "def side(c):\n    return c[0]\n",
            },
            {"id": "SideRow", "op": "JoinOp", "inputs": ["Spread", "Side"], "by": "id"},
        ],
        {"Rows": ['{"id": "n1"}']},
        [{"name": "out", "ref": "SideRow"}],
    )
    graph = w_runtime_graph(workflow)
    spread = r_node(graph, "Spread")
    join = r_node(graph, "SideRow")
    plans = resolve_plans(graph, graph.topological_order())
    records = {
        spread: NodeRecords(
            keyed=True,
            values=[{"note": 1}],
            keys=["n1"],
            items=[{"output": {"note": 1}}],
            entries=[],
        ),
        join: NodeRecords(
            keyed=True,
            values=[{"note": 1}],
            keys=[None],
            items=[{"output": {"note": 1}}],
        ),
    }
    _key_marked_join_rows(records, plans)
    assert records[join].keys == ["n1"]


def test_a_join_over_a_whole_record_leaves_its_rows_whole_op() -> None:
    """A join whose first input is one whole-op record for many rows has no key to
    read at a row's position, so a row without its own ``by`` value stays
    whole-op instead of indexing past the record's one key."""
    workflow = w_named(
        "expand-join",
        [
            {
                "id": "Spread",
                "op": "LambdaOp",
                "inputs": ["Rows"],
                "mode": "list",
                "fn_name": "spread",
                "code": "def spread(c):\n    return list(c[0])\n",
            },
            {
                "id": "Side",
                "op": "LambdaOp",
                "inputs": ["Rows"],
                "mode": "row",
                "fn_name": "side",
                "code": "def side(c):\n    return c[0]\n",
            },
            {"id": "SideRow", "op": "JoinOp", "inputs": ["Spread", "Side"], "by": "id"},
        ],
        {"Rows": ['{"id": "n1"}']},
        [{"name": "out", "ref": "SideRow"}],
    )
    graph = w_runtime_graph(workflow)
    spread = r_node(graph, "Spread")
    join = r_node(graph, "SideRow")
    plans = resolve_plans(graph, graph.topological_order())
    records = {
        spread: NodeRecords(
            keyed=False,
            values=[[1, 2, 3]],
            keys=[None],
            items=[{"output": [1, 2, 3]}],
        ),
        join: NodeRecords(
            keyed=True,
            values=[{"note": 1}, {"note": 2}, {"note": 3}],
            keys=[None, None, None],
            items=[
                {"output": {"note": 1}},
                {"output": {"note": 2}},
                {"output": {"note": 3}},
            ],
        ),
    }
    _key_marked_join_rows(records, plans)
    assert records[join].keys == [None, None, None]


@pytest.mark.asyncio
async def test_two_partly_served_chats_run_in_one_level_and_dispatch_once(
    c_run: Callable[..., Awaitable[dict[str, Any]]], c_worker: c_Worker
) -> None:
    """Two chats over the same phase rows share one level and run once each."""
    ops: list[dict[str, Any]] = [c_TAG, {**c_CHAT, "id": "AskX"}, c_ASK_Y, c_BOTH]
    await c_run(c_workflow(ops, c_ROWS, "Both"), "req-1")
    changed = c_workflow(ops, c_AMENDED, "Both")
    ask_x, ask_y = (c_node(changed, name) for name in ("AskX", "AskY"))
    before = len(c_worker.submissions)
    result = await c_run(changed, "req-2")
    reasons = c_reasons(result)
    assert reasons["AskX"] == reasons["AskY"] == ("miss", "partial records"), reasons
    together = [s for s in c_worker.submissions[before:] if {ask_x, ask_y} <= set(s)]
    assert len(together) == 1, c_worker.submissions[before:]
    assert c_runs(c_worker, before, [ask_x, ask_y]) == {ask_x: 1, ask_y: 1}


@pytest.mark.asyncio
async def test_a_level_serves_the_phase_the_store_holds_beside_a_re_ran_read(
    c_run: Callable[..., Awaitable[dict[str, Any]]], c_worker: c_Worker
) -> None:
    """The phase plans its steps with the rows of the read it re-ran, so an aligned
    step over that read, an expand, a row step and the completion below them
    are served per row and only the read runs again."""
    join = "lambda c: [dict(t, s=r[0]['t']) for r, t in zip(c[0], c[1])]"
    align = {**r_lambda("Align", ["Read", "Tag"], "align", join), "mode": "aligned"}
    code = "lambda c: {'id': c[0]['id'], 't': c[0]['n']}"
    prompts = {**r_lambda("Prompts", ["Split"], "prompts", code), "mode": "row"}
    ask = {**c_COMPLETION, "inputs": ["Prompts"], "prompt": "Prompts"}
    del ask["key"]
    spec = {
        "type": "lumid",
        "mode": "sql",
        "template": "SELECT id, t FROM rows ORDER BY id",
    }
    read = {"id": "Read", "op": "DataRetrievalOp", "data_spec": spec}
    ops = [read, c_TAG, align, {**c_SPLIT, "inputs": ["Align"]}, prompts, ask, c_AFTER]
    graph = c_workflow(ops, c_ROWS, "After")
    await c_run(graph, "req-1", reuse=False)
    before = len(c_worker.submissions)
    again = await c_run(graph, "req-2")
    served = [c_node(graph, name) for name in ("Align", "Split", "Prompts", "Ask")]
    assert c_reasons(again)["Ask"] == ("hit", None), c_reasons(again)
    assert not any(c_runs(c_worker, before, served).values()), c_worker.submissions[
        before:
    ]
    before = len(c_worker.submissions)
    graph = c_workflow(ops, c_AMENDED, "After")
    changed = c_reasons(await c_run(graph, "req-3"))
    ask_node = c_node(graph, "Ask")
    assert changed["Ask"] == ("miss", "partial records")
    assert len(c_worker.responses[f"task-{ask_node}"]["items"]) == 2
    assert c_runs(c_worker, before, [c_node(graph, "Tag")]) == {c_node(graph, "Tag"): 1}


@pytest.mark.asyncio
async def test_a_failed_main_run_keeps_no_phase_or_level_record(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A reusing job whose main run fails after a level ran keeps none of the
    level's records: a fresh plan neither serves them nor finds them at all."""
    amended = [{**row, "t": "X"} for row in c_ROWS]
    graph = c_workflow([c_TAG, c_CHAT, c_AFTER], amended, "After")
    before = len(c_worker.submissions)
    c_worker.fail_after = before + 2
    with pytest.raises(Exception):
        await c_run(graph, "req-1")
    assert read_index(job_storage, "req-1") is None
    assert [key for key in job_storage._blobs if key.startswith("records/")] == []
    c_worker.fail_after = None
    plan = ReusePlanner(storage=job_storage, logger=logging.getLogger("t")).plan(
        runtime_graph=graph, round_number=0, job_id="req-2"
    )[0]
    assert plan.hits == {}, plan.decisions


@pytest.mark.asyncio
async def test_a_level_of_one_job_serves_the_level_below_it(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A later level of one job serves the earlier level's rows from memory, which
    are not in the store until the job succeeds; an unchanged resubmission then
    hits them from the store, with its index written only by the successful job."""
    graph = c_workflow([c_TAG, c_CHAT, c_AFTER], c_ROWS, "After")
    await c_run(graph, "req-1", reuse=False)
    before = len(c_worker.submissions)
    outputs = await c_run(graph, "req-2")
    assert c_worker.submissions[before:] == [], c_worker.submissions[before:]
    assert all(d.decision == "hit" for d in outputs["reuse_decisions"]), outputs[
        "reuse_decisions"
    ]
    assert read_index(job_storage, "req-2") is not None


@pytest.mark.asyncio
async def test_an_all_hit_plan_still_commits_the_phases_records(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A run whose phase dispatched and whose final plan answers everything commits
    the phase's records as it returns: a later job serves them."""
    await c_run(c_workflow([c_TAG, c_CHAT, c_AFTER], c_ROWS, "After"), "req-1")
    graph = c_workflow([c_TAG, c_CHAT, c_AFTER], c_AMENDED, "After")
    before = len(c_worker.submissions)
    await c_run(graph, "req-2")
    assert c_worker.submissions[before:], "the phase dispatched"
    assert read_index(job_storage, "req-2") is not None


def test_the_all_hit_return_flushes_the_phases_records(
    job_storage: InMemoryJobStorage,
) -> None:
    """A request the store answers in full flushes the phase's deferred records
    before it returns, so nothing it wrote is lost."""
    graph = w_runtime_graph(_FOUR_OPS)
    writer = RecordWriter(storage=job_storage, enabled=True, logger=w_LOG)
    entry = asyncio.run(
        writer.write(
            job_id="req-1",
            member_job_ids=["req-1"],
            round_number=0,
            runtime_graph=graph,
            node_task_map={w_node_id(graph, "Mark"): "task-Mark"},
            results={
                "task-Mark": {
                    "items": [
                        {"output": row["text"].upper(), "value": row["text"].upper()}
                        for row in w_TWO_ROWS
                    ]
                }
            },
            deferred=True,
        )
    )
    manager = FlowmeshRuntimeManager()
    info = r_reusing(graph)
    info.store_records = True
    manager._remember_pending(info, entry)
    asyncio.run(manager._reused_outputs(info, ReusePlan()))
    assert manager._pending.get("req-2") is None
    index = read_index(job_storage, "req-2")
    assert index is not None and index.entries


@pytest.mark.asyncio
async def test_a_failed_phase_leaves_nothing_pending(
    c_run: Callable[..., Awaitable[dict[str, Any]]],
    c_worker: c_Worker,
    job_storage: InMemoryJobStorage,
) -> None:
    """A job whose main run fails after a level ran drops the level's deferred
    entries at request teardown, so no later plan finds them and no map keeps
    them for the process lifetime."""
    graph = c_workflow([c_TAG, c_CHAT, c_AFTER], c_ROWS, "After")
    before = len(c_worker.submissions)
    c_worker.fail_after = before + 2
    with pytest.raises(Exception):
        await c_run(graph, "req-1")
    c_worker.fail_after = None
    assert c_worker.manager._pending == {}


@pytest.mark.asyncio
async def test_a_deferred_commit_indexes_only_each_members_own_nodes() -> None:
    """A batched pair's deferred entries are committed once, and each member's
    index lists only the nodes it owns and asked to store: a member that does
    not own a node, or that set ``store: false``, gets no row for it."""
    graph, node_of = k_graph(k_LITERAL_GROUPS % k_rows_text([{"id": "a"}]))
    rank = node_of["Rank"]
    storage = InMemoryJobStorage()
    writer = RecordWriter(
        storage=storage, enabled=True, logger=logging.getLogger("test.keys")
    )
    entries = await writer.write(
        job_id="req-a",
        member_job_ids=["req-a", "req-b"],
        round_number=0,
        runtime_graph=graph,
        node_task_map={rank: "task"},
        results={"task": {"items": [{"output": [1], "key": "a", "members": [0]}]}},
        member_store={"req-a": True, "req-b": False},
        node_owners={rank: {"req-a"}},
        deferred=True,
    )
    deferred = [
        (node_id, entry) for node_id, group in entries.items() for entry in group
    ]
    assert deferred
    stored_before = [key for key in storage._blobs if key.startswith("records/")]
    assert not any(
        key.endswith(".json") and "/jobs/" not in key for key in stored_before
    )
    await writer.commit(
        deferred,
        member_job_ids=["req-a", "req-b", "req-c"],
        member_store={"req-a": True, "req-b": False, "req-c": True},
        node_owners={rank: {"req-a"}},
    )
    (owner_index,) = (
        entry for entry in [read_index(storage, "req-a")] if entry is not None
    )
    assert [row.op for row in owner_index.entries] == ["Rank"]
    assert read_index(storage, "req-b") is None
    assert read_index(storage, "req-c") is None
    await writer.commit(
        deferred,
        member_job_ids=["req-a"],
        member_store={"req-a": True},
    )
    assert read_index(storage, "req-a") is not None


_PROBE_ROW_CODE = (
    "def lift(c):\n"
    "    import json\n"
    "    return [{'id': r['id'], 'q': r['t'] + '?'} for r in map(json.loads, c[0])]\n"
)


@pytest.mark.asyncio
async def test_a_row_step_below_a_partial_op_names_its_real_cause() -> None:
    """A keyed row step reading a partly served keyed op reruns whole, and names
    the cause its partial input actually missed for rather than the whole-op
    ``no entry`` its short cause names. Per-record decisions below a partial
    python chain are not promised; see WORKFLOWS.md's reuse section."""
    workflow = r_pipeline(
        "probe",
        [
            {
                **r_lambda("A", ["Rows"], "lift", _PROBE_ROW_CODE),
                "key": {"node": "Rows", "path": "id"},
            },
            {
                **r_lambda("B", ["A"], "lift", _PROBE_ROW_CODE),
                "key": {"node": "A", "path": "id"},
            },
        ],
        "B",
        ['{"id": "a", "t": "x"}', '{"id": "b", "t": "y"}'],
    )
    first = [{"id": "a", "q": "x?"}, {"id": "b", "q": "y?"}]
    storage = InMemoryJobStorage()
    await r_run(
        storage,
        workflow,
        {"A": first, "B": first},
        "req-1",
        items={"A": first, "B": first},
    )
    changed = json.loads(json.dumps(workflow))
    changed["inputs"]["Rows"][1] = '{"id": "b", "t": "Z"}'
    plan, _ = r_planned(storage, w_runtime_graph(changed))
    by_op = {d.op: d for d in plan.decisions}
    outcomes = {o.record: (o.decision, o.reason) for o in by_op["B"].outcomes}
    assert outcomes["a"] == ("miss", "upstream miss: input changed"), by_op["B"]
    assert outcomes["b"] == ("miss", "upstream miss: input changed"), by_op["B"]


def test_a_corrupt_index_raises_instead_of_overwriting_the_lineage() -> None:
    """An index that does not parse is a fault, not an empty job, so a write
    raises rather than replacing the job's earlier lineage."""
    storage = InMemoryJobStorage()
    storage.save_blob(index_object_name("req-1"), b"not json", "application/json")
    with pytest.raises(ValueError):
        read_index(storage, "req-1")


@pytest.mark.parametrize("op", ["expand", "reduce", "join"])
def test_a_declared_key_on_an_own_keyed_op_is_refused(op: str) -> None:
    """An expand, a reduce and a join give each of their own records a key, so a
    declared key on one is refused at submit rather than silently ignored."""
    body: dict[str, Any] = {
        "expand": {
            "id": "Own",
            "op": "LambdaOp",
            "inputs": ["Rows"],
            "mode": "expand",
            "fn_name": "f",
            "code": "lambda c: [c[0]]",
        },
        "reduce": {
            "id": "Own",
            "op": "LambdaOp",
            "inputs": ["Rows"],
            "mode": "reduce",
            "by": "id",
            "fn_name": "f",
            "code": "lambda c: c",
        },
        "join": {"id": "Own", "op": "JoinOp", "inputs": ["Rows", "Cfg"], "by": "id"},
    }[op]
    body["key"] = {"node": "Rows", "path": "id"}
    payload = w_named(
        "own-key",
        [body],
        {"Rows": list(w_ROWS)} | ({"Cfg": ["x"]} if op == "join" else {}),
        [{"name": "out", "ref": "Own"}],
    )
    with pytest.raises(ValueError, match="keys its own records"):
        w_runtime_graph(payload)


def test_a_record_stored_at_round_one_misses_at_round_two() -> None:
    """A record is addressed by its round, so a plan at another round serves
    nothing the first round stored."""
    graph = w_runtime_graph(w_WORKFLOW)
    first = InMemoryJobStorage()
    asyncio.run(
        RecordWriter(storage=first, enabled=True, logger=w_LOG).write(
            job_id="req-1",
            member_job_ids=["req-1"],
            round_number=1,
            runtime_graph=graph,
            node_task_map={
                w_node_id(graph, "Mark"): "task-Mark",
                w_node_id(graph, "Join"): "task-Join",
            },
            results={
                "task-Mark": {
                    "items": [
                        {"output": r["text"].upper(), "value": r["text"].upper()}
                        for r in w_TWO_ROWS
                    ]
                },
                "task-Join": {
                    "items": [
                        {"output": w_joined(r)["text"], "value": w_joined(r)["text"]}
                        for r in w_TWO_ROWS
                    ]
                },
            },
        )
    )
    for round_number, hits in ((1, True), (2, False)):
        plan, _ = r_planner(first).plan(
            runtime_graph=graph, round_number=round_number, job_id=f"req-{round_number}"
        )
        assert bool(plan.hits) is hits, (round_number, plan.decisions)


@pytest.mark.asyncio
async def test_an_unseeded_sampling_op_is_never_served() -> None:
    """A sampling op with no seed draws a fresh value each run, so its record is
    never served and the plan misses it."""
    graph = w_paths_graph(
        task_type="inference", model_spec={}, inference_spec={"temperature": 0.7}
    )
    storage = InMemoryJobStorage()
    await w_write(graph, {"AskX": ["hi"]}, storage=storage)
    plan, _ = r_planner(storage).plan(
        runtime_graph=graph, round_number=0, job_id="req-2"
    )
    decisions = {d.op: d for d in plan.decisions}
    assert decisions["AskX"].decision == "miss"


def test_a_forked_producers_reader_points_at_the_fork() -> None:
    """A second job that stores another value under a producer's digest forks
    that entry, and the reader's entry names the fork, so its lineage walks the
    job's own records rather than the other job's."""
    storage = InMemoryJobStorage()
    graph = w_runtime_graph(w_payload())
    mark_name = w_declared_name(graph, "Mark")
    join_name = w_declared_name(graph, "Join")
    first = {"Mark": [{"id": "a", "text": "X"}], "Join": [{"id": "a", "text": "X!"}]}
    second = {"Mark": [{"id": "a", "text": "Y"}], "Join": [{"id": "a", "text": "Y!"}]}
    asyncio.run(w_write(graph, first, storage=storage, job_id="req-1"))
    asyncio.run(w_write(graph, second, storage=storage, job_id="req-2"))
    entries = w_entries(storage, "req-2")
    mark = next(e for e in entries if e.address.op == mark_name)
    join = next(e for e in entries if e.address.op == join_name)
    assert mark.digest in join.input_digests
    parents = [read_entry(storage, digest) for digest in join.input_digests]
    assert [(p.address.op, p.value) for p in parents if p] == [
        (mark_name, {"id": "a", "text": "Y"})
    ]


def test_a_main_run_signs_its_reader_over_an_earlier_phase_fork(
    job_storage: InMemoryJobStorage,
) -> None:
    """Job 2's phase commits and forks the producer; job 1's phase then drafts the
    same digest and forks it too. The manager's own flush keeps that fork map, so
    job 1's main run signs its reader over its own fork and its index and lineage
    keep its own chain."""
    storage = job_storage
    graph = w_runtime_graph(w_payload())
    mark_name = w_declared_name(graph, "Mark")
    join_name = w_declared_name(graph, "Join")
    first = {"Mark": [{"id": "a", "text": "X"}], "Join": [{"id": "a", "text": "X!"}]}
    second = {"Mark": [{"id": "a", "text": "Y"}], "Join": [{"id": "a", "text": "Y!"}]}

    async def phase(job: str, values: dict[str, Any]) -> tuple:
        writer = RecordWriter(storage=storage, enabled=True, logger=w_LOG)
        written = await writer.write(
            job_id=job,
            member_job_ids=[job],
            round_number=0,
            runtime_graph=graph,
            results={
                f"task-{job}-{name}": {"items": [{"output": v, "value": v} for v in vs]}
                for name, vs in values.items()
                if name == "Mark"
            },
            node_task_map={w_node_id(graph, "Mark"): f"task-{job}-Mark"},
            deferred=True,
        )
        return writer, [
            (node_id, entry) for node_id, group in written.items() for entry in group
        ]

    async def main_run() -> None:
        # Job 2's whole reuse runs first: its phase commits and forks Mark.
        w2, p2 = await phase("req-2", second)
        await w2.commit(p2, member_job_ids=["req-2"])
        # Then job 1's phase drafts the same digest and forks it too.
        _, p1 = await phase("req-1", first)
        # The plan serves the record at the shared address, which is job 2's entry;
        # job 1's own flush is what points its main run at its own fork.
        before_fork = next(entry for _, entry in p2 if entry.address.op == mark_name)
        served = {w_node_id(graph, "Mark"): records_from_entries([before_fork], None)}
        info = RequestInfo(
            request_id="req-1",
            runtime_graphs={"g": graph},
            data_profile_graphs={},
            store_records=True,
            member_request_ids={"req-1"},
        )
        info.runtime_graph = graph
        info.output_node_map = dict.fromkeys(graph.output_node_map, ("g", "x"))
        manager = FlowmeshRuntimeManager(logger=w_LOG)
        manager._pending["req-1"] = {
            entry.digest: (node_id, entry) for node_id, entry in p1
        }
        # The production order: _process_request flushes the phase, then writes.
        await manager._flush_deferred_writes(info)
        await manager._write_records(
            info,
            runtime_graph=graph,
            node_task_map={w_node_id(graph, "Join"): "task-req-1-Join"},
            results={"task-req-1-Join": {"items": [{"output": "X!", "value": "X!"}]}},
            served=served,
        )

    asyncio.run(main_run())
    index = read_index(storage, "req-1")
    assert index is not None
    rows = {(row.op, row.record): row.digest for row in index.entries}
    mark = read_entry(storage, rows[(mark_name, "a")])
    join = read_entry(storage, rows[(join_name, "a")])
    assert mark is not None and join is not None
    assert mark.source.job == "req-1", (mark.digest[:8], mark.source.job)
    assert join.input_digests == [mark.digest], (join.input_digests, mark.digest)
    parents = [read_entry(storage, digest) for digest in join.input_digests]
    assert [(p.address.op, p.source.job) for p in parents if p] == [
        (mark_name, "req-1")
    ]


def test_a_deferred_commit_re_signs_through_three_levels() -> None:
    """A deferred commit forks at the top, so its second level is re-signed; the
    third level, drafted over the second's pre-re-sign digest, is re-signed too,
    so the whole chain stays inside the job."""
    storage = InMemoryJobStorage()
    graph = w_runtime_graph(_FOUR_OPS)
    names = {n: w_declared_name(graph, n) for n in ("Mark", "Join", "Final")}
    first = {
        "Mark": [{"id": "a", "text": "X"}],
        "Join": [{"id": "a", "text": "X!"}],
        "Final": [{"id": "a", "text": "X!?"}],
    }
    second = {
        "Mark": [{"id": "a", "text": "Y"}],
        "Join": [{"id": "a", "text": "Y!"}],
        "Final": [{"id": "a", "text": "Y!?"}],
    }
    asyncio.run(w_write(graph, first, storage=storage, job_id="req-1"))

    async def deferred_then_commit() -> None:
        writer = RecordWriter(storage=storage, enabled=True, logger=w_LOG)
        written = await writer.write(
            job_id="req-2",
            member_job_ids=["req-2"],
            round_number=0,
            runtime_graph=graph,
            results={
                f"task-{name}": {"items": [{"output": v, "value": v} for v in values]}
                for name, values in second.items()
            },
            node_task_map={w_node_id(graph, n): f"task-{n}" for n in second},
            deferred=True,
        )
        await writer.commit(
            [(node_id, entry) for node_id, group in written.items() for entry in group],
            member_job_ids=["req-2"],
        )

    asyncio.run(deferred_then_commit())
    mine = {entry.address.op: entry for entry in w_entries(storage, "req-2")}
    final = mine[names["Final"]]
    assert final.input_digests == [mine[names["Join"]].digest]
    parents = [read_entry(storage, digest) for digest in final.input_digests]
    assert [(p.address.op, p.value, p.source.job) for p in parents if p] == [
        (names["Join"], {"id": "a", "text": "Y!"}, "req-2")
    ]


def test_a_deferred_commit_re_signs_the_reader_of_a_forked_producer() -> None:
    """A deferred commit forks its producer and re-signs the reader drafted over
    the pre-fork digest, so the reader names this job's fork."""
    storage = InMemoryJobStorage()
    graph = w_runtime_graph(w_payload())
    mark_name = w_declared_name(graph, "Mark")
    join_name = w_declared_name(graph, "Join")
    first = {"Mark": [{"id": "a", "text": "X"}], "Join": [{"id": "a", "text": "X!"}]}
    second = {"Mark": [{"id": "a", "text": "Y"}], "Join": [{"id": "a", "text": "Y!"}]}
    asyncio.run(w_write(graph, first, storage=storage, job_id="req-1"))

    async def deferred_then_commit() -> None:
        writer = RecordWriter(storage=storage, enabled=True, logger=w_LOG)
        written = await writer.write(
            job_id="req-2",
            member_job_ids=["req-2"],
            round_number=0,
            runtime_graph=graph,
            results={
                f"task-{name}": {"items": [{"output": v, "value": v} for v in values]}
                for name, values in second.items()
            },
            node_task_map={w_node_id(graph, n): f"task-{n}" for n in second},
            deferred=True,
        )
        entries = [
            (node_id, entry) for node_id, group in written.items() for entry in group
        ]
        await writer.commit(entries, member_job_ids=["req-2"])

    asyncio.run(deferred_then_commit())
    entries = w_entries(storage, "req-2")
    mark = next(e for e in entries if e.address.op == mark_name)
    join = next(e for e in entries if e.address.op == join_name)
    assert mark.digest in join.input_digests
    parents = [read_entry(storage, digest) for digest in join.input_digests]
    assert [(p.address.op, p.value, p.source.job) for p in parents if p] == [
        (mark_name, {"id": "a", "text": "Y"}, "req-2")
    ]


@pytest.mark.asyncio
async def test_a_changed_per_row_seed_names_realization_changed() -> None:
    """A chat row whose own seed changed misses under ``realization changed`` on that
    record, so the report names the draw rather than the input."""
    graph = r_chat_graph(r_BASE_ROWS, [7, 9])
    storage = InMemoryJobStorage()
    await r_run(storage, _FOUR_OPS, r_ROWS, "req-1", graph=graph)
    plan, _ = r_planned(storage, r_chat_graph(r_BASE_ROWS, [7, 8]))
    (join,) = [d for d in plan.decisions if d.op == "Join"]
    assert {o.record: (o.decision, o.reason) for o in join.outcomes} == {
        "a": ("hit", None),
        "b": ("miss", "realization changed"),
    }


@pytest.mark.asyncio
async def test_a_failed_record_in_the_store_names_failed_entry() -> None:
    """A stored failed record answers no request for a success, so the rerun misses
    it and names the failed entry it found."""
    graph = w_runtime_graph(w_payload())
    join = w_declared_name(graph, "Join")
    failed = {"_fail": {"reason": "boom"}}
    marks = w_TWO_ROWS
    storage = InMemoryJobStorage()
    await w_write(
        graph,
        {"Mark": marks, "Join": [failed, failed]},
        storage=storage,
        job_id="req-1",
    )
    plan, _ = r_planner(storage).plan(
        runtime_graph=graph, round_number=0, job_id="req-2"
    )
    assert r_decisions(plan)["Join"] == ("miss", "failed entry"), r_decisions(plan)
    assert join
