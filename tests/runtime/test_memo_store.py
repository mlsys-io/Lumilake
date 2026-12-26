"""Record reuse across jobs: the SQLite table, dispatch views, receipts, publication."""

import asyncio
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote

import pytest

import lumilake_server.runtime.runtime_manager as runtime_manager
import lumilake_server.utils.job_storage as job_storage
from lumilake_server.records import JobStatus
from lumilake_server.routes import jobs as routes
from lumilake_server.runtime import memo, memo_types
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.utils.job_storage import JobStorage
from tests.support.job_storage import MemBlobStore, job_record
from tests.support.memo_graph import PLAIN, WORKFLOW_HEAD, build, trio, worker

pytestmark = pytest.mark.usefixtures("lumid_envs")
ALICE = memo_types.Scope("org", "alice")
REPORT_FIELDS = (
    "positions_served positions_computed unique_keys_computed engine_calls".split()
)


def flip(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"output": ["other"] * len(items)}]


@pytest.fixture
def volume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setattr(job_storage, "_job_storage", job_storage.InMemoryJobStorage())
    blobs = MemBlobStore()
    monkeypatch.setattr(job_storage.envs, "S3_ARCHIVE_PREFIX", "arc")
    for name in ("put_blob", "get_blob"):
        monkeypatch.setattr(job_storage.lumid_data_client, name, getattr(blobs, name))

    def reopen(store: JobStorage | None = None) -> JobStorage:
        """A restarted server on the same volume, or the given store."""
        store = store or job_storage.SqliteJobStorage(
            db_path=str(tmp_path / "jobs.sqlite")
        )
        monkeypatch.setattr(runtime_manager, "get_job_storage", lambda: store)
        monkeypatch.setattr(routes, "_job_storage", store)
        return store

    return SimpleNamespace(reopen=reopen, blobs=blobs.store, routes=routes)


def run(
    volume: SimpleNamespace,
    pipe: Callable[..., Any],
    graph: RuntimeGraph,
    job: str,
    scope: memo_types.Scope = ALICE,
    reply: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    publish: bool = True,
) -> memo.ReuseState:
    """One job's dispatch: mount its view, run the helpers, fold in the results."""
    state = memo.ReuseState(job, scope)
    manager = runtime_manager.FlowmeshRuntimeManager()
    manager.set_reuse(job, state)
    info = RequestInfo(job, {"g": graph}, {})
    info.member_request_ids = {job}
    spec, _, _ = asyncio.run(manager._build_task_spec(info, graph))
    if not any(node.endswith("__memo") for node in graph.nodes):
        return state
    nodes = spec["spec"]["graph"]["nodes"]
    lookup_spec = next(
        node["spec"] for node in nodes if node["name"].endswith("__memo")
    )
    mount_path = lookup_spec.get("env", {}).get(memo_types.MEMO_MOUNT_ENV)
    url = next(
        (
            blob["url"]
            for blob in lookup_spec["blobs"]
            if blob["mountPath"] == mount_path
        ),
        None,
    )
    key = url and unquote(url.split("/blobs/")[1])
    entries = key and json.loads(volume.blobs[key][0])["entries"]
    reply_options = {"reply": reply} if reply else {}
    lookup, merged = worker(graph, pipe)(entries, **reply_options)
    _, infer, public = trio(graph)
    grouped = {"items": [{"output": lookup["items"]}]}
    state.collect(graph, infer.node_id, job + "i", "wf", grouped)
    state.collect(graph, public.node_id, job + "m", "wf", {"value": merged})
    if publish:
        runtime_manager.get_job_storage().reuse_publish(scope, state.delta())
    return state


def only_op(state: memo.ReuseState) -> memo_types.OpReuse:
    (op,) = state.ops.values()
    return op


def report_counts(state: memo.ReuseState) -> tuple[Any, ...]:
    return tuple(only_op(state).model_dump(include=set(REPORT_FIELDS)).values())


def stored_rows(store: JobStorage, graph: RuntimeGraph) -> dict[str, Any]:
    digest = memo.fingerprint_id(trio(graph)[2].memo)
    rows, _ = store.reuse_read_each(ALICE, [digest], 1 << 20)
    return rows[digest]


def test_warm_jobs_after_a_restart_keep_the_first_origin_and_the_owner(
    volume: SimpleNamespace, pipe: Callable[..., Any]
) -> None:
    graph = build(PLAIN)
    volume.reopen()
    assert report_counts(run(volume, pipe, graph, "j1")) == (0, 4, 2, 2)
    volume.reopen()
    for job in ("j2", "j3"):
        warm = run(volume, pipe, graph, job)
        assert report_counts(warm) == (4, 0, 0, 0)
        origins = only_op(warm).served.values()
        assert {origin.job_id for origin in origins} == {"j1"}
        assert set(only_op(warm).served) == {
            f"{trio(graph)[2].node_id}:{position}" for position in range(4)
        }
    other_scopes = (memo_types.Scope("org", "bob"), memo_types.Scope("o2", "alice"))
    for other in other_scopes:
        state = run(volume, pipe, graph, "j4", other)
        assert only_op(state).positions_served == 0


def test_disagreement_tombstones_the_key_and_a_retry_changes_nothing(
    volume: SimpleNamespace, pipe: Callable[..., Any]
) -> None:
    store = volume.reopen()
    graph = build(PLAIN)
    first = run(volume, pipe, graph, "j1", publish=False)
    second = run(volume, pipe, graph, "j2", reply=flip, publish=False)
    for state in (first, second, first):
        store.reuse_publish(ALICE, state.delta())
    stored = stored_rows(store, graph).values()
    assert {stored_value.value for stored_value in stored} == {None}
    assert only_op(run(volume, pipe, graph, "j3")).positions_served == 0
    _, other = worker(graph, pipe)({}, reply=flip)
    first.collect(graph, trio(graph)[2].node_id, "m2", "wf", {"value": other})
    assert only_op(first).clashes
    assert {row.value for row in first.delta()} == {None}


@pytest.mark.parametrize(
    "bad",
    [
        {"_fail": {"op": "A"}},
        "Bearer abcdefghijk",
        "Bearer abc:defghijk",
        '{"authorization": "Basic dXNlcjpwYXNz"}',
        "Authorization: Basic dXNlcjpwYXNz",
        "lumid_data_token=test-token-value",
        {"api": {"headers": {"x-api-key": "fake-value"}}},
    ],
)
def test_failures_and_redacted_values_are_never_stored(bad: Any) -> None:
    graph = build(PLAIN)
    state = memo.ReuseState("j1", ALICE)
    node = trio(graph)[2].node_id
    item = {"index": 0, "output": bad}
    receipt = {"key": "k", "disposition": "computed"}
    state.collect(graph, node, "t", "wf", {"items": [item], "receipts": [receipt]})
    assert state.delta() == []
    two_receipts = {"items": [item], "receipts": [receipt] * 2}
    state.collect(graph, node, "u", "wf", two_receipts)
    assert only_op(state).reuse_unavailable == "invalid receipts"


@pytest.mark.parametrize("how", ["mounted", "too big", "blob only", "opted out"])
def test_a_view_mounts_or_the_op_computes_normally(
    volume: SimpleNamespace,
    pipe: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
    how: str,
) -> None:
    volume.reopen()
    run(volume, pipe, build(PLAIN), "j1")
    max_bytes = 1 if how == "too big" else 1 << 20
    monkeypatch.setattr(memo, "VIEW_MAX_BYTES", max_bytes)
    if how == "blob only":
        volume.reopen(job_storage.InMemoryJobStorage())
    head = WORKFLOW_HEAD
    if how == "opted out":
        head = WORKFLOW_HEAD.replace("true", "false")
    graph = build(PLAIN, head=head)
    ops = list(run(volume, pipe, graph, "j2", publish=False).ops.values())
    served = sum(op.positions_served for op in ops)
    unavailable = any(op.reuse_unavailable for op in ops)
    ineligible = any(op.ineligible for op in ops)
    expected = {"mounted": (4, False, False), "opted out": (0, False, True)}
    assert (served, unavailable, ineligible) == expected.get(how, (0, True, False))


@pytest.mark.parametrize("status", list(JobStatus)[2:])
def test_only_a_completed_job_publishes_and_a_failed_commit_leaves_a_warning(
    volume: SimpleNamespace, pipe: Callable[..., Any], status: JobStatus
) -> None:
    store = volume.reopen()
    graph = build(PLAIN)
    state = run(volume, pipe, graph, "j1", publish=False)
    record = job_record("j1", status=status)
    asyncio.run(volume.routes._publish_reuse(record, state))
    assert bool(stored_rows(store, graph)) is (status is JobStatus.COMPLETED)
    volume.reopen(job_storage.InMemoryJobStorage())
    asyncio.run(volume.routes._publish_reuse(record, state))
    assert bool(record.reuse and record.reuse.warning) is (
        status is JobStatus.COMPLETED
    )


def test_a_failing_store_read_still_computes_the_job(
    volume: SimpleNamespace,
    pipe: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = volume.reopen()

    def unreadable(
        scope: memo_types.Scope, fingerprints: list[str], limit: int
    ) -> tuple[dict[str, Any], dict[str, str]]:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "reuse_read_each", unreadable)
    state = run(volume, pipe, build(PLAIN), "j1", publish=False)
    ops = state.ops.values()
    assert {op.reuse_unavailable for op in ops} == {
        "views unavailable: database is locked"
    }
    (model_op,) = [op for name, op in state.ops.items() if name.startswith("llm_")]
    assert (model_op.positions_served, model_op.engine_calls) == (0, 4)


def test_a_capped_view_serves_the_newest_rows_that_fit(
    volume: SimpleNamespace,
    pipe: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = volume.reopen()
    assert isinstance(store, job_storage.SqliteJobStorage)
    graph = build(PLAIN)
    assert report_counts(run(volume, pipe, graph, "j1")) == (0, 4, 2, 2)
    digest = memo.fingerprint_id(trio(graph)[2].memo)
    rows = store._conn.execute(
        "SELECT unit, LENGTH(value) FROM reuse_cache WHERE fingerprint = ?"
        " ORDER BY seq DESC",
        (digest,),
    ).fetchall()
    assert len(rows) == 2
    newest, newest_size = rows[0]
    monkeypatch.setattr(memo, "VIEW_MAX_BYTES", newest_size)
    warm = run(volume, pipe, graph, "j2", publish=False)
    op = only_op(warm)
    assert op.positions_served == 1
    assert op.positions_computed == 3
    assert op.engine_calls == 1
    assert op.reuse_unavailable is None
    assert op.reuse_partial is not None
    assert op.reuse_partial.startswith("views partial: reuse view exceeds")
    assert "1 of 2 rows omitted" in op.reuse_partial
    assert len(op.served) == 1
    assert op.reuse_partial is not None
    assert op.reuse_partial.startswith("views partial: reuse view exceeds")
    assert "1 of 2 rows omitted" in op.reuse_partial
    stored, omitted = store.reuse_read_each(ALICE, [digest], newest_size)
    assert list(stored[digest]) == [newest]


def test_reuse_read_each_returns_the_newest_rows_within_the_cap(
    volume: SimpleNamespace,
) -> None:
    store = volume.reopen()
    assert isinstance(store, job_storage.SqliteJobStorage)
    scope = ALICE
    origin = '{"job_id":"j1","workflow_id":"w","task_id":"t","unit_index":0}'
    first = job_storage.StoredRow("fp", "old", b"x" * 10, origin)
    second = job_storage.StoredRow("fp", "new", b"y" * 10, origin)
    store.reuse_publish(scope, [first])
    store.reuse_publish(scope, [second])
    rows, omitted = store.reuse_read_each(scope, ["fp"], 10)
    assert list(rows["fp"]) == ["new"]
    assert omitted == {"fp": "reuse view exceeds 10 bytes: 1 of 2 rows omitted"}
    rows, omitted = store.reuse_read_each(scope, ["fp"], 20)
    assert list(rows["fp"]) == ["new", "old"]
    assert omitted == {}
    other = job_storage.StoredRow("fp2", "only", b"z" * 10, origin)
    store.reuse_publish(scope, [other])
    rows, omitted = store.reuse_read_each(scope, ["fp", "fp2"], 10)
    assert list(rows["fp"]) == ["new"]
    assert list(rows["fp2"]) == ["only"]
    assert list(omitted) == ["fp"]


def test_a_capped_view_over_every_row_still_serves_the_ones_that_fit(
    volume: SimpleNamespace,
    pipe: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = volume.reopen()
    assert isinstance(store, job_storage.SqliteJobStorage)
    graph = build(PLAIN)
    run(volume, pipe, graph, "j1")
    monkeypatch.setattr(memo, "VIEW_MAX_BYTES", 2)
    warm = run(volume, pipe, graph, "j2", publish=False)
    op = only_op(warm)
    assert op.positions_served == 0
    assert op.positions_computed == 4
    assert op.engine_calls == 2
    assert op.reuse_unavailable is not None
    assert op.reuse_unavailable.startswith("views unavailable: reuse view exceeds")
    assert op.reuse_partial is None
