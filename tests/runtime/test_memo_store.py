"""Record reuse across jobs: the SQLite table, dispatch views, receipts, publication."""

import asyncio
import json
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

import lumilake_server.runtime.runtime_manager as rm
import lumilake_server.utils.job_storage as js
from lumilake_server.records import JobStatus
from lumilake_server.runtime import memo, memo_types
from tests.support.job_storage import MemBlobStore, job_record
from tests.support.memo_graph import HEAD, PLAIN, build, trio, worker

pytestmark = pytest.mark.usefixtures("lumid_envs")
ME = memo_types.Scope("org", "alice")
FIELDS = "positions_served positions_computed unique_keys_computed engine_calls".split()


def flip(items):
    return [{"output": ["other"] * len(items)}]


@pytest.fixture
def volume(tmp_path, monkeypatch):
    monkeypatch.setattr(js, "_job_storage", js.InMemoryJobStorage())
    import lumilake_server.routes.jobs as routes  # reads the storage on import

    blobs = MemBlobStore()
    monkeypatch.setattr(js.envs, "S3_ARCHIVE_PREFIX", "arc")
    for name in ("put_blob", "get_blob"):
        monkeypatch.setattr(js.lumid_data_client, name, getattr(blobs, name))

    def reopen(store=None):
        """A restarted server on the same volume, or the given store."""
        store = store or js.SqliteJobStorage(db_path=str(tmp_path / "jobs.sqlite"))
        monkeypatch.setattr(rm, "get_job_storage", lambda: store)
        monkeypatch.setattr(routes, "_job_storage", store)
        return store

    return SimpleNamespace(reopen=reopen, blobs=blobs.store, routes=routes)


def run(volume, pipe, graph, job, scope=ME, reply=None, publish=True):
    """One job's dispatch: mount its view, run the helpers, fold in the results."""
    state, manager = memo.ReuseState(job, scope), rm.FlowmeshRuntimeManager()
    manager.set_reuse(job, state)
    info = SimpleNamespace(request_id=job, hardware_requirements=None)
    info.member_request_ids = {job}
    spec, _, _ = asyncio.run(manager._build_task_spec(info, graph))
    if not any(node.endswith("__memo") for node in graph.nodes):
        return state
    nodes = spec["spec"]["graph"]["nodes"]
    node = next(n["spec"] for n in nodes if n["name"].endswith("__memo"))
    path = node.get("env", {}).get(memo_types.MEMO_MOUNT_ENV)
    url = next((b["url"] for b in node["blobs"] if b["mountPath"] == path), None)
    key = url and unquote(url.split("/blobs/")[1])
    entries = key and json.loads(volume.blobs[key][0])["entries"]
    look, merged = worker(graph, pipe)(entries, **({"reply": reply} if reply else {}))
    _, infer, public = trio(graph)
    grouped = {"items": [{"output": look["items"]}]}
    state.collect(graph, infer.node_id, job + "i", "wf", grouped)
    state.collect(graph, public.node_id, job + "m", "wf", {"value": merged})
    if publish:
        rm.get_job_storage().reuse_publish(scope, state.delta())
    return state


def only(state):
    (op,) = state.ops.values()
    return op


def counts(state):
    return tuple(only(state).model_dump(include=set(FIELDS)).values())


def rows(store, graph):
    fid = memo.fingerprint_id(trio(graph)[2].memo)
    return store.reuse_read(ME, [fid], 1 << 20)[fid]


def test_warm_jobs_after_a_restart_keep_the_first_origin_and_the_owner(volume, pipe):
    graph = build(PLAIN)
    volume.reopen()
    assert counts(run(volume, pipe, graph, "j1")) == (0, 4, 2, 2)
    volume.reopen()
    for job in ("j2", "j3"):
        warm = run(volume, pipe, graph, job)
        assert counts(warm) == (4, 0, 0, 0)
        assert {o.job_id for o in only(warm).served.values()} == {"j1"}
        assert set(only(warm).served) == {
            f"{trio(graph)[2].node_id}:{i}" for i in range(4)
        }
    for other in (memo_types.Scope("org", "bob"), memo_types.Scope("o2", "alice")):
        assert only(run(volume, pipe, graph, "j4", other)).positions_served == 0


def test_disagreement_tombstones_the_key_and_a_retry_changes_nothing(volume, pipe):
    store, graph = volume.reopen(), build(PLAIN)
    first = run(volume, pipe, graph, "j1", publish=False)
    second = run(volume, pipe, graph, "j2", reply=flip, publish=False)
    for state in (first, second, first):
        store.reuse_publish(ME, state.delta())
    assert {value for value, _ in rows(store, graph).values()} == {None}
    assert only(run(volume, pipe, graph, "j3")).positions_served == 0
    _, other = worker(graph, pipe)({}, reply=flip)
    first.collect(graph, trio(graph)[2].node_id, "m2", "wf", {"value": other})
    assert only(first).clashes and {row[2] for row in first.delta()} == {None}


@pytest.mark.parametrize("bad", [{"_fail": {"op": "A"}}, "Bearer abcdefghijk"])
def test_failures_and_redacted_values_are_never_stored(bad):
    graph, state = build(PLAIN), memo.ReuseState("j1", ME)
    node = trio(graph)[2].node_id
    item, note = {"index": 0, "output": bad}, {"key": "k", "disposition": "computed"}
    state.collect(graph, node, "t", "wf", {"items": [item], "receipts": [note]})
    assert state.delta() == []
    state.collect(graph, node, "u", "wf", {"items": [item], "receipts": [note] * 2})
    assert only(state).reuse_unavailable == "invalid receipts"


@pytest.mark.parametrize("how", ["mounted", "too big", "blob only", "opted out"])
def test_a_view_mounts_or_the_op_computes_normally(volume, pipe, monkeypatch, how):
    volume.reopen()
    run(volume, pipe, build(PLAIN), "j1")
    monkeypatch.setattr(memo, "VIEW_MAX_BYTES", 1 if how == "too big" else 1 << 20)
    if how == "blob only":
        volume.reopen(js.InMemoryJobStorage())
    head = HEAD.replace("true", "false") if how == "opted out" else HEAD
    graph = build(PLAIN, head=head)
    ops = list(run(volume, pipe, graph, "j2", publish=False).ops.values())
    got = [sum(o.positions_served for o in ops), any(o.reuse_unavailable for o in ops)]
    want = {"mounted": (4, False, False), "opted out": (0, False, True)}
    assert (*got, any(o.ineligible for o in ops)) == want.get(how, (0, True, False))


@pytest.mark.parametrize("status", list(JobStatus)[2:])
def test_only_a_completed_job_publishes_and_a_failed_commit_leaves_a_warning(
    volume, pipe, status
):
    store, graph = volume.reopen(), build(PLAIN)
    state = run(volume, pipe, graph, "j1", publish=False)
    record = job_record("j1", status=status)
    asyncio.run(volume.routes._publish_reuse(record, state))
    assert bool(rows(store, graph)) is (status is JobStatus.COMPLETED)
    volume.reopen(js.InMemoryJobStorage())
    asyncio.run(volume.routes._publish_reuse(record, state))
    assert bool(record.reuse and record.reuse.warning) is (
        status is JobStatus.COMPLETED
    )
