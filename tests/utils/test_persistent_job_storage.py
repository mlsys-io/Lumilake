"""Behavior tests for PersistentJobStorage backed by the lumid_data_client seam.

Uses an in-memory stub keyed on the blob HTTP API to avoid any network calls.
Verifies exact blob key shapes and ArchiveNotFound semantics.
"""

import threading

import pytest

import lumilake_server.utils.job_storage as job_storage_module
from lumilake_server.records import JobStatus
from lumilake_server.runtime.protocol import LumilakeResponse
from lumilake_server.utils.job_storage import (
    ArchiveNotFound,
    JobStorage,
    PersistentJobStorage,
)
from tests.support.job_storage import MemBlobStore, job_record


def _make_storage(
    prefix: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[PersistentJobStorage, MemBlobStore]:
    """Build a PersistentJobStorage wired to an in-memory blob store."""
    backend = MemBlobStore()
    monkeypatch.setattr(job_storage_module.envs, "S3_ARCHIVE_PREFIX", prefix)
    monkeypatch.setattr(
        job_storage_module.lumid_data_client, "put_blob", backend.put_blob
    )
    monkeypatch.setattr(
        job_storage_module.lumid_data_client, "get_blob", backend.get_blob
    )

    storage = PersistentJobStorage.__new__(PersistentJobStorage)
    JobStorage.__init__(storage)
    storage.key_prefix = prefix.strip("/")
    storage._index_lock = threading.Lock()
    return storage, backend


def test_save_uses_correct_blob_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    storage, backend = _make_storage("myarchive/2026", monkeypatch)
    rec = job_record(
        job_id="job-abc",
        output_location={"g": {"type": "s3", "prefix": "out/"}},
    )
    storage.save(rec)

    assert "myarchive/2026/job-abc/record.json" in backend.store
    assert "myarchive/2026/job-abc/inputs.json" in backend.store
    assert "myarchive/2026/job-abc/progress.json" in backend.store
    assert "myarchive/2026/jobs_index.json" in backend.store


def test_save_and_load_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    storage, _ = _make_storage("arc", monkeypatch)
    rec = job_record(
        job_id="job-xyz",
        status="running",
        output_location={"g": {"type": "s3", "prefix": "out/"}},
    )
    storage.save(rec)
    loaded = storage.load("job-xyz")
    assert loaded is not None
    assert loaded["job_id"] == "job-xyz"
    assert loaded["status"] == "running"


def test_load_missing_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    storage, _ = _make_storage("arc", monkeypatch)
    assert storage.load("no-such-job") is None


def test_load_reraises_non_archive_not_found_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-ArchiveNotFound blob read error propagates instead of returning None."""
    storage, _ = _make_storage("arc", monkeypatch)

    def boom(key: str) -> tuple[bytes, str]:
        raise ConnectionError("archive unreachable")

    monkeypatch.setattr(job_storage_module.lumid_data_client, "get_blob", boom)
    with pytest.raises(ConnectionError, match="archive unreachable"):
        storage.load("job-xyz")


def test_save_artifact_returns_bare_blob_key(monkeypatch: pytest.MonkeyPatch) -> None:
    storage, backend = _make_storage("archive/v1", monkeypatch)
    uri = storage.save_artifact(
        "job-123", "graph.yaml", b"data: {}", "application/x-yaml"
    )
    expected_key = "archive/v1/job-123/artifacts/graph.yaml"
    assert uri == expected_key
    assert backend.store[expected_key][0] == b"data: {}"


def test_get_artifact_raises_key_error_on_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage, _ = _make_storage("arc", monkeypatch)
    with pytest.raises(KeyError):
        storage.get_artifact("job-999", "no-file.txt")


def test_get_artifact_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    storage, backend = _make_storage("archive", monkeypatch)
    storage.save_artifact("j1", "result.json", b'{"ok":1}', "application/json")
    data, ct = storage.get_artifact("j1", "result.json")
    assert data == b'{"ok":1}'
    assert ct == "application/json"
    assert storage.save_blob("lambda-runtime/abc.py", b"rt", "text/x-python") == (
        "archive/lambda-runtime/abc.py"
    )
    assert backend.store["archive/lambda-runtime/abc.py"] == (b"rt", "text/x-python")


def test_reserve_output_location_raises_on_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage, _ = _make_storage("arc", monkeypatch)
    rec = job_record(
        job_id="job-a",
        status="running",
        output_location={"g": {"type": "s3", "prefix": "out/"}},
    )
    storage.save(rec)
    storage.reserve_output_location("loc-1", "job-a")
    with pytest.raises(ValueError, match="already reserved"):
        storage.reserve_output_location("loc-1", "job-b")


def test_prefix_empty_uses_bare_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    storage, backend = _make_storage("", monkeypatch)
    storage.save(
        job_record(
            job_id="j0",
            output_location={"g": {"type": "s3", "prefix": "o/"}},
        )
    )
    assert "j0/record.json" in backend.store


def test_get_translates_blob_not_found_to_archive_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_get_blob converts BlobNotFound from lumid_data_client to ArchiveNotFound."""
    storage, _ = _make_storage("arc", monkeypatch)
    with pytest.raises(ArchiveNotFound):
        storage._get_blob("some/missing/key.json")


def test_concurrent_saves_preserve_all_jobs_in_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two threads saving distinct jobs concurrently must both appear in the
    jobs_index — without the storage-layer ``_index_lock`` the read-modify-write
    is racy and one save's index entry can clobber the other's."""
    storage, backend = _make_storage("arc", monkeypatch)

    def _save(job_id: str) -> None:
        storage.save(job_record(job_id=job_id))

    threads = [threading.Thread(target=_save, args=(f"j{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    import json

    body, _ = backend.store["arc/jobs_index.json"]
    index = json.loads(body.decode("utf-8"))
    assert sorted(index) == [f"j{i}" for i in range(8)]


def test_unchanged_result_and_inputs_are_written_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metadata-only saves do not re-upload the same inputs or result bytes."""
    storage, backend = _make_storage("arc", monkeypatch)
    rec = job_record(
        job_id="job-1",
        status="running",
        result=LumilakeResponse(
            outputs={"round": {"plan": [], "results": [{"x": "y" * 4096}]}}
        ),
    )
    rec.inputs = {"g": {"Sym": ["NVDA"]}}
    puts: list[str] = []
    original_put = backend.put_blob

    def _counting_put(key: str, body: bytes, content_type: str) -> None:
        puts.append(key)
        original_put(key, body, content_type)

    monkeypatch.setattr(job_storage_module.lumid_data_client, "put_blob", _counting_put)
    storage.save(rec)
    rec.status = JobStatus.COMPLETED
    rec.progress.execution.completed = True
    storage.save(rec)

    assert puts.count("arc/job-1/result.json") == 1
    assert puts.count("arc/job-1/inputs.json") == 1
    assert puts.count("arc/job-1/progress.json") == 2
    loaded = storage.load("job-1")
    assert loaded is not None
    assert rec.result is not None
    assert loaded["result"] == rec.result.model_dump(mode="json")


def test_changed_result_is_written_again(monkeypatch: pytest.MonkeyPatch) -> None:
    storage, _ = _make_storage("arc", monkeypatch)
    rec = job_record(
        job_id="job-2",
        status="running",
        result=LumilakeResponse(outputs={"g1": {"out": ["one"]}}),
    )
    storage.save(rec)
    rec.result = LumilakeResponse(outputs={"g1": {"out": ["two"]}})
    storage.save(rec)

    loaded = storage.load("job-2")
    assert loaded is not None
    assert rec.result is not None
    assert loaded["result"] == rec.result.model_dump(mode="json")
