from lumilake_server.records import JobRecord, JobStatus
from lumilake_server.schemas.io import LocationType, S3Location
from lumilake_server.utils.job_storage import InMemoryJobStorage, _record_payload


def _record(job_id: str, status: JobStatus, submitted_at: str) -> JobRecord:
    return JobRecord(
        job_id=job_id,
        org_id="test-org",
        user_id="test-user",
        status=status,
        submitted_at=submitted_at,
        inputs={},
        output_location={"graph": S3Location(type=LocationType.S3, prefix="out.txt")},
    )


def test_list_summaries_filters_by_status() -> None:
    storage = InMemoryJobStorage()
    storage.save(_record("job-1", JobStatus.PENDING, "2026-02-20T00:00:00+00:00"))
    storage.save(_record("job-2", JobStatus.COMPLETED, "2026-02-21T00:00:00+00:00"))
    storage.save(_record("job-3", JobStatus.RUNNING, "2026-02-22T00:00:00+00:00"))

    items, total = storage.list_summaries(
        org_id="test-org",
        user_id=None,
        job_ids=None,
        statuses={"completed", "pending"},
        page=1,
        page_size=20,
    )

    assert total == 2
    assert [item.job_id for item in items] == ["job-2", "job-1"]


def test_list_summaries_paginates_descending_by_submission_time() -> None:
    storage = InMemoryJobStorage()
    storage.save(_record("job-1", JobStatus.PENDING, "2026-02-20T00:00:00+00:00"))
    storage.save(_record("job-2", JobStatus.PENDING, "2026-02-21T00:00:00+00:00"))
    storage.save(_record("job-3", JobStatus.PENDING, "2026-02-22T00:00:00+00:00"))

    page_1, total = storage.list_summaries(
        org_id="test-org",
        user_id=None,
        job_ids=None,
        statuses=None,
        page=1,
        page_size=2,
    )
    page_2, _ = storage.list_summaries(
        org_id="test-org",
        user_id=None,
        job_ids=None,
        statuses=None,
        page=2,
        page_size=2,
    )

    assert total == 3
    assert [item.job_id for item in page_1] == ["job-3", "job-2"]
    assert [item.job_id for item in page_2] == ["job-1"]


def test_record_payload_stores_every_record_field() -> None:
    record = _record("job-1", JobStatus.PENDING, "2026-02-20T00:00:00+00:00")

    assert set(_record_payload(record)) == set(JobRecord.model_fields)


def test_a_stored_record_loads_back_as_the_same_record() -> None:
    """A record's stored payload validates back to an equal record."""
    record = _record("job-1", JobStatus.RUNNING, "2026-02-20T00:00:00+00:00")
    record.error = "boom"
    record.trace_ids = ["t1"]
    record.workflow_dispatches = []
    reloaded = JobRecord.model_validate(_record_payload(record))
    assert reloaded == record
    assert _record_payload(reloaded) == _record_payload(record)


def test_list_summaries_filters_by_job_ids_before_pagination() -> None:
    storage = InMemoryJobStorage()
    storage.save(_record("job-1", JobStatus.PENDING, "2026-02-20T00:00:00+00:00"))
    storage.save(_record("job-2", JobStatus.PENDING, "2026-02-21T00:00:00+00:00"))
    storage.save(_record("job-3", JobStatus.PENDING, "2026-02-22T00:00:00+00:00"))

    page_1, total = storage.list_summaries(
        org_id="test-org",
        user_id=None,
        job_ids=frozenset({"job-1", "job-3"}),
        statuses=None,
        page=1,
        page_size=1,
    )
    page_2, _ = storage.list_summaries(
        org_id="test-org",
        user_id=None,
        job_ids=frozenset({"job-1", "job-3"}),
        statuses=None,
        page=2,
        page_size=1,
    )

    assert total == 2
    assert [item.job_id for item in page_1] == ["job-3"]
    assert [item.job_id for item in page_2] == ["job-1"]


def test_iter_summaries_filters_by_status() -> None:
    storage = InMemoryJobStorage()
    storage.save(_record("job-1", JobStatus.PENDING, "2026-02-20T00:00:00+00:00"))
    storage.save(_record("job-2", JobStatus.RUNNING, "2026-02-21T00:00:00+00:00"))
    storage.save(_record("job-3", JobStatus.COMPLETED, "2026-02-22T00:00:00+00:00"))

    in_flight = {s.job_id for s in storage.iter_summaries({"pending", "running"})}
    assert in_flight == {"job-1", "job-2"}

    all_ids = {s.job_id for s in storage.iter_summaries()}
    assert all_ids == {"job-1", "job-2", "job-3"}
