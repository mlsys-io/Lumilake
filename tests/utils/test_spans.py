import asyncio
import json
import logging
import time

import pytest

from lumilake import envs
from lumilake.log import get_default_logger
from lumilake_server.utils import lumid_data_client
from lumilake_server.utils.job_storage import PersistentJobStorage
from lumilake_server.utils.spans import (
    JobSpans,
    job_span_context,
    job_spans_scope,
    register_job_spans,
    span,
    unregister_job_spans,
)


def test_span_logs_name_label_and_elapsed(caplog: pytest.LogCaptureFixture) -> None:
    log = logging.getLogger("test.spans")
    with caplog.at_level(logging.INFO, logger="test.spans"):
        with pytest.raises(RuntimeError):
            with span("blob_write", logger=log, task="t1"):
                raise RuntimeError("x")
    assert "span=blob_write elapsed_s=" in caplog.messages[-1]


async def _run_phased_job(job: JobSpans, pause: float) -> None:
    with job_span_context(job):
        with span("phase_one", logger=logging.getLogger("test.spans")):
            await asyncio.sleep(pause)
            await asyncio.to_thread(time.sleep, pause)


@pytest.mark.asyncio
async def test_concurrent_jobs_do_not_mix_rows() -> None:
    first = JobSpans("req-one")
    second = JobSpans("req-two", parent_job_id="req-parent")
    await asyncio.gather(_run_phased_job(first, 0.01), _run_phased_job(second, 0.01))
    first.close()
    second.close()
    first_rows = [r for r in first.rows_jsonl().decode().splitlines()]
    second_rows = [r for r in second.rows_jsonl().decode().splitlines()]
    assert len(first_rows) == 2
    assert len(second_rows) == 2
    assert first_rows != second_rows
    assert any('"job_id": "req-one"' in r for r in first_rows)
    assert any('"parent_job_id": "req-parent"' in r for r in second_rows)


@pytest.mark.asyncio
async def test_scope_records_into_each_member_job() -> None:
    one = JobSpans("req-a")
    two = JobSpans("req-b")
    register_job_spans(one)
    register_job_spans(two)
    try:
        with job_spans_scope(["req-a", "req-b"]):
            with span("batch_phase", logger=logging.getLogger("test.spans")):
                pass
    finally:
        unregister_job_spans("req-a")
        unregister_job_spans("req-b")
    one.close()
    two.close()
    for job in (one, two):
        rows = job.rows_jsonl().decode().splitlines()
        assert any('"name": "batch_phase"' in r for r in rows)
        assert len(rows) == 2


@pytest.mark.asyncio
async def test_batch_span_nests_under_the_open_execute_span() -> None:
    job = JobSpans("req-batch")
    log = logging.getLogger("test.spans")
    register_job_spans(job)
    try:
        with job_span_context(job):
            with span("execute", logger=log):
                with job_spans_scope(["req-batch"]):
                    with span("optimize", logger=log):
                        pass
    finally:
        unregister_job_spans("req-batch")
    job.close()
    rows = [json.loads(row) for row in job.rows_jsonl().decode().splitlines()]
    by_name = {row["name"]: row for row in rows}
    assert by_name["optimize"]["parent_id"] == by_name["execute"]["context"]["span_id"]


def test_nested_spans_parent_under_active_span() -> None:
    job = JobSpans("req-nested")
    log = logging.getLogger("test.spans")
    with job_span_context(job):
        with span("outer", logger=log):
            with span("inner", logger=log):
                pass
    job.close()
    rows = [r for r in job.rows_jsonl().decode().splitlines()]
    outer = next(r for r in rows if '"name": "outer"' in r)
    inner = next(r for r in rows if '"name": "inner"' in r)
    root = next(r for r in rows if '"name": "job"' in r)
    outer_id = outer.split('"span_id": "')[1].split('"')[0]
    root_id = root.split('"span_id": "')[1].split('"')[0]
    assert f'"parent_id": "{root_id}"' in outer
    assert f'"parent_id": "{outer_id}"' in inner


def test_blob_write_span_reaches_the_server_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "S3_ARCHIVE_PREFIX", "archive")
    monkeypatch.setattr(lumid_data_client, "put_blob", lambda *a: None)
    messages: list[str] = []
    handler = logging.Handler()
    monkeypatch.setattr(handler, "emit", lambda r: messages.append(r.getMessage()))
    server_log = get_default_logger()
    server_log.addHandler(handler)
    try:
        PersistentJobStorage().save_spans("req-blob", b"{}")
    finally:
        server_log.removeHandler(handler)
    assert any(message.startswith("span=blob_write ") for message in messages)
