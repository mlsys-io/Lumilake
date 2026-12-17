import logging

import pytest

from lumilake_server.utils.spans import span, span_recorder


def test_completed_span_is_logged_and_recorded(
    caplog: pytest.LogCaptureFixture,
) -> None:
    span_recorder().clear()
    logger = logging.getLogger("test.spans")
    with caplog.at_level(logging.INFO, logger="test.spans"):
        with span("result_fetch", logger=logger, task="tsk-1"):
            pass

    records = span_recorder().drain()
    assert [record.name for record in records] == ["result_fetch"]
    assert records[0].elapsed_s >= 0.0
    assert any(
        "span=result_fetch" in entry.getMessage() and "task=tsk-1" in entry.getMessage()
        for entry in caplog.records
    )


def test_span_is_recorded_when_block_raises() -> None:
    span_recorder().clear()
    with pytest.raises(RuntimeError):
        with span("blob_write", kind="json"):
            raise RuntimeError("boom")

    records = span_recorder().drain()
    assert [record.name for record in records] == ["blob_write"]
    assert span_recorder().count("blob_write") == 1


def test_recorder_drain_clears_pending_records() -> None:
    span_recorder().clear()
    with span("output_dump"):
        pass
    with span("output_dump"):
        pass

    assert [record.name for record in span_recorder().drain()] == [
        "output_dump",
        "output_dump",
    ]
    assert span_recorder().drain() == []
    assert span_recorder().count("output_dump") == 2
