import logging

import pytest

from lumilake_server.utils.spans import span


def test_completed_span_is_logged_with_its_label(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logger = logging.getLogger("test.spans")
    with caplog.at_level(logging.INFO, logger="test.spans"):
        with span("result_fetch", logger=logger, task="tsk-1"):
            pass

    messages = [entry.getMessage() for entry in caplog.records]
    assert any(
        "span=result_fetch" in text and "task=tsk-1" in text for text in messages
    )


def test_span_is_logged_when_block_raises(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("test.spans")
    with caplog.at_level(logging.INFO, logger="test.spans"):
        with pytest.raises(RuntimeError):
            with span("blob_write", logger=logger, kind="json"):
                raise RuntimeError("boom")

    assert any("span=blob_write" in entry.getMessage() for entry in caplog.records)
