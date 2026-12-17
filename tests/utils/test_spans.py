import logging

import pytest

from lumilake_server.utils.spans import span


def test_span_logs_its_label_and_logs_a_raising_block(
    caplog: pytest.LogCaptureFixture,
) -> None:
    logger = logging.getLogger("test.spans")
    with caplog.at_level(logging.INFO, logger="test.spans"):
        with span("result_fetch", logger=logger, task="tsk-1"):
            pass
        with pytest.raises(RuntimeError):
            with span("blob_write", logger=logger, kind="json"):
                raise RuntimeError("boom")

    messages = [entry.getMessage() for entry in caplog.records]
    assert any("span=result_fetch" in m and "task=tsk-1" in m for m in messages)
    assert any("span=blob_write" in m for m in messages)
