import logging

import pytest

from lumilake_server.utils.spans import span


def test_span_logs_name_label_and_elapsed(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("test.spans")
    with caplog.at_level(logging.INFO, logger="test.spans"):
        with pytest.raises(RuntimeError):
            with span("blob_write", logger=logger, task="tsk-1"):
                raise RuntimeError("boom")
    message = caplog.records[-1].getMessage()
    assert "span=blob_write" in message and "task=tsk-1" in message
    assert "elapsed_s=" in message
