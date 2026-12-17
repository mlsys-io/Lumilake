import logging

import pytest

from lumilake_server.utils.spans import span


def test_span_logs_name_label_and_elapsed(caplog: pytest.LogCaptureFixture) -> None:
    log = logging.getLogger("test.spans")
    with caplog.at_level(logging.INFO, logger="test.spans"):
        with pytest.raises(RuntimeError):
            with span("blob_write", logger=log, task="tsk-1"):
                raise RuntimeError("boom")
    msg = caplog.records[-1].getMessage()
    assert "span=blob_write" in msg and "task=tsk-1" in msg and "elapsed_s=" in msg
