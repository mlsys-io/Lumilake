import logging

import pytest

from lumilake_server.utils.spans import span


def test_span_logs_name_label_and_elapsed(caplog: pytest.LogCaptureFixture) -> None:
    log = logging.getLogger("test.spans")
    with caplog.at_level(logging.INFO, logger="test.spans"):
        with pytest.raises(RuntimeError):
            with span("blob_write", logger=log, task="t1"):
                raise RuntimeError("x")
    assert "span=blob_write elapsed_s=" in caplog.messages[-1]
