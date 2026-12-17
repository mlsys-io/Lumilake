"""Process-level timing spans for the round-finalisation path.

Each span logs its wall duration under a fixed name at INFO so the server log
carries per-boundary timings without an external tracer.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager

from lumilake.log import Logger, get_default_logger


@contextmanager
def span(name: str, *, logger: Logger | None = None, **labels: str) -> Iterator[None]:
    """Time a labelled block and log its duration when it exits."""
    started_at = time.monotonic()
    try:
        yield
    finally:
        elapsed_s = time.monotonic() - started_at
        target = logger if logger is not None else get_default_logger()
        detail = " ".join(f"{key}={value}" for key, value in labels.items())
        suffix = f" {detail}" if detail else ""
        target.info("span=%s elapsed_s=%.4f%s", name, elapsed_s, suffix)


def span_since(
    name: str, started_at: float, *, logger: Logger | None = None, **labels: str
) -> None:
    """Log a span that opened at ``started_at`` (a ``time.monotonic()`` value)."""
    elapsed_s = time.monotonic() - started_at
    target = logger if logger is not None else get_default_logger()
    detail = " ".join(f"{key}={value}" for key, value in labels.items())
    suffix = f" {detail}" if detail else ""
    target.info("span=%s elapsed_s=%.4f%s", name, elapsed_s, suffix)
