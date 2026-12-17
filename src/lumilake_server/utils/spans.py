"""Process-level timing spans: log each boundary's wall duration at INFO."""

import time
from collections.abc import Iterator
from contextlib import contextmanager

from lumilake.log import Logger, get_default_logger


def span_since(
    name: str, started_at: float, *, logger: Logger | None = None, **labels: str
) -> None:
    """Log a span that opened at ``started_at`` (a ``time.monotonic()`` value)."""
    detail = " ".join(f"{key}={value}" for key, value in labels.items())
    target = logger if logger is not None else get_default_logger()
    target.info(
        "span=%s elapsed_s=%.4f%s",
        name,
        time.monotonic() - started_at,
        f" {detail}" if detail else "",
    )


@contextmanager
def span(name: str, *, logger: Logger | None = None, **labels: str) -> Iterator[None]:
    """Time a labelled block and log its duration when it exits."""
    started_at = time.monotonic()
    try:
        yield
    finally:
        span_since(name, started_at, logger=logger, **labels)
