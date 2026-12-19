"""Process-level timing spans: log each boundary's wall duration at INFO."""

import time
from collections.abc import Iterator
from contextlib import contextmanager

from lumilake.log import Logger


def span_since(
    name: str, started_at: float, *, logger: Logger, **labels: str | int
) -> None:
    """Log a span that opened at ``started_at`` (a ``time.monotonic()`` value)."""
    detail = " ".join(f"{key}={value}" for key, value in labels.items())
    logger.info(
        "span=%s elapsed_s=%.4f%s",
        name,
        time.monotonic() - started_at,
        f" {detail}" if detail else "",
    )


@contextmanager
def span(name: str, *, logger: Logger, **labels: str | int) -> Iterator[None]:
    """Time a labelled block and log its duration when it exits."""
    started_at = time.monotonic()
    try:
        yield
    finally:
        span_since(name, started_at, logger=logger, **labels)
