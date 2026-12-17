"""Process-level timing spans for the round-finalisation path.

Each span is a context manager that records its wall duration under a name
and logs it at INFO so the server log carries per-boundary timings without an
external tracer. A completed span is also appended to a bounded in-process
ring so callers and tests can read recent durations directly.
"""

import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from pydantic import BaseModel, Field

from lumilake.log import Logger, get_default_logger

SPAN_LOGGER_NAME = "TimingSpan"


class SpanRecord(BaseModel):
    """One completed span: its name, wall seconds and monotonic start."""

    name: str
    elapsed_s: float = Field(description="Wall-clock seconds the span covered.")
    started_at: float = Field(description="time.monotonic() when the span opened.")


class SpanRecorder:
    """Keeps the most recent completed spans and their counts by name."""

    def __init__(self, max_records: int = 4096) -> None:
        self._max_records = max_records
        self._records: list[SpanRecord] = []
        self._counts: Counter[str] = Counter()

    def append(self, record: SpanRecord) -> None:
        self._records.append(record)
        self._counts[record.name] += 1
        if len(self._records) > self._max_records:
            del self._records[: len(self._records) - self._max_records]

    def drain(self) -> list[SpanRecord]:
        """Return and clear the recorded spans, in completion order."""
        records = self._records
        self._records = []
        return records

    def count(self, name: str) -> int:
        return self._counts[name]

    def clear(self) -> None:
        self._records.clear()
        self._counts.clear()


_recorder = SpanRecorder()


def span_recorder() -> SpanRecorder:
    return _recorder


@dataclass(slots=True)
class ActiveSpan:
    """Handle yielded by :func:`span` so a caller can attach attributes."""

    name: str
    started_at: float
    labels: dict[str, str]


@contextmanager
def span(
    name: str,
    *,
    logger: Logger | None = None,
    **labels: str,
) -> Iterator[ActiveSpan]:
    """Time a labelled block and log its duration when it exits."""
    started_at = time.monotonic()
    active = ActiveSpan(name=name, started_at=started_at, labels=dict(labels))
    try:
        yield active
    finally:
        elapsed_s = time.monotonic() - started_at
        _recorder.append(
            SpanRecord(name=name, elapsed_s=elapsed_s, started_at=started_at)
        )
        target = logger if logger is not None else get_default_logger()
        detail = " ".join(f"{key}={value}" for key, value in active.labels.items())
        suffix = f" {detail}" if detail else ""
        target.info("span=%s elapsed_s=%.4f%s", name, elapsed_s, suffix)
