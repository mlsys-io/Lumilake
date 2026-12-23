"""OpenTelemetry spans of one job, rows in the shape FlowMesh's parser reads.

Every row is ``ReadableSpan.to_json()`` like the worker's task spans. Each
job owns its provider and collector; the global provider is never set. The
current job is a ContextVar, so concurrent jobs never mix rows, and the
context carries into ``asyncio.to_thread`` and the tasks a job creates.
"""

import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from threading import Lock
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Span, Tracer, set_span_in_context

from lumilake.log import Logger

_SERVICE_NAME = "lumilake-server"
_TRACER_NAME = "lumilake.server"


class _JobSpanExporter(SpanExporter):
    """Keep one job's finished rows in memory until the job ends."""

    def __init__(self, rows: list[str]) -> None:
        self._rows = rows

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self._rows.extend(span.to_json(indent=None) for span in spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class JobSpans:
    """Spans of one job; written once as ``<job_id>/spans.jsonl`` at the end."""

    def __init__(self, job_id: str, parent_job_id: str | None = None) -> None:
        self.job_id = job_id
        self.rows: list[str] = []
        self._provider = TracerProvider(
            resource=Resource.create({"service.name": _SERVICE_NAME})
        )
        self._provider.add_span_processor(
            SimpleSpanProcessor(_JobSpanExporter(self.rows))
        )
        self._tracer: Tracer = self._provider.get_tracer(_TRACER_NAME)
        attributes: dict[str, Any] = {"job_id": job_id}
        if parent_job_id:
            attributes["parent_job_id"] = parent_job_id
        self._root: Span = self._tracer.start_span("job", attributes=attributes)

    def context(self) -> Context:
        return set_span_in_context(self._root)

    def span(self, name: str, **labels: Any) -> Span:
        """Start a child span of the job's root."""
        return self._tracer.start_span(
            name, context=self.context(), attributes=dict(labels)
        )

    def close(self) -> None:
        if self._root.is_recording():
            self._root.end()

    def rows_jsonl(self) -> bytes:
        return "".join(row + "\n" for row in self.rows).encode("utf-8")


_CURRENT: ContextVar[JobSpans | None] = ContextVar("lumilake_job_spans", default=None)
# Jobs running on this server process, by job id. A batch task belongs to no
# single job context; it names its member jobs and records into each one.
_RUNNING: dict[str, JobSpans] = {}
_RUNNING_LOCK = Lock()


def register_job_spans(job: JobSpans) -> None:
    with _RUNNING_LOCK:
        _RUNNING[job.job_id] = job


def unregister_job_spans(job_id: str) -> None:
    with _RUNNING_LOCK:
        _RUNNING.pop(job_id, None)


def job_spans_for(job_ids: Iterable[str]) -> list[JobSpans]:
    with _RUNNING_LOCK:
        return [job for job_id in job_ids if (job := _RUNNING.get(job_id)) is not None]


def current_job_spans() -> JobSpans | None:
    return _CURRENT.get()


@contextmanager
def job_spans_scope(job_ids: Iterable[str]) -> Iterator[list[JobSpans]]:
    """Record spans into each named job: set inside a server batch task."""
    jobs = job_spans_for(job_ids)
    token: Token[JobSpans | None] = _CURRENT.set(jobs[0] if jobs else None)
    try:
        yield jobs
    finally:
        _CURRENT.reset(token)


@contextmanager
def job_span_context(job: JobSpans) -> Iterator[JobSpans]:
    """Bind ``job`` as current inside this task; carries into child tasks."""
    token: Token[JobSpans | None] = _CURRENT.set(job)
    otel_token = otel_context.attach(job.context())
    try:
        yield job
    finally:
        otel_context.detach(otel_token)
        _CURRENT.reset(token)


def span_since(
    name: str, started_at: float, logger: Logger, **labels: str | int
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
def span(name: str, logger: Logger, **labels: str | int) -> Iterator[None]:
    """Time a labelled block, log its duration, and record it on the current job."""
    started_at = time.monotonic()
    job = _CURRENT.get()
    children = [job.span(name, **labels)] if job is not None else []
    try:
        yield
    finally:
        for child in children:
            child.end()
        span_since(name, started_at, logger=logger, **labels)
