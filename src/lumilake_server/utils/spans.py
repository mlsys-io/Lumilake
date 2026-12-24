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

from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Span, StatusCode, Tracer, set_span_in_context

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


class TimedSpan:
    """A span on the current jobs, ended by ``end()`` for blocks kept unindented."""

    def __init__(
        self,
        name: str,
        logger: Logger,
        labels: dict[str, Any],
        targets: list[tuple[Any, Span | None]],
    ) -> None:
        self._name = name
        self._logger = logger
        self._labels = labels
        self._started = time.monotonic()
        start_ns = time.time_ns()
        self._targets = targets
        self._spans = [
            job.start_span(name, parent=parent, start_ns=start_ns, **labels)
            for job, parent in targets
        ]
        for job, _ in targets:
            job._open.append(self)

    def end(self, error: BaseException | None = None) -> None:
        if not self._spans:
            return
        end_ns = time.time_ns()
        for span in self._spans:
            if error is not None:
                span.set_status(StatusCode.ERROR)
                span.record_exception(error)
            span.end(end_time=end_ns)
        for job, _ in self._targets:
            if self in job._open:
                job._open.remove(self)
        self._spans = []
        span_since(self._name, self._started, logger=self._logger, **self._labels)


class JobSpans:
    """Spans of one job; written once as ``<job_id>/spans.jsonl`` at the end."""

    def __init__(self, job_id: str, parent_job_id: str | None = None) -> None:
        self.job_id = job_id
        self.rows: list[str] = []
        self.execute_span: Span | None = None
        self._open: list[TimedSpan] = []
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

    def start_span(
        self,
        name: str,
        parent: Span | None = None,
        start_ns: int | None = None,
        **labels: Any,
    ) -> Span:
        """Start a span under ``parent``, or under the job's root."""
        parent_ctx = self.context() if parent is None else set_span_in_context(parent)
        span = self._tracer.start_span(
            name, context=parent_ctx, attributes=dict(labels), start_time=start_ns
        )
        if name == "execute":
            self.execute_span = span
        return span

    def timed(self, name: str, logger: Logger, **labels: Any) -> TimedSpan:
        """A span under the root, ended by ``end()`` (used outside a job context)."""
        return TimedSpan(name, logger, labels, [(self, None)])

    def close(self) -> None:
        for timed in list(self._open):
            timed.end(error=RuntimeError("job ended with span open"))
        if self._root.is_recording():
            self._root.end()

    def rows_jsonl(self) -> bytes:
        return "".join(row + "\n" for row in self.rows).encode("utf-8")


_CURRENT: ContextVar[tuple[JobSpans, ...]] = ContextVar(
    "lumilake_job_spans", default=()
)
# Parent stack of the current context, one entry per current job: () outside a
# batch scope, and (None,) inside a job task until a span opens. A server
# batch task (job_spans_scope) has no active parent, so its spans hang under
# the job's open execute span, or under the root when there is none.
_ACTIVE: ContextVar[tuple[Span | None, ...]] = ContextVar(
    "lumilake_job_span_stack", default=()
)
# Jobs running on this server process, by job id. A server batch task belongs
# to no single job context; it names its member jobs and records into each.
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
    jobs = _CURRENT.get()
    return jobs[0] if jobs else None


@contextmanager
def job_spans_scope(job_ids: Iterable[str]) -> Iterator[list[JobSpans]]:
    """Record spans into each named job: set inside a server batch task."""
    jobs = job_spans_for(job_ids)
    token: Token[tuple[JobSpans, ...]] = _CURRENT.set(tuple(jobs))
    active_token: Token[tuple[Span | None, ...]] = _ACTIVE.set(())
    try:
        yield jobs
    finally:
        _ACTIVE.reset(active_token)
        _CURRENT.reset(token)


@contextmanager
def no_job_spans() -> Iterator[None]:
    """Keep work outside a job (shared index writes) out of any job's rows."""
    token: Token[tuple[JobSpans, ...]] = _CURRENT.set(())
    try:
        yield
    finally:
        _CURRENT.reset(token)


@contextmanager
def job_span_context(job: JobSpans) -> Iterator[JobSpans]:
    """Bind ``job`` as current inside this task; carries into child tasks."""
    token: Token[tuple[JobSpans, ...]] = _CURRENT.set((job,))
    active_token: Token[tuple[Span | None, ...]] = _ACTIVE.set((None,))
    register_job_spans(job)
    try:
        yield job
    finally:
        unregister_job_spans(job.job_id)
        _ACTIVE.reset(active_token)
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


def _targets() -> list[tuple[JobSpans, Span | None]]:
    jobs = _CURRENT.get()
    if not jobs:
        return []
    active = _ACTIVE.get()
    if len(active) == len(jobs):
        return list(zip(jobs, active))
    return [(job, job.execute_span) for job in jobs]


def timed_span(name: str, logger: Logger, **labels: Any) -> TimedSpan:
    """Start a span on the current jobs; call ``end()`` when the block is done."""
    return TimedSpan(name, logger, labels, _targets())


@contextmanager
def span(name: str, logger: Logger, **labels: str | int) -> Iterator[None]:
    """Time a labelled block, log its duration, and record it on the current job."""
    started_at = time.monotonic()
    start_ns = time.time_ns()
    children = [
        job.start_span(name, parent=parent, start_ns=start_ns, **labels)
        for job, parent in _targets()
    ]
    active_token: Token[tuple[Span | None, ...]] | None = None
    if children:
        active_token = _ACTIVE.set(tuple(children))
    error: BaseException | None = None
    try:
        yield
    except BaseException as raised:
        error = raised
        raise
    finally:
        if active_token is not None:
            _ACTIVE.reset(active_token)
        end_ns = time.time_ns()
        for child in children:
            if error is not None:
                child.set_status(StatusCode.ERROR)
                child.record_exception(error)
            child.end(end_time=end_ns)
        span_since(name, started_at, logger=logger, **labels)
