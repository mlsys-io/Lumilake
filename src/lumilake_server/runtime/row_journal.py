"""Durable journal for one row-repeat execution.

The owner journals service submit ids before starting a service, every
submitted step before its send, every settled reply with its actual usage
before the controller releases credits or successors, and every committed row,
all through one bounded off-loop writer. Records are group-committed into
digest-named segment blobs, and an ordered manifest lists the segments and the
services of the execution so a restart can sweep journaled submissions.
"""

import asyncio
import hashlib
import json
import time
from collections import deque
from collections.abc import Callable
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepMessage,
    StepOutcome,
    StepResult,
    StepUsage,
)
from lumilake_server.utils.job_storage import JobStorage

JOURNAL_PREFIX = "row-journal"
SEGMENT_SUFFIX = ".jsonl"
MANIFEST_NAME = "manifest.json"
SEGMENT_CONTENT_TYPE = "application/x-ndjson"


class JournalService(StrEnum):
    """Which long-lived service an execution started."""

    SERVE = "serve"
    PYTHON = "python"


class JournalSide(StrEnum):
    """Which half of the combined sink ran a step."""

    CHAT = "chat"
    PYTHON = "python"


class JournalRecordKind(StrEnum):
    """The kind of one journal line."""

    SERVICE_ISSUE = "service_issue"
    SERVICE_STARTED = "service_started"
    STEP_ISSUE = "step_issue"
    STEP_RESULT = "step_result"
    ROW_COMMIT = "row_commit"


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ServiceIssueRecord(_Record):
    """A service submit id, journaled before its workflow is submitted."""

    kind: Literal[JournalRecordKind.SERVICE_ISSUE] = JournalRecordKind.SERVICE_ISSUE
    service: JournalService
    plan_id: str
    submit_id: str
    worker_id: str
    recorded_at: float


class ServiceStartedRecord(_Record):
    """The FlowMesh workflow and task a journaled service submission created."""

    kind: Literal[JournalRecordKind.SERVICE_STARTED] = JournalRecordKind.SERVICE_STARTED
    service: JournalService
    plan_id: str
    submit_id: str
    workflow_id: str
    task_id: str
    recorded_at: float


class StepIssueRecord(_Record):
    """One submitted step, journaled before its send."""

    kind: Literal[JournalRecordKind.STEP_ISSUE] = JournalRecordKind.STEP_ISSUE
    side: JournalSide
    key: StepKey
    route: str | None = None
    input_digests: tuple[str, ...] = ()
    prompt_digest: str | None = None
    recorded_at: float


class StepResultRecord(_Record):
    """One settled step result with its actual usage and reply digest."""

    kind: Literal[JournalRecordKind.STEP_RESULT] = JournalRecordKind.STEP_RESULT
    key: StepKey
    outcome: StepOutcome
    reply: list[JsonValue] = Field(default_factory=list)
    reply_digest: str
    usage: StepUsage | None = None
    error: str | None = None
    late: bool = False
    elapsed_s: float
    recorded_at: float


class RowCommitRecord(_Record):
    """One winning row committed at its input position."""

    kind: Literal[JournalRecordKind.ROW_COMMIT] = JournalRecordKind.ROW_COMMIT
    plan_id: str
    position: int = Field(ge=0)
    row: JsonValue
    recorded_at: float


JournalRecord = Annotated[
    ServiceIssueRecord
    | ServiceStartedRecord
    | StepIssueRecord
    | StepResultRecord
    | RowCommitRecord,
    Field(discriminator="kind"),
]
_RECORD_ADAPTER: TypeAdapter[JournalRecord] = TypeAdapter(JournalRecord)


class ManifestService(_Record):
    """One journaled service of an execution, as the restart sweep sees it."""

    service: JournalService
    plan_id: str
    submit_id: str
    workflow_id: str | None = None
    task_id: str | None = None


class RowJournalManifest(_Record):
    """The execution's ordered segments and journaled services."""

    execution_id: str
    job_id: str
    segments: tuple[str, ...] = ()
    services: tuple[ManifestService, ...] = ()


def digest_text(value: Any) -> str:
    """The SHA-256 digest of one canonical JSON value."""
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prompt_digest(messages: tuple[StepMessage, ...]) -> str:
    """The digest of a chat step's rendered prompt."""
    return digest_text([[message.role, message.content] for message in messages])


def input_digests(inputs: tuple[list[JsonValue], ...]) -> tuple[str, ...]:
    """The digest of each ordered input list a Python step carries."""
    return tuple(digest_text(values) for values in inputs)


def step_issue_record(
    step: ChatStep | PythonStep,
    *,
    now: float,
) -> StepIssueRecord:
    """The issue record of one submitted chat or Python step."""
    if isinstance(step, ChatStep):
        return StepIssueRecord(
            side=JournalSide.CHAT,
            key=step.key,
            prompt_digest=prompt_digest(step.messages),
            recorded_at=now,
        )
    return StepIssueRecord(
        side=JournalSide.PYTHON,
        key=step.key,
        input_digests=input_digests(step.inputs),
        recorded_at=now,
    )


def step_result_record(
    result: StepResult,
    *,
    elapsed_s: float,
    late: bool = False,
    now: float,
) -> StepResultRecord:
    """The result record of one settled step, carrying its actual usage."""
    return StepResultRecord(
        key=result.key,
        outcome=result.outcome,
        reply=list(result.value),
        reply_digest=digest_text(result.value),
        usage=result.usage,
        error=result.error,
        late=late,
        elapsed_s=elapsed_s,
        recorded_at=now,
    )


def row_commit_record(
    *,
    plan_id: str,
    position: int,
    row: JsonValue,
    now: float,
) -> RowCommitRecord:
    """The record of one winning row committed at its input position."""
    return RowCommitRecord(
        plan_id=plan_id,
        position=position,
        row=row,
        recorded_at=now,
    )


class RowJournalError(RuntimeError):
    """The journal could not commit a record; the job fails closed."""


class RowJournal:
    """One execution's journal: bounded writer, group commits and manifest."""

    def __init__(
        self,
        storage: JobStorage,
        job_id: str,
        execution_id: str,
        *,
        max_pending: int = 4096,
        segment_max_bytes: int = 512 * 1024,
        now: Callable[[], float] = time.time,
    ) -> None:
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self._storage = storage
        self._job_id = job_id
        self._execution_id = execution_id
        self._max_pending = max_pending
        self._segment_max_bytes = segment_max_bytes
        self._now = now
        self._pending: deque[tuple[JournalRecord, bytes]] = deque()
        self._pending_bytes = 0
        self._enqueued_seq = 0
        self._committed_seq = 0
        self._segments: list[str] = []
        self._services: dict[str, ManifestService] = {}
        self._wake = asyncio.Event()
        self._space = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._writer: asyncio.Task[None] | None = None
        self._error: BaseException | None = None
        self._closed = False

    @property
    def execution_id(self) -> str:
        return self._execution_id

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(self._segments)

    @property
    def committed_records(self) -> int:
        return self._committed_seq

    @property
    def manifest_key(self) -> str:
        return f"{JOURNAL_PREFIX}/{self._execution_id}/{MANIFEST_NAME}"

    def start(self) -> None:
        if self._writer is not None:
            return
        self._writer = asyncio.create_task(self._run())

    def append_nowait(self, record: JournalRecord) -> None:
        """Queue one record without awaiting a free slot."""
        self._check_open()
        if len(self._pending) >= self._max_pending:
            raise RowJournalError(
                f"row journal is backpressured at {self._max_pending} pending records"
            )
        self._queue(record)

    async def append(self, record: JournalRecord) -> None:
        """Queue one record, waiting while the pending backlog is full."""
        while True:
            self._check_error()
            if len(self._pending) < self._max_pending:
                break
            self._space.clear()
            await self._space.wait()
        self.append_nowait(record)

    def _queue(self, record: JournalRecord) -> None:
        encoded = self._encode(record)
        self._pending.append((record, encoded))
        self._pending_bytes += len(encoded)
        self._enqueued_seq += 1
        if isinstance(record, ServiceIssueRecord):
            self._services[record.submit_id] = ManifestService(
                service=record.service,
                plan_id=record.plan_id,
                submit_id=record.submit_id,
            )
        elif isinstance(record, ServiceStartedRecord):
            existing = self._services.get(record.submit_id)
            if existing is not None:
                self._services[record.submit_id] = existing.model_copy(
                    update={
                        "workflow_id": record.workflow_id,
                        "task_id": record.task_id,
                    }
                )
        self._idle.clear()
        self._wake.set()

    @staticmethod
    def _encode(record: JournalRecord) -> bytes:
        payload = record.model_dump(mode="json")
        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        return (line + "\n").encode("utf-8")

    def barrier(self) -> int:
        """The sequence number a later :meth:`wait_committed` waits for."""
        return self._enqueued_seq

    async def wait_committed(self, target: int) -> None:
        """Return once every record queued up to ``target`` is committed."""
        self._check_error()
        self._wake.set()
        while self._committed_seq < target:
            self._check_error()
            self._idle.clear()
            if self._committed_seq >= target:
                break
            await self._idle.wait()

    async def flush(self) -> None:
        """Return once every record queued so far is committed and manifest-listed."""
        await self.wait_committed(self._enqueued_seq)

    async def close(self) -> None:
        """Flush every pending record and stop the writer."""
        if self._closed:
            self._check_error()
            return
        try:
            await self.flush()
        finally:
            self._closed = True
            if self._writer is not None:
                self._wake.set()
                task = self._writer
                self._writer = None
                try:
                    await task
                except (asyncio.CancelledError, RuntimeError):
                    pass
        self._check_error()

    def _check_open(self) -> None:
        if self._closed:
            raise RowJournalError("row journal is closed")

    def _check_error(self) -> None:
        if self._error is not None:
            raise RowJournalError(
                f"row journal write failed: {type(self._error).__name__}:"
                f" {self._error}"
            ) from self._error

    async def _run(self) -> None:
        try:
            while True:
                await self._wake.wait()
                self._wake.clear()
                while self._pending:
                    await self._commit_group()
                self._idle.set()
                if self._closed and not self._pending:
                    return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._error = exc
            self._space.set()
            self._idle.set()

    async def _commit_group(self) -> None:
        lines: list[bytes] = []
        records: list[JournalRecord] = []
        size = 0
        while self._pending:
            record, encoded = self._pending[0]
            if records and (
                size + len(encoded) > self._segment_max_bytes
                or len(records) >= self._max_pending
            ):
                break
            self._pending.popleft()
            self._pending_bytes -= len(encoded)
            records.append(record)
            lines.append(encoded)
            size += len(encoded)
        body = b"".join(lines)
        digest = hashlib.sha256(body).hexdigest()
        key = f"{JOURNAL_PREFIX}/{self._execution_id}/segments/{digest}{SEGMENT_SUFFIX}"
        await self._put(key, body, SEGMENT_CONTENT_TYPE)
        self._segments.append(key)
        await self._write_manifest()
        self._committed_seq += len(records)
        self._space.set()

    def services(self) -> tuple[ManifestService, ...]:
        """Every service issue and start queued or committed so far."""
        return tuple(self._services.values())

    def note_service_started(self, record: ServiceStartedRecord) -> None:
        """Record a confirmed service handle before its started write lands."""
        self._services[record.submit_id] = ManifestService(
            service=record.service,
            plan_id=record.plan_id,
            submit_id=record.submit_id,
            workflow_id=record.workflow_id,
            task_id=record.task_id,
        )

    async def _write_manifest(self) -> None:
        manifest = RowJournalManifest(
            execution_id=self._execution_id,
            job_id=self._job_id,
            segments=tuple(self._segments),
            services=tuple(self._services.values()),
        )
        body = json.dumps(
            manifest.model_dump(mode="json"),
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        await self._put(self.manifest_key, body, "application/json")

    async def _put(self, key: str, body: bytes, content_type: str) -> None:
        await asyncio.to_thread(self._storage.save_blob, key, body, content_type)


def parse_manifest(body: bytes) -> RowJournalManifest:
    """Parse one journal manifest blob."""
    return RowJournalManifest.model_validate_json(body)


def parse_segment(body: bytes) -> list[JournalRecord]:
    """Parse one journal segment's lines into typed records."""
    records: list[JournalRecord] = []
    for line in body.splitlines():
        if not line.strip():
            continue
        records.append(_RECORD_ADAPTER.validate_json(line))
    return records


async def load_manifests(storage: JobStorage) -> list[RowJournalManifest]:
    """Read every stored row-journal manifest, skipping unreadable blobs."""
    keys = await storage.alist_blob_keys(f"{JOURNAL_PREFIX}/")
    manifests: list[RowJournalManifest] = []
    for key in keys:
        if not key.endswith(f"/{MANIFEST_NAME}"):
            continue
        try:
            body, _ = await storage.aget_blob(key)
        except Exception:
            continue
        try:
            manifests.append(parse_manifest(body))
        except ValueError:
            continue
    return manifests


def journal_segment_keys(keys: list[str], execution_id: str) -> list[str]:
    """The segment keys of ``execution_id`` in manifest-independent order."""
    prefix = f"{JOURNAL_PREFIX}/{execution_id}/segments/"
    return sorted(key for key in keys if key.startswith(prefix))
