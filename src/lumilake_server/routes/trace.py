"""Trace forward endpoints — thin wrapper around FlowMesh's analyzer.

Job records carry the FlowMesh workflow ids produced by each run (written
by ``routes/jobs.py`` at finalize). The analyzer payload is imported from
FlowMesh on demand.
"""

import asyncio
import datetime as dt
import json
from collections import defaultdict
from enum import StrEnum
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response
from flowmesh.exceptions import (
    APIError,
    AuthenticationError,
    FlowMeshConnectionError,
    NotFoundError,
)
from flowmesh.models.traces import ProfileSummary
from flowmesh.resources.traces import TraceType
from lumid_hooks import PrincipalContext
from pydantic import BaseModel, Field

from lumilake.log import init_child_logger
from lumilake_hook import ResourceAction, ResourceKind
from lumilake_server.hooks.security import (
    authenticate_request,
    require_permission,
    resolve_accessible_ids,
)
from lumilake_server.records import (
    TERMINAL_JOB_STATUSES,
    JobRecord,
    JobStatus,
    record_from_payload,
)
from lumilake_server.runtime.flowmesh_client import flowmesh_for
from lumilake_server.schemas.response import OkResponse
from lumilake_server.utils.job_storage import (
    InMemoryJobStorage,
    JobStorage,
    get_job_storage,
)

logger = init_child_logger("TraceRoutes")

router = APIRouter(prefix="/trace", tags=["Trace"])


class TraceStatus(StrEnum):
    """Whether a trace's source jobs all succeeded."""

    OK = "ok"
    ERROR = "error"


class TraceListItem(BaseModel):
    trace_id: str
    status: TraceStatus = Field(
        description=(
            "Trace availability: ``ok`` when at least one source job "
            "finalized successfully; ``error`` when every source job failed."
        )
    )
    synced_at: dt.datetime | None = None
    source_job_ids: list[str] = Field(default_factory=list)
    job_count: int
    error: str | None = None


class TraceListPayload(BaseModel):
    items: list[TraceListItem] = Field(default_factory=list)
    count: int


class TracePayload(BaseModel):
    trace_id: str = Field(description="FlowMesh workflow id.")
    status: TraceStatus = Field(
        description=(
            "Trace status: ``ok`` when FlowMesh returned a payload, "
            "``error`` when the fetch failed."
        )
    )
    trace: ProfileSummary | None = Field(
        default=None,
        description="FlowMesh trace analysis payload, forwarded as-is.",
    )
    error: str | None = Field(default=None, description="Trace error, if any.")


def _iter_job_records(
    storage: JobStorage | None = None,
    *,
    org_id: str,
    job_ids: frozenset[str] | None,
    page_size: int = 200,
    max_pages: int = 25,
) -> list[JobRecord]:
    """Load full job records, newest-first.

    Bounded by ``page_size * max_pages`` — 5000 jobs by default. Reading
    each record is one blob fetch via ``PersistentJobStorage.load``, so
    this is deliberately capped. The trace UI lists the most recent N
    synced traces; unbounded pagination would cost too much per hit.
    """
    if storage is None:
        storage = get_job_storage()
    records: list[JobRecord] = []
    for page in range(1, max_pages + 1):
        summaries, total = storage.list_summaries(
            org_id=org_id,
            user_id=None,
            job_ids=job_ids,
            statuses=None,
            page=page,
            page_size=page_size,
        )
        if not summaries:
            break
        for summary in summaries:
            record = storage.load(summary.job_id)
            if record is None:
                continue
            try:
                records.append(record_from_payload(record))
            except ValueError:
                logger.warning("Skipping unreadable job record %s", summary.job_id)
        if page * page_size >= total:
            break
    return records


async def _collect_job_records(
    *,
    org_id: str,
    job_ids: frozenset[str] | None,
) -> list[JobRecord]:
    storage = get_job_storage()
    if isinstance(storage, InMemoryJobStorage):
        return _iter_job_records(storage, org_id=org_id, job_ids=job_ids)
    return await asyncio.to_thread(
        _iter_job_records,
        org_id=org_id,
        job_ids=job_ids,
    )


def _trace_ids_from_record(record: JobRecord) -> list[str]:
    return [t.strip() for t in record.trace_ids if t.strip()]


def _finished_at(record: JobRecord) -> dt.datetime | None:
    if not record.finished_at:
        return None
    try:
        return dt.datetime.fromisoformat(record.finished_at.replace("Z", "+00:00"))
    except ValueError:
        return None


async def _fetch_profile(
    request: Request, workflow_id: str
) -> tuple[ProfileSummary | None, str | None]:
    """Forward to FlowMesh's analyzer; return ``(payload, error)``."""
    try:
        return await flowmesh_for(request).traces.analyze(workflow_id), None
    except Exception as exc:
        return None, f"trace fetch failed: {exc}"


@router.get(
    "",
    summary="List execution traces",
    description=(
        "List FlowMesh workflow ids recorded on completed jobs. Sourced "
        "from ``JobStorage``; FlowMesh is not contacted here — use "
        "``GET /trace/{trace_id}`` to fetch a payload."
    ),
    response_model=OkResponse[TraceListPayload],
    status_code=status.HTTP_200_OK,
)
async def list_execution_traces(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    principal: PrincipalContext = Depends(authenticate_request),
) -> dict[str, Any]:
    hook_logger = request.app.state.logger
    await require_permission(
        principal,
        ResourceKind.TRACE,
        None,
        ResourceAction.READ,
        hook_logger,
    )
    await require_permission(
        principal,
        ResourceKind.JOB,
        None,
        ResourceAction.READ,
        hook_logger,
    )
    readable_job_ids = await resolve_accessible_ids(
        principal,
        ResourceKind.JOB,
        ResourceAction.READ,
        hook_logger,
    )
    records = await _collect_job_records(
        org_id=principal.org_id,
        job_ids=readable_job_ids,
    )
    readable_trace_ids = await resolve_accessible_ids(
        principal,
        ResourceKind.TRACE,
        ResourceAction.READ,
        hook_logger,
    )

    grouped: dict[str, list[JobRecord]] = defaultdict(list)
    for record in records:
        for trace_id in _trace_ids_from_record(record):
            if readable_trace_ids is not None and trace_id not in readable_trace_ids:
                continue
            grouped[trace_id].append(record)

    items: list[TraceListItem] = []
    for trace_id, trace_records in grouped.items():
        ok_records = [r for r in trace_records if r.status is JobStatus.COMPLETED]
        normalized_status = TraceStatus.OK if ok_records else TraceStatus.ERROR
        head = ok_records[0] if ok_records else trace_records[0]
        source_jobs = sorted(
            {rec.job_id.strip() for rec in trace_records if rec.job_id}
        )
        items.append(
            TraceListItem(
                trace_id=trace_id,
                status=normalized_status,
                synced_at=_finished_at(head),
                source_job_ids=source_jobs,
                job_count=len(source_jobs),
                error=head.error.strip() or None if head.error is not None else None,
            )
        )
    items = sorted(
        items,
        key=lambda item: item.synced_at or dt.datetime.min.replace(tzinfo=dt.UTC),
        reverse=True,
    )[:limit]
    return {
        "ok": True,
        "data": {
            "items": [item.model_dump(mode="json") for item in items],
            "count": len(items),
        },
    }


@router.get(
    "/{trace_id}",
    summary="Get FlowMesh trace analysis",
    description=(
        "Forward a FlowMesh workflow id to FlowMesh's trace analyzer and "
        "return the ``ProfileSummary`` payload as-is. The requested "
        "``trace_id`` must match a FlowMesh workflow recorded on a job."
    ),
    response_description="FlowMesh trace analysis payload.",
    status_code=status.HTTP_200_OK,
    response_model=OkResponse[TracePayload],
    openapi_extra={
        "responses": {
            "404": {"description": "Trace id not found"},
        },
    },
)
async def get_execution_trace(
    request: Request,
    trace_id: str,
    principal: PrincipalContext = Depends(authenticate_request),
) -> OkResponse[TracePayload]:
    hook_logger = request.app.state.logger
    await require_permission(
        principal,
        ResourceKind.JOB,
        None,
        ResourceAction.READ,
        hook_logger,
    )
    readable_job_ids = await resolve_accessible_ids(
        principal,
        ResourceKind.JOB,
        ResourceAction.READ,
        hook_logger,
    )
    records = await _collect_job_records(
        org_id=principal.org_id,
        job_ids=readable_job_ids,
    )
    source_records = [
        record for record in records if trace_id in _trace_ids_from_record(record)
    ]
    if not source_records:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="trace id not found",
        )
    await require_permission(
        principal,
        ResourceKind.TRACE,
        trace_id,
        ResourceAction.READ,
        hook_logger,
    )
    # Forward whether or not source jobs are completed: FlowMesh records spans
    # as they happen, so a partially-failed run still has a fetchable trace —
    # which is exactly when an operator needs it for debugging.
    payload, err = await _fetch_profile(request, trace_id)
    trace_status = (
        TraceStatus.OK if payload is not None and err is None else TraceStatus.ERROR
    )
    return OkResponse[TracePayload](
        ok=trace_status is TraceStatus.OK,
        data=TracePayload(
            trace_id=trace_id,
            status=trace_status,
            trace=payload,
            error=err,
        ),
    )


async def _fetch_flowmesh_spans(
    request: Request, job_id: str, workflow_ids: list[str]
) -> list[str]:
    """FlowMesh span rows of each workflow; an unreadable workflow is an error."""
    fm = flowmesh_for(request)
    rows: list[str] = []
    for workflow_id in workflow_ids:
        try:
            async for row in fm.traces.fetch(workflow_id, TraceType.SPANS):
                rows.append(json.dumps(row, ensure_ascii=False))
        except NotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"FlowMesh workflow '{workflow_id}' spans not found for job"
                    f" '{job_id}'"
                ),
            ) from exc
        except (AuthenticationError, APIError, FlowMeshConnectionError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    f"FlowMesh spans of workflow {workflow_id} for job {job_id}"
                    f" could not be read: {exc}"
                ),
            ) from exc
    return rows


@router.get(
    "/jobs/{job_id}/spans",
    summary="Fetch a job's spans (Lumilake and FlowMesh together)",
    description=(
        "NDJSON rows: the job's own spans, its dynamic children's spans, "
        "then each FlowMesh workflow's rows. A FlowMesh workflow whose spans "
        "cannot be read fails the request naming that workflow. A job that "
        "has not finished (pending or running) answers 409."
    ),
    status_code=status.HTTP_200_OK,
    openapi_extra={
        "responses": {
            "404": {"description": "Job not found"},
            "409": {"description": "Job not finished yet"},
            "502": {"description": "FlowMesh workflow spans could not be read"},
        },
    },
)
async def fetch_job_spans(
    job_id: str,
    request: Request,
    principal: PrincipalContext = Depends(authenticate_request),
) -> Response:
    hook_logger = request.app.state.logger
    await require_permission(
        principal,
        ResourceKind.JOB,
        job_id,
        ResourceAction.READ,
        hook_logger,
    )
    storage = get_job_storage()
    record = await asyncio.to_thread(storage.load, job_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="job not found"
        )
    record_obj = record_from_payload(record)
    if record_obj.status not in TERMINAL_JOB_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="job not finished yet",
        )
    child_job_ids = list(record_obj.child_job_ids)
    workflow_ids = [
        workflow_id
        for job in [record_obj, *await _load_child_records(storage, child_job_ids)]
        for workflow_id in _trace_ids_from_record(job)
    ]
    workflow_ids = list(dict.fromkeys(workflow_ids))
    for workflow_id in workflow_ids:
        await require_permission(
            principal,
            ResourceKind.TRACE,
            workflow_id,
            ResourceAction.READ,
            hook_logger,
        )

    body = bytearray()
    for spans_job_id in [job_id, *child_job_ids]:
        rows = await asyncio.to_thread(storage.get_spans, spans_job_id)
        if rows:
            body.extend(rows)

    for row in await _fetch_flowmesh_spans(request, job_id, workflow_ids):
        body.extend((row + "\n").encode("utf-8"))

    return Response(
        bytes(body),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{job_id}-spans.jsonl"'},
    )


async def _load_child_records(
    storage: JobStorage, child_job_ids: list[str]
) -> list[JobRecord]:
    out: list[JobRecord] = []
    for child_id in child_job_ids:
        loaded = await asyncio.to_thread(storage.load, child_id)
        try:
            child = record_from_payload(loaded) if loaded is not None else None
        except ValueError:
            child = None
        if child is None:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    f"child job '{child_id}' record could not be read; its spans"
                    " and workflows are unavailable"
                ),
            )
        out.append(child)
    return out
