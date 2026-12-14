"""
Flowmesh Submitter - Submit Lumilake logical plans to Flowmesh orchestrator.

This module handles the translation of Lumilake's optimized logical query plans
into Flowmesh task specifications and submits them via HTTP POST.
"""

import asyncio
import copy
import heapq
import json
import mimetypes
import re
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Final

import httpx
import yaml
from flowmesh.exceptions import APIError, CursorExpiredError, FlowMeshConnectionError
from flowmesh.models import WorkerStatus
from flowmesh.models.result import (
    AgentResult,
    AnyExecutorResult,
    APIResult,
    ClassificationResult,
    DataRetrievalItem,
    DataRetrievalResult,
    EchoResult,
    EmbeddingResult,
    InferenceResult,
    OmniText2AudioResult,
    OmniText2GeneralResult,
    OmniText2ImageResult,
    OmniText2SpeechResult,
    OmniText2VideoResult,
    PythonResult,
)
from flowmesh.models.tasks import TaskInfo, TaskStatusPage, TaskStatusRow
from flowmesh.models.workflows import Workflow
from pydantic import BaseModel, Field, StrictInt, ValidationError

from lumilake import envs
from lumilake.log import Logger, LogLevel, init_child_logger
from lumilake_hook import WorkerProfile
from lumilake_server import paths
from lumilake_server.data_specs import (
    PYTHON_TASK_TYPE,
    DataFrame,
    ListData,
    NodeRead,
    PythonData,
    RetrievalData,
)
from lumilake_server.runtime import python_step
from lumilake_server.runtime.flowmesh_client import (
    flowmesh_for_context,
    flowmesh_for_server,
    is_api_origin_trusted,
    resolve_api_credential,
)
from lumilake_server.runtime.lambda_task_helpers import serialized_table, table_rows
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.protocol import HardwareRequirements, RequestCancelledError
from lumilake_server.runtime.record_keys import is_child_count_key
from lumilake_server.runtime.record_store import (
    RecordClash,
    RecordConflict,
    RecordEntry,
)
from lumilake_server.runtime.record_writer import (
    NodeRecords,
    Publication,
    RecordWriter,
    content_addressed,
    read_back_records,
    reads_unversioned,
    resolve_plans,
)
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.reuse_planner import (
    RecordDecision,
    ReusePlan,
    ReusePlanner,
    partially_servable,
    rebuilt_output,
    records_from_entries,
    without_hits,
    writer_records,
)
from lumilake_server.runtime.runtime_graph import (
    _API_CREDENTIAL_PLACEHOLDER,
    Roles,
    RuntimeGraph,
    RuntimeGraphBuilder,
)
from lumilake_server.runtime.runtime_ops import RuntimeOp
from lumilake_server.runtime.sensitive import redact_secrets_in_text, redact_sensitive
from lumilake_server.runtime.worker_capability import worker_profile
from lumilake_server.schemas.progress import (
    BatchNodeStats,
    BatchProgress,
    BatchProgressEntry,
    BatchStatus,
    OverallProgress,
    ProgressDetails,
    ProgressStep,
    RuntimeStatus,
)
from lumilake_server.schemas.record import DecisionState, StoreRefusal
from lumilake_server.utils.job_storage import ArchiveError, get_job_storage
from lumilake_server.utils.retrieval_spec import ROWS_ONE

TERMINAL_STATUSES = {"DONE", "FAILED"}
_MAX_MODEL_LEVELS = 8
"""How many model depths a reusing job plans and dispatches, one round each:
the model ops that share a depth run in that round's one sub-run, so a chain
that keeps finding a deeper level cannot loop without bound."""
_STATUS_POLL_FIELDS: Final = ["status", "error", "last_error"]


@dataclass(frozen=True)
class DataCredential:
    """A lum.id/data job's worker-facing data URL and job-scoped token."""

    url: str
    token: str


@dataclass
class DispatchCredentials:
    """Per-request in-process credentials: the FlowMesh transport token, the
    caller-supplied API credential, and the lum.id/data job's data credential,
    resolved at dispatch and never persisted."""

    runtime_token: str | None = None
    api_credential: str | None = None
    data_credential: DataCredential | None = None


def _rewrite_data_credentials(value: Any, credential: DataCredential) -> None:
    """Replace ``lumid_data_token`` / ``lumid_data_url`` in every dict of a task
    spec (DataRetrievalOp ``data`` specs and s3 list-input ``lumid_cfg``)."""
    if isinstance(value, dict):
        if "lumid_data_token" in value:
            value["lumid_data_token"] = credential.token
            if "lumid_data_url" in value:
                value["lumid_data_url"] = credential.url
        for item in value.values():
            _rewrite_data_credentials(item, credential)
    elif isinstance(value, list):
        for item in value:
            _rewrite_data_credentials(item, credential)


@dataclass(frozen=True)
class _PhaseRecords:
    """What a structural phase hands the plan: the re-ran reads' content values,
    and the entries each phase step holds, served or written, by node id. A
    partly served step is left for the plan to probe."""

    content: dict[str, NodeRecords] = field(default_factory=dict)
    written: dict[str, list[RecordEntry]] = field(default_factory=dict)


def _keyed_entries(
    planned: RuntimeGraph, stored: Mapping[str, NodeRecords]
) -> dict[str, list[RecordEntry]]:
    """A phase's served steps' own records, by node id: the entries a plan
    serves answer per record, so a step the store holds whole stays a probe.

    A child count entry is not a record of its step, so it leaves the step
    keyed by the children it does hold."""
    return {
        node_id: keyed
        for node_id, node_records in stored.items()
        if node_id in planned.nodes
        and node_records.keyed
        and (keyed := _own_records(node_records))
    }


def _own_records(node_records: NodeRecords) -> list[RecordEntry]:
    """The entries that name a step's own records, without an expand's counts."""
    return _own_entries(node_records.entries)


def _own_entries(entries: Sequence[RecordEntry]) -> list[RecordEntry]:
    """A write's entries that name its step's own records, without an expand's
    counts, which are not a record of the step."""
    return [entry for entry in entries if not is_child_count_key(entry.address.record)]


def _own_written(
    written: dict[str, list[RecordEntry]],
) -> dict[str, list[RecordEntry]]:
    """A fresh write's entries by node id, without an expand's counts: a count
    entry is not a record of its step, so no reader takes it for a row."""
    return {
        node_id: own
        for node_id, entries in written.items()
        if (own := _own_entries(entries))
    }


def _batch_reuses_as_one(request_info: RequestInfo) -> bool:
    """Whether every member of the batch asked for reuse under one round."""
    if not request_info.member_reuse:
        return request_info.reuse_records
    return all(request_info.member_reuse.values()) and (
        len(set(request_info.member_rounds.values())) <= 1
    )


def resolve_cpu(hardware: HardwareRequirements | None) -> int:
    if hardware is not None and hardware.cpu is not None:
        return hardware.cpu
    return envs.HARDWARE_CPU_REQUIREMENT


def resolve_memory(hardware: HardwareRequirements | None) -> str:
    if hardware is not None and hardware.memory is not None:
        return hardware.memory
    return envs.HARDWARE_MEMORY_REQUIREMENT


def _resolve_gpu_count(hardware: HardwareRequirements | None) -> int:
    if hardware is not None and hardware.gpu is not None:
        return hardware.gpu
    return envs.HARDWARE_GPU_REQUIREMENT


def _dump_task_spec_yaml(task_spec: dict[str, Any]) -> tuple[str, str]:
    """The submit YAML and its redacted archive copy, dumped for one task."""
    return (
        yaml.dump(
            task_spec,
            Dumper=yaml.CSafeDumper,
            default_flow_style=False,
            sort_keys=False,
        ),
        yaml.dump(
            redact_sensitive(task_spec),
            Dumper=yaml.CSafeDumper,
            default_flow_style=False,
            sort_keys=False,
        ),
    )


def _resolve_gpu_memory(hardware: HardwareRequirements | None) -> str:
    if hardware is not None and hardware.gpu_memory is not None:
        return hardware.gpu_memory
    return envs.HARDWARE_GPU_MEMORY_REQUIREMENT


def _select_dataframe_column(value: Any, attr: str) -> Any:
    """Select a column from a serialized DataFrame mapping (``{"df": "<json>"}``)
    as a list in row order, or ``None`` if ``value`` is not such a mapping."""
    if not isinstance(value, Mapping) or list(value) != ["df"]:
        return None
    if not isinstance(value["df"], str):
        return None
    try:
        decoded = json.loads(value["df"])
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded, Mapping):
        return None
    column = decoded.get(attr)
    if not isinstance(column, Mapping):
        return None
    try:
        ordered = sorted(column, key=int)
    except (TypeError, ValueError):
        ordered = list(column)
    return [column[k] for k in ordered]


def _walk_output_path(
    item: Mapping[str, Any], parts: Sequence[str | int], output_op_id: str
) -> Any:
    """Walk a dot path through a result item; JSON-decode intermediate string
    fields so DataFrame-serialized columns (e.g. ``items.table.symbol``)
    traverse cleanly."""
    value: Any = item
    walked: list[str | int] = []
    for part in _walk_parts(parts):
        walked.append(part)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as exc:
                here = paths.ITEMS + _dot_path(walked)
                raise RuntimeError(
                    f"output node {output_op_id} cannot descend into non-JSON string "
                    f"'{here}': {value!r}"
                ) from exc
        if isinstance(part, int):
            if isinstance(value, list) and all(isinstance(v, list) for v in value):
                value = [_walk_output_path(v, (part,), output_op_id) for v in value]
            elif not isinstance(value, list) or not -len(value) <= part < len(value):
                here = paths.ITEMS + _dot_path(walked)
                raise RuntimeError(
                    f"output node {output_op_id} item missing index in the path "
                    f"'{here}' read from {item}"
                )
            else:
                value = value[part]
            continue
        if isinstance(value, list) and all(isinstance(v, Mapping) for v in value):
            value = [_walk_output_path(v, (part,), output_op_id) for v in value]
            continue
        column = _select_dataframe_column(value, part)
        if column is not None:
            value = column
        elif isinstance(value, Mapping) and part not in value and (value.get("error")):
            # A failed row carries its failure instead of a body, so a read of the
            # absent field yields null rather than failing.
            value = None
        elif not isinstance(value, Mapping) or part not in value:
            here = paths.ITEMS + _dot_path(walked)
            raise RuntimeError(
                f"output node {output_op_id} item missing field at path '{here}': "
                f"{item}"
            )
        else:
            value = value[part]
    return value


_ITEM_RESULTS: Final = (
    InferenceResult,
    ClassificationResult,
    DataRetrievalResult,
    AgentResult,
    APIResult,
    EchoResult,
    OmniText2ImageResult,
    OmniText2SpeechResult,
    OmniText2AudioResult,
    OmniText2GeneralResult,
    OmniText2VideoResult,
)


def _result_items(result: AnyExecutorResult) -> list[dict[str, Any]] | None:
    """A result's ``items`` as JSON, or ``None`` when its type has no items.

    Every item-bearing result the SDK builds carries a list, so an empty one is
    an empty output.
    """
    if not isinstance(result, _ITEM_RESULTS):
        return None
    return [item.model_dump(mode="json") for item in result.items]


class ArtifactRef(BaseModel):
    """One result item's artifact reference, as the worker reports it."""

    path: str = Field(min_length=1)
    filename: str | None = None


class ItemUsage(BaseModel):
    """The row count one embedding result covers."""

    num_requests: StrictInt = Field(gt=0)


class _SubmitAnnotation(BaseModel):
    """Lumilake's submit stamp inside a task's ``annotations.custom`` map."""

    lumilake_submit_id: str | None = None


class _TaskAnnotations(BaseModel):
    """A task's annotation map, its submit stamp under ``custom``."""

    custom: _SubmitAnnotation | None = None


class TaskMetadata(BaseModel):
    """The part of a task document that carries its annotations."""

    annotations: _TaskAnnotations | None = None


def _submit_id_of(task_info: TaskInfo) -> str | None:
    """The Lumilake submit id an earlier attempt stamped on a task, if any.

    ``TaskInfo.task`` is the SDK's untyped task document; its metadata is
    validated into the shape that carries the stamp, and absent is ``None``."""
    try:
        metadata = TaskMetadata.model_validate(task_info.task.get("metadata"))
    except ValidationError:
        return None
    if metadata.annotations is None or metadata.annotations.custom is None:
        return None
    return metadata.annotations.custom.lumilake_submit_id


def _walk_parts(parts: Sequence[str | int]) -> list[str | int]:
    """Each walk part as a name or an index, a part like ``choices[0]`` split."""
    walked: list[str | int] = []
    for part in parts:
        if isinstance(part, int) or "[" not in part:
            if part == "":
                raise RuntimeError(f"malformed output path part {part!r}")
            walked.append(part)
            continue
        try:
            walked.extend(paths.DotPath(part).parts)
        except ValueError:
            if part.endswith("]") and "[" in part:
                raise RuntimeError(f"malformed output path index in {part!r}") from None
            raise RuntimeError(f"malformed output path part {part!r}") from None
    return walked


def _dot_path(parts: Sequence[str | int]) -> paths.DotPath:
    """The dot path holding every walk part in order."""
    return paths.DotPath(*parts)


def _coerce_output_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value)


def _runtime_output_destination() -> dict[str, Any]:
    if envs.FLOWMESH_OUTPUT_DESTINATION == "http":
        return {"type": "http", "timeoutSec": 3600}
    return {"type": "local"}


def _sanitize_flowmesh_api_error(e: APIError) -> APIError:
    """Redact any credential FlowMesh's rejection may echo back; callers must
    raise this return value, not ``e``, which still carries the credential."""
    body = redact_secrets_in_text(e.body if e.body is not None else str(e))
    if len(body) > 2000:
        body = body[:2000] + "...[truncated]"
    message = redact_secrets_in_text(e.args[0])
    return type(e)(
        message,
        status_code=e.status_code,
        method=e.method,
        url=e.url,
        body=body,
    )


def _sub_run_reads(runtime_graph: RuntimeGraph) -> list[str]:
    """The reads a sub-run holds: those whose every dependency is another read."""
    reads: set[str] = set()
    for node_id in runtime_graph.node_order:
        op = runtime_graph.nodes[node_id]
        if content_addressed(op) and all(node in reads for node in op.dependencies):
            reads.add(node_id)
    return [node_id for node_id in runtime_graph.node_order if node_id in reads]


_MODEL_TASK_TYPES = frozenset({"inference", "classification", "embedding", "api"})
"""Task types that call a model, so their keyed rows a partial run probes per
record. A structural step above one plans first, in a phase of its own."""


def _has_partial_candidate(runtime_graph: RuntimeGraph) -> bool:
    """Whether any keyed model op in the graph could serve a partial run, so a phase
    that emits its structural rows is worth dispatching. An op the store
    answers whole is not one: it reads no rows this run computes, and neither
    is a fetch, which reads a URL no snapshot records."""
    plans = resolve_plans(runtime_graph, runtime_graph.topological_order())
    return any(
        op.task_type in _MODEL_TASK_TYPES
        and not reads_unversioned(op)
        and partially_servable(plans[node_id])
        for node_id, op in runtime_graph.nodes.items()
    )


def _sub_run_structure(runtime_graph: RuntimeGraph) -> list[str]:
    """The structural steps a reusing job runs before it plans its model ops:
    every python step above a model op, up to the next model op. Their emitted
    rows are the keys the model ops below them probe per record.

    A step stays in only when every node below it runs in the same phase, so a
    step that reaches a model op, or another step this phase leaves out, stays
    in the main run, which dispatches it with that upstream."""
    nodes = runtime_graph.nodes
    phase = set(_sub_run_reads(runtime_graph))
    kept: set[str] = set()
    for node_id in runtime_graph.topological_order():
        if nodes[node_id].task_type not in _MODEL_TASK_TYPES:
            continue
        if reads_unversioned(nodes[node_id]):
            continue
        stack = list(nodes[node_id].dependencies)
        while stack:
            dep = stack.pop()
            if dep not in nodes or nodes[dep].task_type in _MODEL_TASK_TYPES:
                continue
            if nodes[dep].task_type == PYTHON_TASK_TYPE:
                kept.add(dep)
            stack.extend(nodes[dep].dependencies)
    pruned = True
    while pruned:
        pruned = False
        for node_id in sorted(kept):
            if node_id in phase or _below_all_run(nodes, node_id, phase | kept):
                continue
            kept.discard(node_id)
            pruned = True
    return [node_id for node_id in runtime_graph.node_order if node_id in kept]


def _below_all_run(
    nodes: Mapping[str, RuntimeOp], node_id: str, phase: Collection[str]
) -> bool:
    """Whether every node in the graph a step reads runs in the phase."""
    return all(dep in phase or dep not in nodes for dep in nodes[node_id].dependencies)


def _first_level(
    planned: RuntimeGraph,
    outputs: Collection[str],
    refused: Collection[str] = (),
    content: Collection[str] = (),
) -> list[str]:
    """The first model level a plan still dispatches: every model op this round
    can run, the python steps that read into them, and their own python
    ancestry up to the next model op.

    A model op joins the level once no model op below it is left to run, so
    two chats over the same served rows run in one sub-run rather than two.
    A model op that is a workflow output stays out, so the main run dispatches
    it in full and keeps its chat history. So does one that reads an
    unversioned source, which a level would dispatch without its read, and one
    that reads a read the phase re-ran (``content``), which a level would read
    a second time. A step that only feeds a later model op stays out, so the
    round that plans that op runs it exactly once and no step is dispatched in
    two levels. So does a plan's ``refused`` op, whose records a reader
    rejects, so the main run dispatches it once with every reader it has. A
    model op with a refused op below it stays out too, since a level would
    dispatch that op a second time as the model op's input."""
    nodes = planned.nodes
    below_model: dict[str, bool] = {}
    below_refused: dict[str, bool] = {}
    for node_id in planned.topological_order():
        below_model[node_id] = any(
            below_model.get(dep, False) or nodes[dep].task_type in _MODEL_TASK_TYPES
            for dep in nodes[node_id].dependencies
            if dep in nodes
        )
        below_refused[node_id] = node_id in refused or any(
            below_refused.get(dep, False) for dep in nodes[node_id].dependencies
        )
    wave = {
        node_id
        for node_id in planned.node_order
        if nodes[node_id].task_type in _MODEL_TASK_TYPES
        and node_id not in outputs
        and node_id not in refused
        and not reads_unversioned(nodes[node_id])
        and not below_model[node_id]
        and not any(dep in content for dep in nodes[node_id].dependencies)
        and not below_refused[node_id]
    }
    stack = [dep for node_id in wave for dep in nodes[node_id].dependencies]
    while stack:
        dep = stack.pop()
        if dep in wave or dep not in nodes:
            continue
        if nodes[dep].task_type in _MODEL_TASK_TYPES:
            continue
        wave.add(dep)
        stack.extend(nodes[dep].dependencies)
    return [node_id for node_id in planned.node_order if node_id in wave]


def _feeds_only_model(runtime_graph: RuntimeGraph, node_id: str) -> bool:
    """Whether every op ``node_id`` feeds reaches a model op through python
    steps alone, so it belongs to the gap before the next model level rather
    than to a reader the main run dispatches."""
    readers = [
        reader
        for reader, op in runtime_graph.nodes.items()
        if node_id in op.dependencies
    ]
    if not readers:
        return False
    stack = readers
    seen: set[str] = set()
    while stack:
        reader = stack.pop()
        if reader in seen or reader not in runtime_graph.nodes:
            continue
        seen.add(reader)
        op = runtime_graph.nodes[reader]
        if op.task_type in _MODEL_TASK_TYPES:
            continue
        if op.task_type != PYTHON_TASK_TYPE:
            return False
        stack.extend(
            other
            for other, other_op in runtime_graph.nodes.items()
            if reader in other_op.dependencies
        )
    return True


def _served_for_level(
    plan: ReusePlan,
    written: dict[str, list[RecordEntry]],
    graph: RuntimeGraph,
    content: Mapping[str, NodeRecords],
) -> dict[str, NodeRecords]:
    """The records a level's writer reads a served producer through: the store's
    hits, the entries this run wrote, and the reads this run re-ran, each shaped
    as the writer reads a finished node. The level graph holds a pass-through in
    place of the producer, so the writer names the producer's records, not the
    step's; a re-ran read keeps the value identity the storing run gave it."""
    served: dict[str, NodeRecords] = dict(content)
    for node_id, entries in {**plan.hits, **written}.items():
        if node_id in graph.nodes or not entries:
            continue
        served[node_id] = records_from_entries(entries, plan.key_paths.get(node_id))
    return served


def _with_generated(
    planned: RuntimeGraph, plan: ReusePlan, wave: Sequence[str]
) -> list[str]:
    """A level's nodes with the generated steps its dispatch reads: the
    pass-throughs that carry a served producer's rows into the wave and the
    merge step that rebuilds a wave op. A generated step another op reads stays
    in the main run with that op."""
    level = set(wave)
    kept = set(level)
    read = {
        dep
        for reader in level
        for dep in planned.nodes[reader].dependencies
        if reader in planned.nodes
    }
    for node_id in planned.node_order:
        if node_id in plan.aliases:
            if plan.aliases[node_id] in level:
                kept.add(node_id)
        elif node_id in plan.pass_throughs and node_id in read:
            kept.add(node_id)
    return [node_id for node_id in planned.node_order if node_id in kept]


def _with_between_steps(
    planned: RuntimeGraph, nodes: Sequence[str], plan: ReusePlan
) -> list[str]:
    """A level's nodes with the python steps that read its ops and feed only a
    later model op, so the plan after them reads their stored rows. A step a
    model op also feeds, or one the level already holds, stays out; so does one
    a reader refuses, which the main run dispatches with that reader.

    ``planned`` is the level's graph, where a partly served wave op's readers
    name its merge step, so a step here reads a node the level already holds.
    The steps join in topological order, each once every input it reads is in
    the level or served, so a chain of steps between two levels lands whole and
    a step with an input the level leaves out stays with its reader."""
    kept = set(nodes)
    served = plan.served_nodes()
    for node_id in planned.topological_order():
        if node_id in kept or planned.nodes[node_id].task_type != PYTHON_TASK_TYPE:
            continue
        dependencies = planned.nodes[node_id].dependencies
        if (
            dependencies
            and node_id not in plan.refused
            and all(dep in kept or dep in served for dep in dependencies)
            and _feeds_only_model(planned, node_id)
        ):
            kept.add(node_id)
    return [node_id for node_id in planned.node_order if node_id in kept]


def _report_level_runs(
    plan: ReusePlan, level_runs: Mapping[str, RecordDecision]
) -> None:
    """Put every dispatched level's miss back into the plan's decisions, so a run
    that computed a level reports why instead of the hit its own records answer
    on the next round."""
    plan.decisions = [
        level_runs.get(decision.node, decision) for decision in plan.decisions
    ]


def _generated_steps(plan: ReusePlan) -> dict[str, str]:
    """Every generated step a partial run inserted, mapped to what it stands
    for: its aliases (a merge step) and its pass-throughs (a producer)."""
    return {**plan.aliases, **plan.pass_throughs}


def _follow_generated_steps(request_info: RequestInfo, plan: ReusePlan) -> None:
    """Point a batch output at the step that replaces its op. Only a partly served
    model op is replaced, by its merge step, so the rename follows ``plan.aliases``
    alone; an op the store answers keeps its own id, since its output is rebuilt
    from its records."""
    replacement = {source: merge for merge, source in plan.aliases.items()}
    request_info.output_node_map = {
        replacement.get(node_id, node_id): mapping
        for node_id, mapping in request_info.output_node_map.items()
    }


def _assign_generated_steps(
    schedule: Schedule,
    runtime_graph: RuntimeGraph,
    worker_ids: Collection[str] = (),
    gpu_worker_ids: Collection[str] = (),
) -> Schedule:
    """Place every generated step a reuse plan inserted, so the schedule covers the
    graph it dispatches.

    A generated step is a python task, which a GPU worker may not advertise, so
    it goes to a CPU worker whenever the batch has one, and the model op's
    worker is the fallback for a batch of GPU workers alone. The batch's workers
    are the candidates, not the ones left after served nodes are dropped: a
    worker whose every node the store served still runs the steps."""
    assignment = {
        worker: list(nodes) for worker, nodes in schedule.worker_assignment.items()
    }
    placed = {
        node_id: worker for worker, nodes in assignment.items() for node_id in nodes
    }
    batch_workers = list(worker_ids) or list(assignment)
    cpu_workers = [worker for worker in batch_workers if worker not in gpu_worker_ids]
    for node_id in runtime_graph.node_order:
        if node_id in placed:
            continue
        if cpu_workers:
            worker: str | None = cpu_workers[0]
        else:
            worker = _neighbour_worker(runtime_graph, node_id, placed, batch_workers)
        if worker is not None:
            assignment.setdefault(worker, []).append(node_id)
            placed[node_id] = worker
    return Schedule(worker_assignment=assignment)


def _neighbour_worker(
    runtime_graph: RuntimeGraph,
    node_id: str,
    placed: Mapping[str, str],
    batch_workers: Sequence[str],
) -> str | None:
    """The worker of the nearest placed node a generated step reads or feeds, and the
    batch's first worker when none is placed."""
    neighbours = list(runtime_graph.nodes[node_id].dependencies)
    neighbours.extend(
        other_id
        for other_id, op in runtime_graph.nodes.items()
        if node_id in op.dependencies
    )
    return next(
        (placed[node] for node in neighbours if node in placed),
        batch_workers[0] if batch_workers else None,
    )


def _sub_schedule(schedule: Schedule, node_ids: Sequence[str]) -> Schedule:
    """The batch schedule restricted to one sub-run's nodes."""
    kept = set(node_ids)
    return Schedule(
        worker_assignment={
            worker: [node for node in nodes if node in kept]
            for worker, nodes in schedule.worker_assignment.items()
        }
    )


def _sub_graph(runtime_graph: RuntimeGraph, node_ids: Sequence[str]) -> RuntimeGraph:
    """A graph holding only ``node_ids``."""
    kept = set(node_ids)
    nodes = {
        node_id: runtime_graph.nodes[node_id]
        for node_id in runtime_graph.node_order
        if node_id in kept
    }
    return RuntimeGraph(
        nodes=nodes,
        node_order=[node_id for node_id in runtime_graph.node_order if node_id in kept],
        output_node_map={
            node_id: runtime_graph.output_node_map[node_id]
            for node_id in kept
            if node_id in runtime_graph.output_node_map
        },
        output_paths={
            node_id: path
            for node_id, path in runtime_graph.output_paths.items()
            if node_id in kept
        },
        dsl_to_runtime=runtime_graph.dsl_to_runtime.copy(),
        record_keys={
            node_id: key
            for node_id, key in runtime_graph.record_keys.items()
            if node_id in kept
        },
        op_names=runtime_graph.op_names.copy(),
    )


_TRANSIENT_FLOWMESH_STATUS = frozenset({502, 503, 504})
_FLOWMESH_RETRY_DELAYS_S = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)
_DROPPED_CONNECTION_ERRORS = (
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    httpx.ConnectTimeout,
    FlowMeshConnectionError,
)
_SUBMIT_LOOKUP_SKEW = timedelta(minutes=2)
_read_logger = init_child_logger("FlowmeshReadRetry")


async def _retry_transient_read[T](call: Callable[[], Awaitable[T]], what: str) -> T:
    """Retry a read-only FlowMesh call on gateway errors and dropped connections."""
    for delay in _FLOWMESH_RETRY_DELAYS_S:
        try:
            return await call()
        except APIError as e:
            if e.status_code not in _TRANSIENT_FLOWMESH_STATUS:
                raise
            failure = f"returned {e.status_code}: {_sanitize_flowmesh_api_error(e)}"
        except _DROPPED_CONNECTION_ERRORS as e:
            failure = (
                f"failed with {type(e).__name__}: {redact_secrets_in_text(str(e))}"
            )
        _read_logger.warning(
            "FlowMesh read %s %s; retrying in %.1fs", what, failure, delay
        )
        await asyncio.sleep(delay)
    return await call()


_AUTH_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9!#$%&'*+.^_`|~-]*\s+")


def _with_auth_scheme(credential: str) -> str:
    """Return ``credential`` prefixed with the ``Bearer`` auth scheme unless it
    already carries one. Trusted-origin resolution yields a bare PAT that the
    serving endpoint requires as ``Authorization: Bearer <token>``; a
    caller-supplied credential may already include a scheme (``Bearer``,
    ``Basic``, ...) and must be passed through unchanged."""
    if _AUTH_SCHEME_RE.match(credential):
        return credential
    return f"Bearer {credential}"


@dataclass(slots=True)
class ShardRewriteResult:
    nodes: list[dict[str, Any]]
    worker_assignment: dict[str, list[str]]
    flowmesh_to_raw: dict[str, str]


def retrieval_key_problem(items: list[DataRetrievalItem], column: str) -> str | None:
    """Why one task's retrieval rows break their key ``column``, or ``None``.

    A string key is its own text; any other value is compared as canonical JSON,
    so ``1`` and ``"1"`` differ.
    """
    seen: dict[str, str] = {}
    for position, item in enumerate(items):
        where_item = f"item {position if item.index is None else item.index}"
        table = {} if item.table is None else serialized_table(item.table)
        if table is None:
            return f"{where_item} of this batch has no readable column table"
        for row_position, row in enumerate(table_rows(table)):
            where = f"row {row_position} of {where_item}"
            value = row.get(column)
            if value is None:
                return f"{where} of this batch has no key"
            key = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
            if key in seen:
                first = seen[key]
                return (
                    f"the key {key!r} is repeated at {first} and {where} of this batch"
                )
            seen[key] = where
    return None


class FlowmeshRuntimeManager:
    """Submits Lumilake logical plans to the FlowMesh orchestrator."""

    def __init__(
        self,
        logger: Logger | None = None,
        log_level: LogLevel | None = None,
    ) -> None:
        self.logger = init_child_logger("FlowmeshSubmitter", logger, log_level)
        self._runtime_builder = RuntimeGraphBuilder(logger=self.logger)

        self._task_status_lock = asyncio.Lock()  # Used when modifying task status maps
        self._data_profile_task_status: dict[tuple[str, str], dict[str, str]] = (
            {}
        )  # (request_id, batch_id) -> dict of data_profile task IDs -> status
        self._execution_task_status: dict[tuple[str, str], dict[str, str]] = (
            {}
        )  # (request_id, batch_id) -> dict of execution task IDs -> status
        self._execution_workflow_id: dict[tuple[str, str], str] = (
            {}
        )  # (request_id, batch_id) -> FlowMesh workflow id of the execution
        self._execution_task_errors: dict[str, str] = (
            {}
        )  # task ID -> recorded FlowMesh error for a failed task
        self._execution_output_tasks: dict[tuple[str, str], set[str]] = (
            {}
        )  # (request_id, batch_id) -> set of output task IDs
        self._task_node_map: dict[tuple[str, str], dict[str, str]] = (
            {}
        )  # (request_id, batch_id) -> task_id -> node_id

        # Batch-level tracking
        self._batch_status: dict[tuple[str, str], BatchStatus] = (
            {}
        )  # (request_id, batch_id) -> "PENDING" | "RUNNING" | "COMPLETED" | "FAILED"
        self._batch_metadata: dict[tuple[str, str], dict[str, Any]] = (
            {}
        )  # (request_id, batch_id) -> {total_nodes, output_nodes, start_time, end_time}

        # Every FM workflow id per (request_id, batch_id), in dispatch order;
        # drives cancel + trace forwarding.
        self._batch_workflow_id: dict[tuple[str, str], list[str]] = {}
        self._workflow_status_cursors: dict[str, str] = {}
        self._active_execution_loops: set[tuple[str, str]] = set()
        # (member request id, workflow id) -> owned task ids, for per-job usage.
        self._request_task_ids: dict[tuple[str, str], list[str]] = {}
        self._cancelled_requests: set[str] = set()
        # The unversioned reads a reusing job re-ran, so its writer names them by value
        # as a full run does.
        self._reuse_content_reads: dict[str, dict[str, NodeRecords]] = {}
        # A re-ran read's raw response and output path, kept for a read that is itself a
        # declared output.
        self._reuse_read_responses: dict[str, dict[str, tuple[Any, str | None]]] = {}
        # The outputs such reads export, as their own run would.
        self._reuse_read_outputs: dict[str, dict[str, list[str]]] = {}
        # Every FlowMesh workflow one request submitted, so an abort after a
        # sub-run fails or times out stops that sub-run's tasks too.
        self._request_submits: dict[str, list[str]] = {}
        # Each storing job's new records, drafted across its batches and published
        # once when the job succeeds; a failed or cancelled job drops them.
        self._publications: dict[str, Publication] = {}

        # Cross-thread (FastAPI loop set/clear, _AsyncRunner loop get),
        # so threading lock, not asyncio.
        self._dispatch_tokens: dict[str, DispatchCredentials] = {}
        self._dispatch_tokens_lock = threading.Lock()

    @property
    def fm(self):
        return flowmesh_for_context()

    def set_dispatch_token(self, request_id: str, token: str | None) -> None:
        with self._dispatch_tokens_lock:
            self._dispatch_tokens.setdefault(
                request_id, DispatchCredentials()
            ).runtime_token = token

    def get_dispatch_token(self, request_id: str) -> str | None:
        with self._dispatch_tokens_lock:
            entry = self._dispatch_tokens.get(request_id)
            return entry.runtime_token if entry is not None else None

    def set_api_credential(self, request_id: str, credential: str | None) -> None:
        with self._dispatch_tokens_lock:
            self._dispatch_tokens.setdefault(
                request_id, DispatchCredentials()
            ).api_credential = credential

    def get_api_credential(self, request_id: str) -> str | None:
        with self._dispatch_tokens_lock:
            entry = self._dispatch_tokens.get(request_id)
            return entry.api_credential if entry is not None else None

    def set_data_credential(
        self, request_id: str, credential: DataCredential | None
    ) -> None:
        with self._dispatch_tokens_lock:
            self._dispatch_tokens.setdefault(
                request_id, DispatchCredentials()
            ).data_credential = credential

    def get_data_credential(self, request_id: str) -> DataCredential | None:
        with self._dispatch_tokens_lock:
            entry = self._dispatch_tokens.get(request_id)
            return entry.data_credential if entry is not None else None

    def clear_dispatch_token(self, request_id: str) -> None:
        with self._dispatch_tokens_lock:
            self._dispatch_tokens.pop(request_id, None)

    async def is_request_cancelled(self, request_id: str) -> bool:
        """Return whether a request has been cancelled."""
        async with self._task_status_lock:
            return request_id in self._cancelled_requests

    def result_dir(self, request_info: RequestInfo) -> Path:
        """Return the per-batch artifact directory for a request."""
        return Path(request_info.request_id) / request_info.batch_id

    def save_runtime_artifact(
        self,
        request_info: RequestInfo,
        filename: str,
        data: bytes,
        content_type: str,
    ) -> str:
        """Save a runtime artifact of a batch through the archive layer."""
        return get_job_storage().save_artifact(
            request_info.request_id,
            f"runtime/{request_info.batch_id}/{filename}",
            data,
            content_type,
        )

    async def save_runtime_artifact_async(
        self,
        request_info: RequestInfo,
        filename: str,
        data: bytes,
        content_type: str,
    ) -> str:
        """Save a runtime artifact without blocking the event loop."""
        return await asyncio.to_thread(
            self.save_runtime_artifact,
            request_info,
            filename,
            data,
            content_type,
        )

    async def _save_yaml_artifact(
        self,
        request_info: RequestInfo,
        filename: str,
        data: dict[str, Any] | str,
    ) -> str:
        yaml_data = (
            data
            if isinstance(data, str)
            else yaml.dump(
                data,
                Dumper=yaml.CSafeDumper,
                default_flow_style=False,
                sort_keys=False,
            )
        )
        return await self.save_runtime_artifact_async(
            request_info,
            filename,
            yaml_data.encode("utf-8"),
            "application/x-yaml",
        )

    async def _save_json_artifact(
        self,
        request_info: RequestInfo,
        filename: str,
        data: Any,
    ) -> str:
        return await self.save_runtime_artifact_async(
            request_info,
            filename,
            json.dumps(data, indent=2).encode("utf-8"),
            "application/json",
        )

    async def _publish_python_task_blobs(
        self,
        plans: Sequence[python_step.ColumnPlan],
    ) -> dict[str, python_step.PublishedBlob]:
        """Store each task blob once and return its persisted metadata."""
        if not plans:
            return {}
        storage = get_job_storage()
        runtime_blob = python_step.runtime_blob()
        blobs = {runtime_blob.key: runtime_blob}
        for plan in plans:
            blobs.update(python_step.literal_blobs(plan))
        published: dict[str, python_step.PublishedBlob] = {}

        async def _publish(key: str, blob: python_step.PublishedBlob) -> None:
            object_name = await asyncio.to_thread(
                storage.save_blob, key, blob.body, blob.content_type
            )
            published[key] = replace(blob, object_name=object_name)

        await asyncio.gather(*(_publish(key, blob) for key, blob in blobs.items()))
        return published

    async def fetch_task_description(
        self,
        task_id: str,
    ) -> TaskInfo:
        try:
            return await _retry_transient_read(
                lambda: self.fm.tasks.retrieve(task_id), f"task {task_id}"
            )
        except APIError as e:
            raise _sanitize_flowmesh_api_error(e) from None

    async def fetch_workflow_task_statuses(
        self,
        workflow_id: str,
        fields: list[str] | None = None,
        cursor: str | None = None,
    ) -> TaskStatusPage:
        """Read one page of the workflow's task status change feed."""
        try:
            return await _retry_transient_read(
                lambda: self.fm.tasks.changes(
                    workflow_id=workflow_id,
                    fields=fields if fields is not None else _STATUS_POLL_FIELDS,
                    cursor=cursor,
                ),
                f"workflow {workflow_id} task statuses",
            )
        except CursorExpiredError:
            raise
        except APIError as e:
            raise _sanitize_flowmesh_api_error(e) from None

    async def _find_submitted_workflow(
        self, submit_id: str, since: datetime
    ) -> Workflow | None:
        """The FlowMesh workflow carrying ``submit_id``, if an earlier attempt
        created it.
        """
        workflows = await _retry_transient_read(
            lambda: self.fm.workflows.list(), "workflow list"
        )
        cutoff = since - _SUBMIT_LOOKUP_SKEW
        for wf in workflows:
            if not wf.task_ids or datetime.fromisoformat(wf.submitted_at) < cutoff:
                continue
            desc = await self.fetch_task_description(wf.task_ids[0])
            if _submit_id_of(desc) == submit_id:
                return wf
        return None

    async def _submit_workflow(
        self, task_yaml: str, submit_id: str
    ) -> tuple[str, list[str]]:
        """Submit a workflow, retrying gateway 502/503/504 without double-submitting.

        Before each resubmit, look for a workflow an earlier attempt already created and
        adopt it. Returns (workflow_id, task_ids).
        """
        since = datetime.now(UTC)
        for delay in _FLOWMESH_RETRY_DELAYS_S:
            try:
                resp = await self.fm.workflows.submit(task_yaml)
                return resp.workflow_id, [t.task_id for t in resp.tasks]
            except APIError as e:
                if e.status_code not in _TRANSIENT_FLOWMESH_STATUS:
                    raise
                self.logger.warning(
                    "FlowMesh submit returned %s; retrying in %.1fs: %s",
                    e.status_code,
                    delay,
                    _sanitize_flowmesh_api_error(e),
                )
            await asyncio.sleep(delay)
            existing = await self._find_submitted_workflow(submit_id, since)
            if existing is not None:
                self.logger.info(
                    "Adopting FlowMesh workflow %s created by an earlier submit "
                    "attempt",
                    existing.workflow_id,
                )
                return existing.workflow_id, existing.task_ids
        resp = await self.fm.workflows.submit(task_yaml)
        return resp.workflow_id, [t.task_id for t in resp.tasks]

    def _task_failure_reason(
        self, task_id: str, task_node_map: Mapping[str, str]
    ) -> str:
        """`` (node <id>): <FlowMesh error>`` for a failed task.

        The error comes from the status row the poll already retrieved for the
        failed task. A task with no recorded error yields just the node
        suffix.
        """
        node_id = task_node_map.get(task_id)
        reason = f" (node {node_id})" if node_id else ""
        error = self._execution_task_errors.get(task_id)
        if error:
            reason += f": {error}"
        return reason

    async def _resolve_task_node_maps(
        self,
        workflow_id: str,
        task_ids: list[str],
        expected_node_names: list[str],
    ) -> tuple[dict[str, str], dict[str, str]]:
        expected_set = set(expected_node_names)
        task_to_node: dict[str, str] = {}
        node_to_task: dict[str, str] = {}

        try:
            page = await self.fetch_workflow_task_statuses(
                workflow_id, fields=["graph_node_name"]
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to list FlowMesh tasks for workflow_id={workflow_id}"
            ) from e
        rows = page.rows
        tasks_by_id = {row.task_id: row for row in rows}
        for task_id in task_ids:
            row = tasks_by_id.get(task_id)
            if row is None:
                continue
            node_name = row.graph_node_name
            if not isinstance(node_name, str) or node_name not in expected_set:
                raise RuntimeError(
                    "FlowMesh task description missing valid graph_node_name for "
                    f"task_id={task_id}: value={node_name!r}"
                )
            existing_task = node_to_task.get(node_name)
            if existing_task is not None and existing_task != task_id:
                raise RuntimeError(
                    "Duplicate FlowMesh graph_node_name in task descriptions: "
                    f"node={node_name!r} task_ids=({existing_task}, {task_id})"
                )
            task_to_node[task_id] = node_name
            node_to_task[node_name] = task_id

        missing_task_ids = [
            task_id for task_id in task_ids if task_id not in task_to_node
        ]
        missing_node_names = [
            node_name
            for node_name in expected_node_names
            if node_name not in node_to_task
        ]
        if missing_task_ids or missing_node_names:
            raise RuntimeError(
                f"Task/node map is incomplete. Missing task_ids={missing_task_ids},"
                f" missing node_names={missing_node_names}, mapped={len(task_to_node)},"
                f" expected_tasks={len(task_ids)},"
                f" expected_nodes={len(expected_node_names)}"
            )
        return task_to_node, node_to_task

    async def _update_batch_task_statuses(
        self,
        statuses_by_batch: Mapping[tuple[str, str], dict[str, str]],
        batch_keys: Sequence[tuple[str, str]],
        workflow_ids: Mapping[tuple[str, str], str],
    ) -> bool:
        """Refresh each batch's pending tasks, skipping one whose loop is running.

        ``statuses_by_batch`` holds one submit's tasks, so it is read from that
        submit's own workflow, the id its loop recorded beside the status map."""
        completed = True
        for batch_key in batch_keys:
            batch_status = statuses_by_batch[batch_key]
            workflow_id = workflow_ids.get(batch_key)
            if workflow_id is None or batch_key in self._active_execution_loops:
                if any(
                    status not in TERMINAL_STATUSES for status in batch_status.values()
                ):
                    completed = False
                continue
            if not await self.update_task_status(
                batch_status, workflow_id, advance_cursor=False
            ):
                completed = False
        return completed

    @staticmethod
    def _merged_batch_status(
        statuses_by_batch: Mapping[tuple[str, str], dict[str, str]],
        batch_keys: Sequence[tuple[str, str]],
    ) -> dict[str, str]:
        merged: dict[str, str] = {}
        for batch_key in batch_keys:
            merged.update(statuses_by_batch[batch_key])
        return merged

    async def update_task_status(
        self,
        task_status: dict[str, str],
        workflow_id: str,
        *,
        advance_cursor: bool = True,
    ) -> bool:
        """Advance ``task_status`` from the workflow's status feed, storing its cursor
        only when ``advance_cursor`` says this caller owns it."""
        pending_task_ids = {
            task_id
            for task_id, status in task_status.items()
            if status not in TERMINAL_STATUSES
        }
        if not pending_task_ids:
            return True

        cursor = (
            self._workflow_status_cursors.get(workflow_id) if advance_cursor else None
        )
        try:
            reached = await self._drain_task_status(
                task_status, workflow_id, pending_task_ids, cursor
            )
        except CursorExpiredError:
            if cursor is None:
                raise
            self._workflow_status_cursors.pop(workflow_id, None)
            reached = await self._drain_task_status(
                task_status, workflow_id, pending_task_ids, None
            )
        if not advance_cursor:
            return all(
                task_status[task_id] in TERMINAL_STATUSES
                for task_id in pending_task_ids
            )
        completed = all(
            task_status[task_id] in TERMINAL_STATUSES for task_id in pending_task_ids
        )
        if completed:
            self._workflow_status_cursors.pop(workflow_id, None)
        else:
            self._workflow_status_cursors[workflow_id] = reached
        return completed

    async def _drain_task_status(
        self,
        task_status: dict[str, str],
        workflow_id: str,
        pending_task_ids: set[str],
        cursor: str | None,
    ) -> str:
        """Apply the feed's pages for these pending tasks and return the last cursor."""
        while True:
            page = await self.fetch_workflow_task_statuses(workflow_id, cursor=cursor)
            for row in page.rows:
                if row.task_id not in pending_task_ids or row.status is None:
                    continue
                task_status[row.task_id] = row.status
                if row.status == BatchStatus.FAILED:
                    self._record_task_error(row.task_id, row)
            cursor = page.next_cursor
            if not page.has_more:
                return cursor

    def _record_task_error(self, task_id: str, row: TaskStatusRow) -> None:
        """Record the FlowMesh error of a failed task, if it has one.

        The error is read from the same status row the poll retrieved. A task
        with no recorded error is left unrecorded; the caller then reports the
        plain message. The error is an untrusted remote field, so it is
        redacted before it is recorded and later raised or logged.
        """
        error = row.error or row.last_error
        if error and error.strip():
            self._execution_task_errors[task_id] = redact_secrets_in_text(error.strip())

    def _formulate_details(
        self,
        task_status: dict[str, str],
    ) -> ProgressDetails:
        return ProgressDetails(
            succeeded=len([t for t in task_status.values() if t == "DONE"]),
            failed=len([t for t in task_status.values() if t == "FAILED"]),
            pending=len([t for t in task_status.values() if t == "PENDING"]),
            dispatched=len([t for t in task_status.values() if t == "DISPATCHED"]),
        )

    def _output_task_status_aggregated(
        self, execution_batch_keys: list[tuple[str, str]]
    ):
        """Aggregate output task status across all batches for a request."""
        aggregated_output_status = {}
        for batch_key in execution_batch_keys:
            for task_id in self._execution_output_tasks[batch_key]:
                aggregated_output_status[task_id] = self._execution_task_status[
                    batch_key
                ][task_id]
        return aggregated_output_status

    def mark_batch_pending(
        self,
        request_id: str,
        batch_id: str,
        total_nodes: int,
        output_nodes: int,
    ) -> None:
        """Mark a batch as pending (not yet started)."""
        batch_key = (request_id, batch_id)
        self._batch_status[batch_key] = BatchStatus.PENDING
        self._batch_metadata[batch_key] = {
            "total_nodes": total_nodes,
            "output_nodes": output_nodes,
            "start_time": None,
            "end_time": None,
            "raw_nodes": total_nodes,
            "flowmesh_nodes": total_nodes,
        }

    def mark_batch_running(self, request_id: str, batch_id: str) -> None:
        """Mark a batch as running (started processing)."""
        batch_key = (request_id, batch_id)
        self._batch_status[batch_key] = BatchStatus.RUNNING
        metadata = self._batch_metadata.setdefault(
            batch_key,
            {
                "total_nodes": 0,
                "output_nodes": 0,
                "start_time": None,
                "end_time": None,
                "raw_nodes": 0,
                "flowmesh_nodes": 0,
            },
        )
        if metadata.get("start_time") is None:
            metadata["start_time"] = time.time()
        metadata["end_time"] = None

    def mark_batch_completed(self, request_id: str, batch_id: str) -> None:
        """Mark a batch as completed (all tasks finished successfully)."""
        batch_key = (request_id, batch_id)
        self._batch_status[batch_key] = BatchStatus.COMPLETED
        metadata = self._batch_metadata.setdefault(
            batch_key,
            {
                "total_nodes": 0,
                "output_nodes": 0,
                "start_time": None,
                "end_time": None,
                "raw_nodes": 0,
                "flowmesh_nodes": 0,
            },
        )
        if metadata.get("start_time") is None:
            metadata["start_time"] = time.time()
        if metadata.get("end_time") is None:
            metadata["end_time"] = time.time()

    def mark_batch_failed(self, request_id: str, batch_id: str) -> None:
        """Mark a batch as failed (one or more tasks failed)."""
        batch_key = (request_id, batch_id)
        self._batch_status[batch_key] = BatchStatus.FAILED
        metadata = self._batch_metadata.setdefault(
            batch_key,
            {
                "total_nodes": 0,
                "output_nodes": 0,
                "start_time": None,
                "end_time": None,
                "raw_nodes": 0,
                "flowmesh_nodes": 0,
            },
        )
        if metadata.get("start_time") is None:
            metadata["start_time"] = time.time()
        if metadata.get("end_time") is None:
            metadata["end_time"] = time.time()

    def get_task_node_map(self, request_id: str, batch_id: str) -> dict[str, str]:
        """Return the task-id to node-id mapping for a batch."""
        batch_key = (request_id, batch_id)
        return dict(self._task_node_map.get(batch_key, {}))

    def task_ids_for_request(self, request_id: str) -> dict[str, list[str]]:
        """Owned FlowMesh task ids per workflow id for a member request."""
        return {
            workflow_id: list(task_ids)
            for (member_id, workflow_id), task_ids in self._request_task_ids.items()
            if member_id == request_id
        }

    def _build_batch_progress(self, batch_keys: list[tuple[str, str]]) -> BatchProgress:
        """Build detailed batch progress information with ETA."""

        def _as_non_negative_int(value: Any) -> int:
            if isinstance(value, (int, float)):
                return max(0, int(value))
            return 0

        batches: list[BatchProgressEntry] = []
        completed_count = 0
        running_count = 0
        pending_count = 0
        failed_count = 0

        total_nodes_overall = 0
        completed_nodes_overall = 0
        raw_nodes_overall = 0
        flowmesh_nodes_overall = 0
        completed_batches_elapsed = 0.0

        for batch_key in batch_keys:
            status = self._batch_status.get(batch_key, BatchStatus.PENDING)
            metadata = self._batch_metadata.get(batch_key, {})

            flowmesh_nodes = _as_non_negative_int(metadata.get("flowmesh_nodes"))
            raw_nodes = _as_non_negative_int(metadata.get("raw_nodes"))
            start_time = metadata.get("start_time")
            end_time = metadata.get("end_time")
            raw_nodes_overall += raw_nodes
            flowmesh_nodes_overall += flowmesh_nodes

            # Count batch statuses
            if status is BatchStatus.COMPLETED:
                completed_count += 1
            elif status is BatchStatus.RUNNING:
                running_count += 1
            elif status is BatchStatus.FAILED:
                failed_count += 1
            else:  # PENDING
                pending_count += 1

            elapsed_time = None
            # Add elapsed time if batch has started
            if start_time is not None:
                if isinstance(end_time, (int, float)) and status in {
                    BatchStatus.COMPLETED,
                    BatchStatus.FAILED,
                }:
                    elapsed = end_time - start_time
                else:
                    elapsed = time.time() - start_time
                if elapsed < 0:
                    elapsed = 0.0
                elapsed_time = round(elapsed, 1)
                if status is BatchStatus.COMPLETED:
                    completed_batches_elapsed += elapsed

            # Add detailed node stats for execution tasks
            if batch_key in self._execution_task_status:
                task_status = self._execution_task_status[batch_key]
                node_details = self._formulate_details(task_status)
                nodes = BatchNodeStats(
                    succeeded=node_details.succeeded,
                    failed=node_details.failed,
                    pending=node_details.pending,
                    dispatched=node_details.dispatched,
                    total=(
                        node_details.succeeded
                        + node_details.failed
                        + node_details.pending
                        + node_details.dispatched
                    ),
                )

                # Track overall progress using displayed total
                total_nodes_overall += nodes.total
                completed_nodes_overall += nodes.succeeded + nodes.failed
            else:
                nodes = BatchNodeStats(total=flowmesh_nodes)
                total_nodes_overall += flowmesh_nodes

            batches.append(
                BatchProgressEntry(
                    batch_id=batch_key[1],
                    status=status,
                    nodes=nodes,
                    elapsed_time=elapsed_time,
                )
            )

        # Calculate ETA based on completed batches' average time
        eta = None
        if completed_count > 0 and (running_count > 0 or pending_count > 0):
            avg_batch_time = completed_batches_elapsed / completed_count
            remaining_batches = running_count + pending_count
            eta = round(avg_batch_time * remaining_batches, 1)

        return BatchProgress(
            total=len(batch_keys),
            completed=completed_count,
            running=running_count,
            pending=pending_count,
            failed=failed_count,
            batches=batches,
            overall_progress=OverallProgress(
                total_nodes=total_nodes_overall,
                completed_nodes=completed_nodes_overall,
                percentage=(
                    round(completed_nodes_overall / total_nodes_overall * 100, 1)
                    if total_nodes_overall > 0
                    else 0
                ),
                raw_nodes=raw_nodes_overall,
                flowmesh_nodes=flowmesh_nodes_overall,
            ),
            eta_seconds=eta,
        )

    async def get_workers(self) -> list[str]:
        """
        Fetch the list of available workers from the orchestrator.

        Stale (dead-heartbeat) workers are excluded so they are never
        selected as scheduling candidates.

        Returns
        -------
        list[str]
            List of worker IDs
        """
        workers = await _retry_transient_read(
            lambda: flowmesh_for_server().workers.list(status="IDLE"),
            "idle worker list",
        )
        return [w.id for w in workers if not w.stale]

    async def get_all_workers(self) -> list[str]:
        """Return every registered worker ID, busy or idle.

        Unlike ``get_workers`` (which filters to IDLE), this lists the full
        pool so the scheduler can tell a busy-but-existing worker from one
        that does not exist at all.
        """
        workers = await _retry_transient_read(
            lambda: flowmesh_for_server().workers.list(), "worker list"
        )
        return [w.id for w in workers if not w.stale]

    async def get_dispatchable_workers(self) -> list[str]:
        """Return registered workers in a state that can take a queued task.

        A worker qualifies while FlowMesh lists it idle or busy and its cordon
        is off: a task pinned to such a worker waits for it. On a stopping,
        unavailable or cordoned worker the pin can be lifted and the task run
        on another worker, so the scheduler does not plan work onto it.
        """
        workers = await _retry_transient_read(
            lambda: flowmesh_for_server().workers.list(), "worker list"
        )
        return [
            w.id
            for w in workers
            if not w.stale
            and not w.cordoned
            and w.status in (WorkerStatus.IDLE, WorkerStatus.BUSY)
        ]

    def count_runtime_nodes(self, graphs: dict[str, RuntimeGraph]) -> int:
        """Return the number of runtime nodes that will be submitted."""
        return sum(graph.node_count for graph in graphs.values())

    async def get_worker_profile(self, worker_id: str) -> WorkerProfile:
        """The worker's placement facts: its cards, task types and session limits."""
        worker = await _retry_transient_read(
            lambda: flowmesh_for_server().workers.retrieve(worker_id),
            f"worker {worker_id}",
        )
        assert worker.id == worker_id
        return worker_profile(worker)

    async def get_request_status(
        self,
        request_id: str,
    ) -> RuntimeStatus | None:
        """Return the request status from FlowMesh, ``None`` when it has no batch."""
        # Find all batch keys for this request_id from all tracking dictionaries
        data_profile_batch_keys = [
            k for k in self._data_profile_task_status.keys() if k[0] == request_id
        ]
        execution_batch_keys = [
            k for k in self._execution_output_tasks.keys() if k[0] == request_id
        ]
        batch_status_keys = [k for k in self._batch_status.keys() if k[0] == request_id]

        # Combine all batch keys
        all_batch_keys = sorted(
            set(data_profile_batch_keys + execution_batch_keys + batch_status_keys),
            key=lambda x: x[1],
        )

        # If request_id not found in any batch, report no status
        if not all_batch_keys:
            return None

        # Aggregate data_profile tasks status across all batches
        if data_profile_batch_keys:
            all_data_profile_tasks = self._merged_batch_status(
                self._data_profile_task_status, data_profile_batch_keys
            )
            # A batch's data-profile tasks belong to no FlowMesh submit of its
            # own, so they are done once their recorded statuses are.
            data_profile_completed = all(
                status in TERMINAL_STATUSES
                for status in all_data_profile_tasks.values()
            )
            data_probing = ProgressStep(
                completed=data_profile_completed,
                details=self._formulate_details(all_data_profile_tasks),
            )
        else:  # data_profile is skipped
            data_probing = ProgressStep(completed=True)

        execution: ProgressStep | None = None
        outputs: ProgressStep | None = None
        # Aggregate execution tasks status across all batches
        if execution_batch_keys:
            execution_completed = await self._update_batch_task_statuses(
                self._execution_task_status,
                execution_batch_keys,
                self._execution_workflow_id,
            )
            all_execution_tasks = self._merged_batch_status(
                self._execution_task_status, execution_batch_keys
            )
            execution = ProgressStep(
                completed=execution_completed,
                details=self._formulate_details(all_execution_tasks),
            )

            output_task_status = self._output_task_status_aggregated(
                execution_batch_keys
            )
            output_completed = all(
                status in TERMINAL_STATUSES for status in output_task_status.values()
            )
            outputs = ProgressStep(
                completed=output_completed,
                details=self._formulate_details(output_task_status),
            )

        return RuntimeStatus(
            data_probing=data_probing,
            execution=execution,
            outputs=outputs,
            batch_progress=self._build_batch_progress(all_batch_keys),
        )

    async def _archive_artifact_items(
        self,
        *,
        output_op_id: str,
        output_task_id: str,
        request_id: str,
        items: list[dict[str, Any]],
        ref_key: str,
        artifact_label: str,
        extra_fields: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        """Download each item's artifact into job storage and return its ref.

        ``extra_fields`` are copied verbatim from the source item onto the
        archived entry so task metadata (e.g. the embedding ``model``)
        survives aggregation alongside the artifact ``output`` uri.
        """
        job_storage = get_job_storage()
        if not envs.S3_ARCHIVE_PREFIX:
            raise RuntimeError(
                f"S3_ARCHIVE_PREFIX is required for {artifact_label} outputs"
            )
        archived: list[dict[str, Any]] = []
        # Rows fanned out from one embedding artifact share a path;
        # archive each distinct path only once.
        uri_by_path: dict[str, str] = {}
        error_by_path: dict[str, str] = {}
        for it in items:
            try:
                ref = ArtifactRef.model_validate(it.get(ref_key))
            except ValidationError as exc:
                raise RuntimeError(f"item has an invalid {ref_key}: {it}") from exc
            path = ref.path
            if path in error_by_path:
                archived.append(
                    {paths.WHOLE_OUTPUT.name: "", "error": error_by_path[path]}
                )
                continue
            if path not in uri_by_path:
                raw_name = ref.filename or Path(path).name
                filename = f"{output_op_id}-{Path(raw_name).name}"
                try:
                    with tempfile.NamedTemporaryFile(delete=False) as tmp:
                        tmp_path = Path(tmp.name)
                    try:
                        # FlowMesh's `/files/{filename}` route already
                        # resolves relative to the task's `artifacts/`
                        # dir; prefixing it here doubles the segment and
                        # 404s (the file lives at `artifacts/<path>`, not
                        # `artifacts/artifacts/<path>`).
                        await _retry_transient_read(
                            lambda: self.fm.results.download_file(
                                output_task_id, path, tmp_path
                            ),
                            f"file {path} of task {output_task_id}",
                        )
                        data = tmp_path.read_bytes()
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    content_type = (
                        mimetypes.guess_type(filename)[0] or "application/octet-stream"
                    )
                    uri_by_path[path] = await asyncio.to_thread(
                        job_storage.save_artifact,
                        request_id,
                        filename,
                        data,
                        content_type,
                    )
                except Exception as e:
                    sanitized = (
                        _sanitize_flowmesh_api_error(e)
                        if isinstance(e, APIError)
                        else e
                    )
                    self.logger.warning(
                        f"Failed to archive artifact for {output_op_id}: {sanitized}"
                    )
                    error_by_path[path] = str(sanitized)
                    archived.append(
                        {paths.WHOLE_OUTPUT.name: "", "error": str(sanitized)}
                    )
                    continue
            entry: dict[str, Any] = {paths.WHOLE_OUTPUT.name: uri_by_path[path]}
            for field_name in extra_fields:
                entry[field_name] = it.get(field_name)
            archived.append(entry)
        return archived

    def _resolve_output_items(
        self,
        result: AnyExecutorResult,
        output_op_id: str,
    ) -> list[dict[str, Any]]:
        """Normalize a result into an item list: a result carrying ``items``
        keeps them, a python step takes its value's ``items``, and a flat
        embedding result is a one-item batch."""
        items = _result_items(result)
        if items is not None:
            return items
        if isinstance(result, PythonResult):
            # A python step returns {"items": [...]} as its value
            # (runtime/python_step.py); PythonResult carries it under "value".
            value = result.value
            value_items = (
                value.get(paths.ITEMS.name) if isinstance(value, dict) else None
            )
            if isinstance(value_items, list):
                return value_items
            raise RuntimeError(f"python step {output_op_id} returned no items")
        if (
            isinstance(result, EmbeddingResult)
            and result.embedding_file is not None
            and result.embedding_file.path
        ):
            return [result.model_dump(mode="json")]
        raise RuntimeError(f"output {output_op_id} produced no items")

    def _embedding_row_count(
        self, runtime_graph: RuntimeGraph, output_op_id: str
    ) -> int | None:
        """Statically known embedded row count, or ``None`` if not knowable yet.

        Only literal (``InputOp``/``DataOp``) content has ``data_spec.items``
        at build time; upstream-fed content reveals its row count only at
        execution time.
        """
        node = runtime_graph.nodes.get(output_op_id)
        if node is None or node.task_type != "embedding":
            return None
        data_spec = node.data_spec
        if isinstance(data_spec, ListData) and isinstance(data_spec.items, list):
            return len(data_spec.items)
        return None

    def _expand_embedding_rows(
        self,
        items: list[dict[str, Any]],
        expected_row_count: int | None,
        output_op_id: str,
    ) -> list[dict[str, Any]]:
        """Fan flat embedding results out into one entry per embedded row.

        Each result's ``usage.num_requests`` rows share one safetensors
        artifact; replicate the entry per row (same ref, distinct ``row``)
        so downstream consumers see one item per input row.
        """
        expanded: list[dict[str, Any]] = []
        for it in items:
            try:
                count = ItemUsage.model_validate(it.get("usage")).num_requests
            except ValidationError as exc:
                raise RuntimeError(
                    f"embedding output {output_op_id} has invalid"
                    f" usage.num_requests: {it}"
                ) from exc
            for row in range(count):
                expanded.append({**it, "row": row})
        if expected_row_count is not None and len(expanded) != expected_row_count:
            raise RuntimeError(
                f"embedding output {output_op_id} row count mismatch:"
                f" expected={expected_row_count} got={len(expanded)}"
            )
        return expanded

    async def _aggregate_output_node(
        self,
        *,
        output_op_id: str,
        output_task_id: str,
        request_id: str,
        items: list[dict[str, Any]],
        output_path: str | None,
        expected_row_count: int | None = None,
        list_lambda: bool,
        list_lambda_cardinality: bool,
        list_lambda_direct_read: bool = False,
        rowwise_llm: bool = False,
    ) -> list[str]:
        if any(isinstance(it.get("image"), dict) for it in items):
            items = await self._archive_artifact_items(
                output_op_id=output_op_id,
                output_task_id=output_task_id,
                request_id=request_id,
                items=items,
                ref_key="image",
                artifact_label="image",
            )
            # Archived image items expose only the artifact ``output`` uri.
            output_field_parts: tuple[str | int, ...] = (paths.WHOLE_OUTPUT.name,)
        elif any(isinstance(it.get("embedding_file"), dict) for it in items):
            # One artifact covers a whole slice of embedded rows; fan out
            # to one row-indexed item per row before archiving.
            items = self._expand_embedding_rows(items, expected_row_count, output_op_id)
            items = await self._archive_artifact_items(
                output_op_id=output_op_id,
                output_task_id=output_task_id,
                request_id=request_id,
                items=items,
                ref_key="embedding_file",
                artifact_label="embedding",
                extra_fields=("model", "row"),
            )
            output_field_parts = ()
        else:
            output_field_parts = (paths.WHOLE_OUTPUT.name,)
            if output_path is not None:
                if not isinstance(output_path, str):
                    raise RuntimeError(
                        f"OutputOp {output_op_id!r} has malformed path "
                        f"{output_path!r}"
                    )
                try:
                    dotted = paths.DotPath(output_path)
                except ValueError:
                    raise RuntimeError(
                        f"OutputOp {output_op_id!r} has malformed path {output_path!r}"
                    ) from None
                if not dotted.is_relative_to(paths.ITEMS) or any(
                    str(part).startswith("[") for part in dotted.parts
                ):
                    raise RuntimeError(
                        f"OutputOp {output_op_id!r} has malformed path {output_path!r}"
                    )
                if dotted == paths.ITEMS:
                    # Select the whole result item.
                    output_field_parts = ()
                else:
                    output_field_parts = dotted.relative_to(paths.ITEMS).parts
        if list_lambda:
            return [
                _coerce_output_value(
                    [
                        _walk_output_path(item, output_field_parts, output_op_id)
                        for item in items
                    ]
                )
            ]
        if (
            output_path is not None
            and paths.DotPath(output_path).is_relative_to(paths.ITEMS.rows)
        ) or (rowwise_llm):
            # One group per input table: an API rowwise task's ``items.rows``
            # path, or a local rowwise LLM whose ``dataframe`` data_spec makes
            # FlowMesh group its per-row outputs back into one item per table
            # (``_populate_table``). Flatten to one value per row.
            flattened: list[str] = []
            for item in items:
                walked = _walk_output_path(item, output_field_parts, output_op_id)
                if isinstance(walked, list):
                    flattened.extend(_coerce_output_value(v) for v in walked)
                else:
                    flattened.append(_coerce_output_value(walked))
            if list_lambda_cardinality:
                return [_coerce_output_value(flattened)]
            return flattened
        values: list[Any] = [
            _walk_output_path(item, output_field_parts, output_op_id) for item in items
        ]
        if list_lambda_direct_read:
            return [_coerce_output_value(values)]
        return [_coerce_output_value(value) for value in values]

    async def _archive_task_response(
        self,
        request_info: RequestInfo,
        tid: str,
        node_id: str,
    ) -> AnyExecutorResult:
        """Archive a task's redacted FlowMesh response and return the result."""
        try:
            result = await _retry_transient_read(
                lambda: self.fm.results.retrieve(tid), f"task {tid}"
            )
        except APIError as e:
            raise _sanitize_flowmesh_api_error(e) from None
        response_data = result.model_dump(mode="json")
        response_uri = await self._save_json_artifact(
            request_info,
            f"per-task-response/{tid}.json",
            redact_sensitive(response_data),
        )
        self.logger.info(
            "Archived response for task %s (%s) to %s",
            tid,
            node_id,
            response_uri,
        )
        return result

    def _assert_retrieval_key(
        self,
        runtime_graph: RuntimeGraph,
        node_id: str,
        result: AnyExecutorResult,
    ) -> None:
        """Fail a keyed retrieval whose result lacks or repeats a key."""
        node = runtime_graph.nodes.get(node_id)
        if node is None or not isinstance(node.data_spec, RetrievalData):
            return
        if node.data_spec.key is None or not isinstance(result, DataRetrievalResult):
            return
        column = node.data_spec.key.column
        problem = retrieval_key_problem(result.items, column)
        if problem is not None:
            raise RuntimeError(
                f"DataRetrievalOp '{node_id}' declares key {column!r}, but {problem}"
            )

    def _assert_rows_one(
        self,
        runtime_graph: RuntimeGraph,
        node_id: str,
        result: AnyExecutorResult,
    ) -> None:
        """Fail a ``rows: one`` retrieval whose parameter row returned several rows."""
        node = runtime_graph.nodes.get(node_id)
        if node is None or not isinstance(node.data_spec, RetrievalData):
            return
        if node.data_spec.rows != ROWS_ONE:
            return
        if not isinstance(result, DataRetrievalResult):
            return
        multi = [
            item.index if item.index is not None else position
            for position, item in enumerate(result.items)
            if item.rows is not None and item.rows > 1
        ]
        if not multi:
            return
        raise RuntimeError(
            f"DataRetrievalOp '{node_id}': declares rows: one but returned more than"
            f" one row for parameter row(s) {multi} of this batch; the step needs at"
            " most one row per parameter row. Make the query select one row, or drop"
            " the rows: one declaration and order the query instead."
        )

    async def process_request(
        self,
        request_info: RequestInfo,
        schedule: Schedule,
        worker_ids: list[str],
    ) -> dict[str, Any]:
        """
        Submit a batch of graphs to Flowmesh with a schedule hint and worker assignment.

        Parameters
        ----------
        request_info : RequestInfo
            Contains the runtime graph and request metadata.
        schedule : Schedule
            Worker assignment.
        worker_ids : list[str]
            Workers selected to execute this batch.
        Returns
        -------
        dict
            - flat_outputs: dict[op_id, output_text] for optimizer remapping
            - prompts: dict[op_id, prompt_metadata] for history tracking
        """
        submitted: list[str] = []
        self._request_submits[request_info.request_id] = submitted
        try:
            return await self._process_request(
                request_info, schedule, worker_ids, submitted
            )
        except Exception:
            for workflow_id in submitted:
                await self._abort_workflow(workflow_id)
            raise
        finally:
            self._request_submits.pop(request_info.request_id, None)
            self._reuse_content_reads.pop(request_info.request_id, None)
            self._reuse_read_responses.pop(request_info.request_id, None)
            self._reuse_read_outputs.pop(request_info.request_id, None)

    async def _process_request(
        self,
        request_info: RequestInfo,
        schedule: Schedule,
        worker_ids: list[str],
        submitted: list[str],
    ) -> dict[str, Any]:
        """``process_request`` body; appends the FlowMesh workflow id to
        ``submitted`` as soon as the workflow is accepted."""
        if await self.is_request_cancelled(request_info.request_id):
            self.logger.info(
                "Skipping request %s (cancelled before submission)",
                request_info.request_id,
            )
            raise RequestCancelledError(request_info.request_id)
        self.logger.info(
            f"Submitting batch {request_info.batch_id} in {request_info.request_id}"
            " with schedule hint"
            f" ({sum(len(nodes) for nodes in schedule.worker_assignment.values())}"
            f" nodes, workers: {worker_ids})"
        )
        self.logger.info(f"Submitting request {request_info.request_id} to Flowmesh.")

        reuse_plan: ReusePlan | None = None
        if request_info.reuse_records:
            planned = await self._plan_reuse(request_info, schedule, worker_ids)
            if planned is not None:
                reuse_plan, schedule = planned
            if reuse_plan is not None and not request_info.runtime_graph.nodes:
                return await self._reused_outputs(request_info, reuse_plan)

        # Build task spec from the runtime graph.
        task_spec, output_node_indices, flowmesh_to_raw = await self._build_task_spec(
            request_info,
            request_info.runtime_graph,
            schedule=schedule,
        )
        self._resolve_api_credentials(request_info.member_request_ids, task_spec)
        self._resolve_data_credentials(request_info.member_request_ids, task_spec)
        submit_id = uuid.uuid4().hex
        task_spec["metadata"]["annotations"]["custom"] = {
            "lumilake_submit_id": submit_id
        }
        flowmesh_node_count = len(task_spec["spec"]["graph"].get("nodes", []))
        raw_node_count = len(request_info.runtime_graph.node_order)
        task_yaml, archive_task_yaml = await asyncio.to_thread(
            _dump_task_spec_yaml, task_spec
        )
        graph_uri = await self._save_yaml_artifact(
            request_info,
            "lumilake-runtime-graph.yaml",
            {
                "node_order": request_info.runtime_graph.node_order,
                "output_nodes": sorted(
                    request_info.runtime_graph.output_node_map.keys()
                ),
                "raw_nodes": raw_node_count,
                "flowmesh_nodes": flowmesh_node_count,
            },
        )
        job_uri = await self._save_yaml_artifact(
            request_info,
            "flowmesh_job.yaml",
            archive_task_yaml,
        )
        self.logger.info(
            "Archived runtime graph to %s and FlowMesh job spec to %s",
            graph_uri,
            job_uri,
        )

        # Submit task
        if await self.is_request_cancelled(request_info.request_id):
            self.logger.info(
                "Skipping runtime submission for %s (cancelled)",
                request_info.request_id,
            )
            raise RequestCancelledError(request_info.request_id)
        try:
            workflow_id, task_ids = await self._submit_workflow(task_yaml, submit_id)
        except APIError as e:
            sanitized = _sanitize_flowmesh_api_error(e)
            self.logger.error(
                "Flowmesh request failed: %s. Body: %s",
                sanitized,
                sanitized.body,
            )
            raise sanitized from None
        submitted.append(workflow_id)

        # Store FM workflow id for cancel + trace forwarding.
        async with self._task_status_lock:
            self._batch_workflow_id.setdefault(
                (request_info.request_id, request_info.batch_id), []
            ).append(workflow_id)
        if await self.is_request_cancelled(request_info.request_id):
            raise RequestCancelledError(request_info.request_id)

        self.logger.info(f"Flowmesh accepted {len(task_ids)} tasks: {task_ids}")
        node_names = [
            node.get("name")
            for node in task_spec["spec"]["graph"].get("nodes", [])
            if node.get("name")
        ]
        task_node_map, node_task_map = await self._resolve_task_node_maps(
            workflow_id, task_ids, node_names
        )

        total_nodes = len(task_ids)
        output_nodes = len(output_node_indices)
        raw_task_node_map: dict[str, str] = {}

        batch_key = (request_info.request_id, request_info.batch_id)
        # The loop owns this workflow's status feed until it ends.
        try:
            async with self._task_status_lock:
                self._active_execution_loops.add(batch_key)
                self._execution_output_tasks[batch_key] = set(task_ids)
                self._execution_task_status[batch_key] = {
                    tid: "PENDING" for tid in task_ids
                }
                self._execution_workflow_id[batch_key] = workflow_id
                for task_id, node_name in task_node_map.items():
                    if node_name not in flowmesh_to_raw:
                        raise ValueError(
                            "Missing raw-node mapping for FlowMesh node "
                            f"'{node_name}' (task_id={task_id})"
                        )
                    raw_task_node_map[task_id] = flowmesh_to_raw[node_name]
                self._task_node_map[batch_key] = raw_task_node_map
                # Attribute each task to the member requests whose pre-dedup
                # graphs contributed its canonical node.
                owner_members = request_info.task_owner_members
                member_task_ids: dict[str, list[str]] = {
                    member_id: [] for member_id in request_info.member_request_ids
                }
                for task_id, canonical_node in raw_task_node_map.items():
                    for member_id in owner_members.get(canonical_node, set()):
                        if member_id in member_task_ids:
                            member_task_ids[member_id].append(task_id)
                for member_id, owned_task_ids in member_task_ids.items():
                    if owned_task_ids:
                        self._request_task_ids[(member_id, workflow_id)] = (
                            owned_task_ids
                        )
                metadata = self._batch_metadata.setdefault(
                    batch_key,
                    {
                        "total_nodes": 0,
                        "output_nodes": 0,
                        "start_time": None,
                        "end_time": None,
                    },
                )
                metadata["raw_nodes"] = raw_node_count
                metadata["flowmesh_nodes"] = flowmesh_node_count

            mapping_uri = await self._save_json_artifact(
                request_info,
                "task-node-map.json",
                raw_task_node_map,
            )
            self.logger.info(
                "Archived task-node mapping (%d tasks) to %s",
                len(raw_task_node_map),
                mapping_uri,
            )

            # Poll for completion
            poll_timeout = envs.LUMILAKE_POLL_TIMEOUT_SECONDS
            poll_interval = envs.LUMILAKE_POLL_INTERVAL_SECONDS
            downloaded_tasks: set[str] = set()
            stored_responses: dict[str, Any] = {}
            output_terminal = False
            output_task_status: dict[str, str] = {}
            start_time = time.time()

            while (elapsed := time.time() - start_time) < poll_timeout:
                if await self.is_request_cancelled(request_info.request_id):
                    self.logger.info(
                        "Stopping request %s (cancelled during execution)",
                        request_info.request_id,
                    )
                    raise RequestCancelledError(request_info.request_id)
                await self.update_task_status(
                    self._execution_task_status[batch_key],
                    self._execution_workflow_id[batch_key],
                )

                # Download responses for newly completed tasks
                for tid in task_ids:
                    status = self._execution_task_status[batch_key][tid]
                    if status == "DONE" and tid not in downloaded_tasks:
                        node_id = task_node_map.get(tid)
                        if node_id is None:
                            raise RuntimeError(
                                "Missing task->node mapping for task "
                                f"{tid}. Known task ids={sorted(task_node_map.keys())}"
                            )
                        task_result = await self._archive_task_response(
                            request_info, tid, node_id
                        )
                        self._assert_rows_one(
                            request_info.runtime_graph, node_id, task_result
                        )
                        self._assert_retrieval_key(
                            request_info.runtime_graph, node_id, task_result
                        )
                        if request_info.store_records:
                            stored_responses[tid] = task_result.model_dump(mode="json")
                        downloaded_tasks.add(tid)

                # Count statuses for all nodes and output nodes
                all_statuses = list(self._execution_task_status[batch_key].values())
                status_counts = {s: all_statuses.count(s) for s in set(all_statuses)}
                output_task_status = {
                    task_id: self._execution_task_status[batch_key][task_id]
                    for task_id in self._execution_output_tasks[batch_key]
                }
                output_status_counts = {
                    s: list(output_task_status.values()).count(s)
                    for s in output_task_status.values()
                }

                self.logger.info(
                    f"Polling {total_nodes} nodes ({output_nodes} outputs):"
                    f" all={status_counts}, outputs={output_status_counts} | elapsed:"
                    f" {elapsed:.1f}s"
                )

                # Check if all output nodes are terminal
                output_terminal = all(
                    status in TERMINAL_STATUSES
                    for status in output_task_status.values()
                )

                if output_terminal:
                    self.logger.info(
                        "All output nodes reached terminal status. Total elapsed:"
                        f" {elapsed:.1f}s"
                    )
                    break

                # Fail fast: a crashed upstream task would run until timeout.
                failed_tasks = [
                    tid
                    for tid, status in self._execution_task_status[batch_key].items()
                    if status == "FAILED"
                ]
                if failed_tasks:
                    self.logger.error(
                        "Fast-failing request %s: %d task(s) reported FAILED at"
                        " elapsed=%.1fs (first: %s)",
                        request_info.request_id,
                        len(failed_tasks),
                        elapsed,
                        failed_tasks[0],
                    )
                    reasons = "; ".join(
                        f"Task {tid} failed"
                        f"{self._task_failure_reason(tid, task_node_map)}"
                        for tid in failed_tasks
                    )
                    raise RuntimeError(
                        f"{reasons}; aborting workflow"
                        f" ({len(failed_tasks)} task(s) failed in total)"
                    )

                await asyncio.sleep(poll_interval)
        finally:
            self._active_execution_loops.discard(batch_key)
            self._workflow_status_cursors.pop(workflow_id, None)

        # Check timeout
        if not output_terminal:
            raise RuntimeError(
                f"Timeout waiting for output nodes to complete after {poll_timeout}s"
            )

        # Check for failures in output nodes
        for tid, status in output_task_status.items():
            if status == "FAILED":
                reason = self._task_failure_reason(tid, task_node_map)
                raise RuntimeError(f"Output task {tid} failed{reason}")

        # Aggregate results from output nodes
        flat_outputs: dict[str, Any] = {}
        prompts: dict[str, Any] = {}
        list_lambda_cardinality_nodes = (
            request_info.runtime_graph.list_lambda_cardinality_nodes()
        )
        list_lambda_direct_read_nodes = (
            request_info.runtime_graph.list_lambda_direct_read_nodes()
        )

        for _, output_op_id in output_node_indices:
            output_task_id = node_task_map.get(output_op_id)
            if not output_task_id:
                raise RuntimeError(
                    "Failed to resolve output node task mapping for "
                    f"node={output_op_id}. Known nodes={sorted(node_task_map.keys())}"
                )

            try:
                output_result = await _retry_transient_read(
                    lambda: self.fm.results.retrieve(output_task_id),
                    f"task {output_task_id}",
                )
            except APIError as e:
                raise _sanitize_flowmesh_api_error(e) from None
            output_node = request_info.runtime_graph.nodes.get(output_op_id)
            items = self._resolve_output_items(output_result, output_op_id)

            output_path = request_info.runtime_graph.output_paths.get(output_op_id)
            list_lambda = (
                output_node is not None
                and output_node.task_type == PYTHON_TASK_TYPE
                and isinstance(output_node.data_spec, PythonData)
                and output_node.data_spec.mode in python_step.WHOLE_RESULT_MODES
            )
            list_lambda_cardinality = output_op_id in list_lambda_cardinality_nodes
            list_lambda_direct_read = output_op_id in list_lambda_direct_read_nodes
            rowwise_llm = output_node is not None and isinstance(
                output_node.data_spec, DataFrame
            )
            outputs = await self._aggregate_output_node(
                output_op_id=output_op_id,
                output_task_id=output_task_id,
                request_id=request_info.request_id,
                items=items,
                output_path=output_path,
                expected_row_count=self._embedding_row_count(
                    request_info.runtime_graph, output_op_id
                ),
                list_lambda=list_lambda,
                list_lambda_cardinality=list_lambda_cardinality,
                list_lambda_direct_read=list_lambda_direct_read,
                rowwise_llm=rowwise_llm,
            )
            flat_outputs[output_op_id] = outputs
            output_prompts: list[list[dict[str, str]]] = []
            # A flattened rowwise/items.rows output has one grouped item per
            # table but one output value per row, so per-row prompts cannot be
            # recovered from the grouped item (FlowMesh keeps only the first
            # row's prompt). A value folded over a list-Lambda table covers its
            # whole run the same way, even when the item and value counts
            # happen to match. Emit history only for one unfolded value per
            # item.
            folded_list_lambda = list_lambda_direct_read or (
                rowwise_llm and list_lambda_cardinality
            )
            if len(items) == len(outputs) and not (list_lambda or folded_list_lambda):
                for item, text in zip(items, outputs):
                    try:
                        prompt = item["metadata"]["prompt"]
                    except (KeyError, TypeError):
                        continue
                    if not isinstance(prompt, list):
                        continue
                    output_prompts.append(
                        prompt + [{"role": Roles.ASSISTANT.value, "content": text}]
                    )
            if output_prompts:
                prompts[output_op_id] = output_prompts

        self.logger.info(f"Aggregated {len(flat_outputs)} output results.")
        if reuse_plan is not None:
            self._add_reused_outputs(request_info, reuse_plan, flat_outputs)
        if request_info.store_records and (reuse_plan is not None or stored_responses):
            await self._write_records(
                request_info,
                runtime_graph=request_info.runtime_graph,
                node_task_map=node_task_map,
                results=stored_responses,
                served=(
                    None
                    if reuse_plan is None
                    else writer_records(
                        reuse_plan,
                        self._reuse_content_reads.get(request_info.request_id, {}),
                    )
                ),
                content_nodes=() if reuse_plan is None else set(reuse_plan.content),
                alias=None if reuse_plan is None else _generated_steps(reuse_plan),
                held=None if reuse_plan is None else reuse_plan.held,
            )
        return {
            "flat_outputs": flat_outputs,
            "chat_histories": prompts,
            "task_node_map": dict(raw_task_node_map),
            "reuse_decisions": [] if reuse_plan is None else reuse_plan.decisions,
            "store_refusals": list(request_info.store_refusals),
        }

    def _add_reused_outputs(
        self, request_info: RequestInfo, plan: ReusePlan, flat_outputs: dict[str, Any]
    ) -> None:
        """Add a reusing job's outputs: the store's answers and its re-ran reads."""
        for node_id in plan.outputs:
            if node_id in plan.hits:
                flat_outputs[node_id] = rebuilt_output(plan, node_id)
        for node_id, values in self._reuse_read_outputs.get(
            request_info.request_id, {}
        ).items():
            flat_outputs.setdefault(node_id, values)

    async def _reused_outputs(
        self, request_info: RequestInfo, plan: ReusePlan
    ) -> dict[str, Any]:
        """The batch result of a request the store answered in full."""
        flat_outputs: dict[str, Any] = {}
        self._add_reused_outputs(request_info, plan, flat_outputs)
        if request_info.store_records:
            await self._write_records(
                request_info,
                runtime_graph=request_info.runtime_graph,
                node_task_map={},
                results={},
                served=writer_records(
                    plan, self._reuse_content_reads.get(request_info.request_id, {})
                ),
                content_nodes=set(plan.content),
                held=plan.held,
            )
        self.logger.info(
            "Record reuse answered request %s from the store with no dispatch",
            request_info.request_id,
        )
        return {
            "flat_outputs": flat_outputs,
            "chat_histories": {},
            "task_node_map": {},
            "reuse_decisions": plan.decisions,
            "store_refusals": list(request_info.store_refusals),
        }

    async def _plan_reuse(
        self, request_info: RequestInfo, schedule: Schedule, worker_ids: Sequence[str]
    ) -> tuple[ReusePlan, Schedule] | None:
        """Answer the batch from the store and dispatch only what it missed.

        An archive or value error leaves the job its full run. When the error
        comes after a level already dispatched, that run dispatches the level
        again: the levels' records are the only witness to what ran, and the
        plan has no way to serve the rest without them."""
        if not _batch_reuses_as_one(request_info):
            return None
        try:
            level_runs: dict[str, RecordDecision] = {}
            if _sub_run_structure(
                request_info.runtime_graph
            ) and _has_partial_candidate(request_info.runtime_graph):
                content_values, plan, planned_graph, level_runs = (
                    await self._plan_levels(request_info, schedule, worker_ids)
                )
            else:
                content_values = await self._run_unversioned_reads(
                    request_info, schedule
                )
                plan, planned_graph = await asyncio.to_thread(
                    ReusePlanner(storage=get_job_storage(), logger=self.logger).plan,
                    runtime_graph=request_info.runtime_graph,
                    round_number=request_info.round_number,
                    job_id=request_info.request_id,
                    content_values=content_values,
                )
        except (ArchiveError, ValueError) as exc:
            self.logger.warning(
                "Record reuse plan failed for job %s (%s); running the full job",
                request_info.request_id,
                exc,
            )
            return None
        _report_level_runs(plan, level_runs)
        request_info.runtime_graph = planned_graph
        _follow_generated_steps(request_info, plan)
        self._reuse_content_reads[request_info.request_id] = content_values
        self._reuse_read_outputs[request_info.request_id] = (
            await self._aggregate_read_outputs(request_info)
        )
        served = plan.served_nodes()
        assignment = {
            worker: kept
            for worker, nodes in schedule.worker_assignment.items()
            if (kept := [node for node in nodes if node not in served])
        }
        schedule = _assign_generated_steps(
            Schedule(worker_assignment=assignment),
            request_info.runtime_graph,
            worker_ids,
            request_info.gpu_worker_ids,
        )
        return plan, schedule

    def _draft(self, request_info: RequestInfo, written: Publication) -> None:
        """Keep a batch's drafted records for its job's single publication, each
        member taking only the entries and index rows targeted at itself."""
        if not request_info.store_records:
            return
        for member in sorted(request_info.member_request_ids) or [
            request_info.request_id
        ]:
            current = self._publications.get(member)
            if current is None:
                self._publications[member] = written.for_member(member)
                continue
            current.adopt(written.for_member(member))

    def pending_entries(self, request_id: str) -> dict[str, RecordEntry]:
        """The request's drafted entries by digest, for a later plan to serve."""
        publication = self._publications.get(request_id)
        if publication is None:
            return {}
        return {entry.digest: entry for entry in publication.entries}

    def _job_pending(self, request_info: RequestInfo) -> dict[str, RecordEntry]:
        """Every member job's drafted entries, since one batch's own id is the
        synthetic ``exec-`` one and its records are filed under the owning jobs."""
        pending: dict[str, RecordEntry] = {}
        for member in sorted(request_info.member_request_ids) or [
            request_info.request_id
        ]:
            pending |= self.pending_entries(member)
        return pending

    async def publish_records(self, job_id: str) -> list[RecordConflict]:
        """Publish one job's drafted records at its success boundary, once every
        batch has finished, and return the publication's conflicts."""
        publication = self._publications.pop(job_id, None)
        if publication is None or publication.failed:
            return []
        if not (publication.entries or publication.has_index_rows):
            return []
        writer = RecordWriter(
            storage=get_job_storage(), enabled=True, logger=self.logger
        )
        try:
            return await writer.publish(publication, job_id=job_id)
        except (ArchiveError, ValueError) as exc:
            self.logger.warning(
                "Record store publish failed for job %s (%s); job results are"
                " unaffected",
                job_id,
                exc,
            )
            return []

    def drop_publication(self, request_id: str) -> None:
        """Drop a request's unpublished records, so a later job never reuses them."""
        self._publications.pop(request_id, None)

    def refuse_publication(self, request_info: RequestInfo) -> None:
        """Mark this job's publication failed, so no later batch of the same job
        republishes what an earlier batch refused or could not write.

        The publication stays until the job's success boundary drops it; a later
        draft must not start a fresh one that would publish the rest. A refusal
        before the job drafted anything starts a failed one to stand in."""
        if not request_info.store_records:
            return
        for member in sorted(request_info.member_request_ids) or [
            request_info.request_id
        ]:
            publication = self._publications.setdefault(member, Publication())
            publication.failed = True

    async def _plan_levels(
        self, request_info: RequestInfo, schedule: Schedule, worker_ids: Sequence[str]
    ) -> tuple[
        dict[str, NodeRecords], ReusePlan, RuntimeGraph, dict[str, RecordDecision]
    ]:
        """Run the structural phase, then plan and dispatch one model level at a
        time, so every level's expands and joins have this run's stored rows
        before the next level plans.

        The phase writes the structural steps above the first model op. Each
        round then plans over the whole graph on what is stored and dispatches
        the first model level with its own python ancestry, so the round after
        probes the level below on those records and its keyed model ops decide
        per record. ``level_runs`` holds each dispatched op's miss, so the
        report keeps the reason it ran rather than the hit its own records then
        answer."""
        source = request_info.runtime_graph
        phase = await self._run_structure(request_info, schedule)
        content_values, written = phase.content, phase.written
        level_runs: dict[str, RecordDecision] = {}
        ran: set[str] = set()
        """The model ops a level already dispatched, so the loop never picks one
        again; a step stays out of it, so a later level keeps the step it reads."""
        plan = ReusePlan(outputs=source.output_node_map.copy())
        planned = source

        async def replan(
            content: dict[str, NodeRecords], held: dict[str, list[RecordEntry]]
        ) -> tuple[ReusePlan, RuntimeGraph]:
            return await asyncio.to_thread(
                ReusePlanner(
                    storage=get_job_storage(),
                    logger=self.logger,
                    pending=self._job_pending(request_info),
                ).plan,
                runtime_graph=source,
                round_number=request_info.round_number,
                job_id=request_info.request_id,
                content_values=content,
                written=held,
            )

        for _ in range(_MAX_MODEL_LEVELS):
            plan, planned = await replan(content_values, written)
            wave = [
                node_id
                for node_id in _first_level(
                    planned, source.output_node_map, plan.refused, content_values
                )
                if node_id not in ran
            ]
            if not wave:
                break
            ran.update(
                node_id
                for node_id in wave
                if planned.nodes[node_id].task_type in _MODEL_TASK_TYPES
            )
            for decision in plan.decisions:
                if decision.node in wave:
                    level_runs[decision.node] = decision.model_copy(
                        update={"decision": DecisionState.MISS}
                    )
            written, content_values = await self._run_level(
                request_info,
                schedule,
                source,
                plan,
                wave,
                worker_ids,
                written,
                content_values,
            )
        else:
            # The cap ended the loop after a dispatch, so plan once more and hand
            # the main run what is left rather than the graph before that level.
            plan, planned = await replan(content_values, written)
        return content_values, plan, planned, level_runs

    async def _run_level(
        self,
        request_info: RequestInfo,
        schedule: Schedule,
        source: RuntimeGraph,
        plan: ReusePlan,
        wave: Sequence[str],
        worker_ids: Sequence[str],
        written: dict[str, list[RecordEntry]],
        content: dict[str, NodeRecords],
    ) -> tuple[dict[str, list[RecordEntry]], dict[str, NodeRecords]]:
        """Dispatch one model level and store its records; return the entries this
        run now holds, with the content-addressed reads among them.

        The level's sub-run comes from the plan's own graph, so a partly served
        op dispatches with the merge step and the pass-throughs that carry its
        rows, and the writer stores the op's records under the op itself. The
        level also carries the python steps that read its ops and feed only a
        later model op, so the plan after them probes the next level on their
        stored rows: a join or expand between two levels is not partly
        servable, and a plan before this sub-run would miss the next level."""
        graph = without_hits(source, plan)
        nodes = _with_generated(graph, plan, wave)
        nodes = _with_between_steps(graph, nodes, plan)
        graph = _sub_graph(graph, nodes)
        level_schedule = _assign_generated_steps(
            _sub_schedule(schedule, graph.node_order),
            graph,
            worker_ids,
            request_info.gpu_worker_ids,
        )
        results, typed, node_task_map = await self._submit_sub_run(
            request_info, level_schedule, graph.node_order, "model level", graph
        )
        self._record_reads(request_info, graph, typed, node_task_map)
        wrote = await self._write_records(
            request_info,
            runtime_graph=graph,
            node_task_map=node_task_map,
            results=results,
            alias=_generated_steps(plan),
            content_nodes=set(plan.content),
            served=_served_for_level(plan, written, graph, content),
            held=plan.held,
        )
        self.logger.info(
            "Record reuse ran %d node(s) of job %s before planning: %s",
            len(wave),
            request_info.request_id,
            ", ".join(wave),
        )
        records = read_back_records(graph, node_task_map, results)
        held = {
            node_id: rec
            for node_id, rec in records.items()
            if node_id in node_task_map and content_addressed(graph.nodes[node_id])
        }
        return {**written, **wrote}, {**content, **held}

    async def _run_unversioned_reads(
        self, request_info: RequestInfo, schedule: Schedule
    ) -> dict[str, NodeRecords]:
        """Re-run the batch's unversioned reads as their own sub-run."""
        reads = _sub_run_reads(request_info.runtime_graph)
        if not reads:
            return {}
        read_graph = _sub_graph(request_info.runtime_graph, reads)
        results, typed, node_task_map = await self._submit_sub_run(
            request_info, schedule, reads, "unversioned read"
        )
        self._record_reads(request_info, read_graph, typed, node_task_map)
        self.logger.info(
            "Record reuse re-ran %d unversioned read(s) of job %s: %s",
            len(reads),
            request_info.request_id,
            ", ".join(reads),
        )
        return read_back_records(read_graph, node_task_map, results)

    def _record_reads(
        self,
        request_info: RequestInfo,
        read_graph: RuntimeGraph,
        results: Mapping[str, Any],
        node_task_map: Mapping[str, str],
    ) -> None:
        """Check each re-ran read's key and keep the responses its outputs need.

        A phase's reads and a later level's add to the same map, so a level
        never drops a read the phase re-ran, and only a content-addressed read
        is kept: a level's own output nodes are not reads."""
        for node_id, task_id in node_task_map.items():
            self._assert_retrieval_key(read_graph, node_id, results[task_id])
        responses = self._reuse_read_responses.setdefault(request_info.request_id, {})
        responses.update(
            {
                node_id: (
                    results[task_id].model_dump(mode="json"),
                    read_graph.output_paths.get(node_id),
                )
                for node_id, task_id in node_task_map.items()
                if node_id in read_graph.output_node_map
                and content_addressed(read_graph.nodes[node_id])
            }
        )

    async def _submit_sub_run(
        self,
        request_info: RequestInfo,
        schedule: Schedule,
        node_ids: Sequence[str],
        label: str,
        graph: RuntimeGraph | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
        """Submit one phase's nodes as a sub-run and wait for it, returning its
        results as plain data, as typed results, and its node-to-task map;
        ``label`` names the phase in a failure, and ``graph`` holds the phase's
        nodes when that is not the request's own graph."""
        if await self.is_request_cancelled(request_info.request_id):
            raise RequestCancelledError(request_info.request_id)
        source = request_info.runtime_graph if graph is None else graph
        sub_graph = _sub_graph(source, node_ids)
        task_spec, _, _ = await self._build_task_spec(
            request_info, sub_graph, schedule=_sub_schedule(schedule, node_ids)
        )
        self._resolve_api_credentials(request_info.member_request_ids, task_spec)
        self._resolve_data_credentials(request_info.member_request_ids, task_spec)
        submit_id = uuid.uuid4().hex
        task_spec["metadata"]["annotations"]["custom"] = {
            "lumilake_submit_id": submit_id
        }
        task_yaml, _ = await asyncio.to_thread(_dump_task_spec_yaml, task_spec)
        workflow_id, task_ids = await self._submit_workflow(task_yaml, submit_id)
        self._request_submits.setdefault(request_info.request_id, []).append(
            workflow_id
        )
        async with self._task_status_lock:
            self._batch_workflow_id.setdefault(
                (request_info.request_id, request_info.batch_id), []
            ).append(workflow_id)
        node_names = [
            node.get("name")
            for node in task_spec["spec"]["graph"].get("nodes", [])
            if node.get("name")
        ]
        _, node_task_map = await self._resolve_task_node_maps(
            workflow_id, task_ids, node_names
        )
        status = {task_id: "PENDING" for task_id in task_ids}
        try:
            await self._await_tasks(status, workflow_id, request_info.request_id, label)
        finally:
            self._workflow_status_cursors.pop(workflow_id, None)
        results: dict[str, Any] = {}
        typed: dict[str, Any] = {}
        for task_id in task_ids:
            node_id = next(
                (node for node, mapped in node_task_map.items() if mapped == task_id),
                None,
            )
            if node_id is None:
                raise RuntimeError(f"{label} task {task_id} names no node")
            if status[task_id] == "FAILED":
                reason = self._task_failure_reason(task_id, node_task_map)
                raise RuntimeError(f"{label} {node_id} failed{reason}")
            typed[task_id] = await self._read_task_result(task_id)
            results[task_id] = typed[task_id].model_dump(mode="json")
        return results, typed, node_task_map

    async def _stored_steps(
        self,
        request_info: RequestInfo,
        node_ids: Collection[str],
        content: Mapping[str, NodeRecords],
    ) -> tuple[dict[str, NodeRecords], RuntimeGraph, ReusePlan]:
        """The steps among ``node_ids`` a plan over the whole graph answers from the
        store, so a phase dispatches only the ones this run owes, the
        graph a partial run dispatches, so a kept step reads a stored producer's
        values, and the plan itself, so the phase runs the reads a missed step
        still needs and writes its rows by the records that plan serves.

        The whole graph is planned, because a step's input identity names the
        inputs it reads, which a trimmed graph would not carry, and with the
        re-ran reads' ``content``, so a step keyed off a read is answered or
        keyed as the plain plan keys it. That pass reads the store's index and
        entries once, which costs little next to the FlowMesh round trip the
        phase makes next."""
        if not node_ids:
            return {}, request_info.runtime_graph, ReusePlan()
        plan, planned_graph = await asyncio.to_thread(
            ReusePlanner(
                storage=get_job_storage(),
                logger=self.logger,
                pending=self._job_pending(request_info),
            ).plan,
            runtime_graph=request_info.runtime_graph,
            round_number=request_info.round_number,
            job_id=request_info.request_id,
            content_values=content,
        )
        stored = {
            node_id: records
            for node_id, records in writer_records(plan, content).items()
            if node_id in plan.hits and node_id in node_ids
        }
        return stored, planned_graph, plan

    async def _run_structure(
        self, request_info: RequestInfo, schedule: Schedule
    ) -> _PhaseRecords:
        """Run and store the structural steps above this batch's model ops, so the
        plan that follows probes each model op on the rows they emit.

        The unversioned reads run first as their own sub-run, and the steps are
        planned with the content those reads returned, so the plan answers every
        step the store holds and keys the rest the way the plain plan does. Only
        the steps it misses then dispatch. Returns the read records the plan
        needs as its content values, and the entries each phase step holds, served
        or written, so a reader keys by the writer's own addresses instead of
        probing them again. A partly served step is left for the plan to probe."""
        content = await self._run_unversioned_reads(request_info, schedule)
        if not request_info.store_records:
            return _PhaseRecords(content)
        structure = _sub_run_structure(request_info.runtime_graph)
        stored, planned, plan = await self._stored_steps(
            request_info, structure, content
        )
        phase = [node_id for node_id in structure if node_id not in stored]
        if not phase:
            # Every structural step the store already answers: no task is worth it.
            return _PhaseRecords(content, _keyed_entries(planned, stored))
        reads = {
            dep
            for node_id in phase
            for dep in planned.nodes[node_id].dependencies
            if dep in content and dep not in plan.content_served
        }
        run = [node_id for node_id in planned.node_order if node_id in {*phase, *reads}]
        graph = _sub_graph(planned, run)
        results, typed, node_task_map = await self._submit_sub_run(
            request_info, schedule, run, "structural step", planned
        )
        self._record_reads(request_info, graph, typed, node_task_map)
        written = await self._write_records(
            request_info,
            runtime_graph=graph,
            node_task_map=node_task_map,
            results=results,
            served=writer_records(plan, content),
            content_nodes=set(content),
            held=plan.held,
        )
        self.logger.info(
            "Record reuse ran %d step(s) of job %s before planning: %s",
            len(phase),
            request_info.request_id,
            ", ".join(phase),
        )
        computed = {
            node_id: entries
            for node_id, entries in written.items()
            if node_id not in plan.partial
        }
        return _PhaseRecords(content, {**_keyed_entries(planned, stored), **computed})

    async def _aggregate_read_outputs(
        self, request_info: RequestInfo
    ) -> dict[str, list[str]]:
        """Export the re-ran reads that are declared outputs."""
        exported: dict[str, list[str]] = {}
        responses = self._reuse_read_responses.get(request_info.request_id, {})
        for node_id, (response, path) in responses.items():
            if not isinstance(response, dict):
                raise RuntimeError(f"unversioned read {node_id} returned no response")
            exported[node_id] = await self._aggregate_output_node(
                output_op_id=node_id,
                output_task_id="",
                request_id=request_info.request_id,
                items=self._resolve_output_items(
                    DataRetrievalResult.model_validate(response), node_id
                ),
                output_path=path,
                list_lambda=False,
                list_lambda_cardinality=False,
            )
        return exported

    async def _read_task_result(self, task_id: str) -> AnyExecutorResult:
        """One finished task's typed response."""
        return await _retry_transient_read(
            partial(self.fm.results.retrieve, task_id), f"task {task_id}"
        )

    async def _await_tasks(
        self, status: dict[str, str], workflow_id: str, request_id: str, label: str
    ) -> None:
        """Poll one sub-run's tasks until every one is terminal; ``label`` names
        the sub-run in a timeout."""
        poll_interval = envs.LUMILAKE_POLL_INTERVAL_SECONDS
        timeout = envs.LUMILAKE_POLL_TIMEOUT_SECONDS
        start = time.time()
        while (elapsed := time.time() - start) < timeout:
            if await self.is_request_cancelled(request_id):
                raise RequestCancelledError(request_id)
            if await self.update_task_status(status, workflow_id):
                return
            await asyncio.sleep(poll_interval)
        raise RuntimeError(f"{label} timed out after {elapsed:.0f}s")

    async def _write_records(
        self,
        request_info: RequestInfo,
        *,
        runtime_graph: RuntimeGraph,
        node_task_map: Mapping[str, str],
        results: Mapping[str, Any],
        served: Mapping[str, NodeRecords] | None = None,
        content_nodes: Collection[str] = (),
        alias: Mapping[str, str] | None = None,
        held: Mapping[str, RecordEntry] | None = None,
    ) -> dict[str, list[RecordEntry]]:
        """Draft this batch's records into its job's publication; a write error never
        fails the job. Returns the entries drafted for each producing node, by node
        id, with an expand's child counts left out: they are not a record of its
        step."""
        writer = RecordWriter(
            storage=get_job_storage(),
            enabled=request_info.store_records,
            logger=self.logger,
        )
        job_ids = sorted(request_info.member_request_ids) or [request_info.request_id]
        try:
            written, publication = await writer.write(
                job_id=job_ids[0],
                member_job_ids=job_ids,
                round_number=request_info.round_number,
                runtime_graph=runtime_graph,
                node_task_map=node_task_map,
                results=results,
                member_store=request_info.member_store,
                member_rounds=request_info.member_rounds,
                node_owners=request_info.task_owner_members,
                served=served,
                content_nodes=content_nodes,
                alias=alias,
                held=held,
            )
        except RecordClash as exc:
            self.logger.warning(
                "Record store write refused for job %s (%s); its results are"
                " unaffected and its records are not stored",
                job_ids[0],
                exc.reason,
            )
            request_info.store_refusals.append(
                StoreRefusal(
                    op=exc.op,
                    record=exc.record,
                    round=exc.round_number,
                    reason=exc.reason,
                )
            )
            self.refuse_publication(request_info)
            return {}
        except (ArchiveError, ValueError) as exc:
            self.logger.warning(
                "Record store write failed for job %s (%s); job results are unaffected",
                job_ids[0],
                exc,
            )
            self.refuse_publication(request_info)
            return {}
        self._draft(request_info, publication)
        return _own_written(written)

    async def _build_task_spec(
        self,
        request_info: RequestInfo,
        runtime_graph: RuntimeGraph,
        schedule: Schedule | None = None,
    ) -> tuple[dict[str, Any], list[tuple[int, str]], dict[str, str]]:
        """
        Build a Flowmesh-compatible task specification from Lumilake's runtime graph.

        Parameters
        ----------
        request_info : RequestInfo
            Request metadata including request_id and config flags
        runtime_graph : RuntimeGraph
            The runtime graph to submit
        schedule : Schedule, optional
            Worker assignment.

        Returns
        -------
        tuple
            - Flowmesh YAML task specification
            - Output node indices
            - Flowmesh node name -> raw runtime node ID mapping
        """
        nodes = runtime_graph.to_flowmesh_nodes()
        self._apply_per_node_resource_hints(
            nodes, runtime_graph, request_info.hardware_requirements
        )
        output_node_indices: list[tuple[int, str]] = []
        for idx, node_id in enumerate(runtime_graph.node_order):
            if node_id in runtime_graph.output_node_map:
                output_node_indices.append((idx, node_id))
        flowmesh_to_raw: dict[str, str] = {}
        for node in nodes:
            node_name = node.get("name")
            if not isinstance(node_name, str) or not node_name:
                raise ValueError("FlowMesh node is missing a valid 'name'")
            flowmesh_to_raw[node_name] = node_name

        active_worker_assignment = (
            {
                worker: list(node_ids)
                for worker, node_ids in schedule.worker_assignment.items()
            }
            if schedule is not None
            else {}
        )
        if schedule is not None:
            rewrite = self._rewrite_nodes_for_shard_intent(
                nodes=nodes,
                worker_assignment=active_worker_assignment,
                output_node_names=[node_id for _, node_id in output_node_indices],
            )
            nodes = rewrite.nodes
            active_worker_assignment = rewrite.worker_assignment
            flowmesh_to_raw = rewrite.flowmesh_to_raw

        python_nodes: list[tuple[dict[str, Any], dict[str, Any], str, PythonData]] = []
        final_plans: list[python_step.ColumnPlan] = []
        for node in nodes:
            node_name = node["name"]
            view_spec = node["spec"]
            if view_spec["taskType"] != PYTHON_TASK_TYPE:
                continue
            data_spec = PythonData.model_validate(view_spec["data"])
            python_nodes.append((node, view_spec, node_name, data_spec))
            final_plans.append(data_spec.plan)

        published_blobs = await self._publish_python_task_blobs(final_plans)

        for node, view_spec, node_name, data_spec in python_nodes:
            generated = python_step.flowmesh_spec(
                node_name,
                data_spec,
                published_blobs,
            )
            node["spec"] = {
                key: value
                for key, value in view_spec.items()
                if key not in {"data", "code", "blobs"}
            } | generated

        spec: dict[str, Any] = {
            "apiVersion": "mloc/v1",
            "kind": "InferenceTask",
            "metadata": {
                "name": f"lumilake-{request_info.request_id}",
                "owner": "lumilake",
                "annotations": {
                    "description": (
                        "Lumilake logical plan execution for request"
                        f" {request_info.request_id}"
                    ),
                },
            },
            "spec": {
                "taskType": "inference",
                "resources": {
                    "replicas": 1,
                    "hardware": {
                        "cpu": resolve_cpu(request_info.hardware_requirements),
                        "memory": resolve_memory(request_info.hardware_requirements),
                    },
                },
                "graph": {
                    "nodes": nodes,
                },
                "output": {
                    "destination": _runtime_output_destination(),
                    "artifacts": ["results.json", "logs"],
                },
            },
        }

        # Add schedule hint as annotation if provided.
        if schedule is not None:
            node_names = []
            for node in nodes:
                node_name = node.get("name")
                if not isinstance(node_name, str) or not node_name:
                    raise ValueError(
                        "FlowMesh rewritten node is missing a valid 'name'"
                    )
                node_names.append(node_name)
            (
                schedule_hint,
                per_node_selected_worker_candidates,
            ) = self._build_flat_schedule_hint(
                worker_assignment=active_worker_assignment,
                node_names=node_names,
                node_dependencies={
                    node_name: [
                        dep
                        for dep in node.get("dependsOn") or []
                        if isinstance(dep, str)
                    ]
                    for node_name, node in (
                        (str(item.get("name")), item) for item in nodes
                    )
                },
                gpu_worker_ids=request_info.gpu_worker_ids,
            )
            schedule_hint_annotation: dict[str, Any] = {
                "node_execution_order": schedule_hint,
            }
            if per_node_selected_worker_candidates:
                schedule_hint_annotation["selected_worker"] = {
                    "selected": per_node_selected_worker_candidates
                }
            spec["metadata"]["annotations"]["schedule_hint"] = schedule_hint_annotation

        return spec, output_node_indices, flowmesh_to_raw

    def _resolve_api_credentials(
        self, member_request_ids: set[str], task_spec: dict[str, Any]
    ) -> None:
        """Replace the constant API credential placeholder in each api node's
        Authorization header with the real value at dispatch time. Trusted
        origins re-resolve deterministically from server config; untrusted
        origins use the caller-supplied credential from the dispatch-token
        store, keyed by the originating job id (``member_request_ids``) rather
        than the synthetic ``exec-*`` request id. If nothing resolves, the
        placeholder is left in place so the endpoint fails loudly on auth
        rather than sending an empty header."""
        nodes = task_spec.get("spec", {}).get("graph", {}).get("nodes", [])
        if not isinstance(nodes, list):
            return
        for node in nodes:
            if not isinstance(node, dict):
                continue
            api_spec = node.get("spec", {}).get("api")
            if not isinstance(api_spec, dict):
                continue
            headers = api_spec.get("headers")
            if not isinstance(headers, dict):
                continue
            auth = headers.get("Authorization")
            if auth != _API_CREDENTIAL_PLACEHOLDER:
                continue
            url = api_spec.get("url")
            if isinstance(url, str) and is_api_origin_trusted(url):
                resolved = resolve_api_credential(url)
            else:
                resolved = next(
                    (
                        self.get_api_credential(request_id)
                        for request_id in member_request_ids
                        if self.get_api_credential(request_id) is not None
                    ),
                    None,
                )
            if resolved:
                headers["Authorization"] = _with_auth_scheme(resolved)

    def _resolve_data_credentials(
        self, member_request_ids: set[str], task_spec: dict[str, Any]
    ) -> None:
        """Point every data spec in the task at the batch's lum.id/data job
        credential. The queue partitions by data-credential digest, so all
        members of a batch share one credential (or none, in which case the
        server's LUMID_DATA_TOKEN built into the graph stays)."""
        credentials = [self.get_data_credential(r) for r in member_request_ids]
        credential = next((c for c in credentials if c is not None), None)
        if credential is not None:
            _rewrite_data_credentials(task_spec, credential)

    def _apply_per_node_resource_hints(
        self,
        nodes: list[dict[str, Any]],
        runtime_graph: RuntimeGraph,
        hardware: HardwareRequirements | None,
    ) -> None:
        cpu = resolve_cpu(hardware)
        memory = resolve_memory(hardware)
        gpu_count = _resolve_gpu_count(hardware)
        gpu_memory = _resolve_gpu_memory(hardware)
        gpu_nodes = 0
        cpu_nodes = 0
        for node in nodes:
            node_name = node.get("name")
            if not isinstance(node_name, str):
                continue
            runtime_op = runtime_graph.nodes.get(node_name)
            if runtime_op is None:
                continue
            if runtime_op.data_spec.gpu_request is not None:
                # The step carries its own GPU request in its task spec.
                gpu_nodes += 1
                continue
            if self._runtime_op_requires_gpu(runtime_op):
                if gpu_count <= 0:
                    raise ValueError(
                        f"hardware.gpu={gpu_count} but runtime node {node_name!r}"
                        " requires a GPU worker (vLLM / transformers / diffusers /"
                        " text-to-image)."
                    )
                gpu_nodes += 1
                node_spec = node.setdefault("spec", {})
                if not isinstance(node_spec, dict):
                    continue
                node_resources = node_spec.setdefault("resources", {})
                if not isinstance(node_resources, dict):
                    continue
                node_hardware = node_resources.setdefault("hardware", {})
                if not isinstance(node_hardware, dict):
                    continue
                node_hardware["cpu"] = cpu
                node_hardware["memory"] = memory
                node_hardware["gpu"] = {
                    "type": "any",
                    "count": gpu_count,
                    "memory": gpu_memory,
                }
            else:
                cpu_nodes += 1
        self.logger.info(
            "Applied per-node resource hints: gpu_required_nodes=%d"
            " cpu_eligible_nodes=%d",
            gpu_nodes,
            cpu_nodes,
        )

    @staticmethod
    def _runtime_op_requires_gpu(runtime_op: RuntimeOp) -> bool:
        if runtime_op.data_spec.gpu_request is not None:
            return True
        backend = (runtime_op.backend or "").strip().lower()
        if backend in {"vllm", "transformers", "diffusers", "omni"}:
            return True
        task_type = (runtime_op.task_type or "").strip().lower()
        return task_type in {"inference", "embedding", "diffusion"}

    @staticmethod
    def _build_flat_schedule_hint(
        *,
        worker_assignment: Mapping[str, Sequence[str]],
        node_names: list[str],
        gpu_worker_ids: set[str],
        node_dependencies: Mapping[str, Sequence[str]],
    ) -> tuple[list[str], dict[str, list[str]]]:
        per_node_selected_worker_candidates: dict[str, list[str]] = {}
        node_set = set(node_names)
        node_to_workers: dict[str, list[str]] = {}
        seen_nodes: set[str] = set()
        # A node ranks by its earliest slot in any worker's list, so the ready
        # order interleaves the workers' lists instead of draining one first.
        slot_rank: dict[str, tuple[int, int]] = {}

        for worker_index, (worker, worker_nodes) in enumerate(
            worker_assignment.items()
        ):
            local_seen: set[str] = set()
            for slot, node_name in enumerate(worker_nodes):
                if node_name in local_seen:
                    raise ValueError(
                        "Invalid schedule hint: duplicate node found within worker "
                        f"assignment for worker '{worker}': {node_name}"
                    )
                local_seen.add(node_name)
                if node_name not in node_set:
                    raise ValueError(
                        "Invalid schedule hint: worker assignment references unknown"
                        f" node '{node_name}'"
                    )
                candidates = node_to_workers.setdefault(node_name, [])
                if worker not in candidates:
                    candidates.append(worker)
                seen_nodes.add(node_name)
                rank = (slot, worker_index)
                if node_name not in slot_rank or rank < slot_rank[node_name]:
                    slot_rank[node_name] = rank

        if seen_nodes != node_set:
            missing = sorted(node_set - seen_nodes)
            extra = sorted(seen_nodes - node_set)
            raise ValueError(
                "Invalid internal schedule: worker assignment does not cover graph"
                f" nodes. Missing: {missing}, extra: {extra}"
            )
        # Candidates are a restriction, so a node the plan put on a GPU worker
        # keeps that worker and every other node offers the CPU workers.
        cpu_worker_ids = [
            worker for worker in worker_assignment if worker not in gpu_worker_ids
        ]
        for node_name in node_names:
            plan_workers = node_to_workers[node_name]
            if not cpu_worker_ids or any(
                worker in gpu_worker_ids for worker in plan_workers
            ):
                per_node_selected_worker_candidates[node_name] = plan_workers.copy()
            else:
                per_node_selected_worker_candidates[node_name] = cpu_worker_ids.copy()

        order_index = {node_id: idx for idx, node_id in enumerate(node_names)}
        in_degree: dict[str, int] = {node_id: 0 for node_id in node_names}
        children: dict[str, list[str]] = {node_id: [] for node_id in node_names}
        for node_id in node_names:
            for dep in node_dependencies.get(node_id, ()):
                if dep not in node_set:
                    continue
                if dep == node_id:
                    raise ValueError(
                        "Invalid schedule hint dependency graph: self dependency on"
                        f" '{node_id}'"
                    )
                in_degree[node_id] += 1
                children[dep].append(node_id)

        heap: list[tuple[tuple[int, int], int, str]] = []
        for node_id in node_names:
            if in_degree[node_id] != 0:
                continue
            heapq.heappush(
                heap,
                (
                    slot_rank[node_id],
                    order_index[node_id],
                    node_id,
                ),
            )

        ordered_nodes: list[str] = []
        while heap:
            _, _, node_id = heapq.heappop(heap)
            ordered_nodes.append(node_id)
            for child in children[node_id]:
                in_degree[child] -= 1
                if in_degree[child] != 0:
                    continue
                heapq.heappush(
                    heap,
                    (
                        slot_rank[child],
                        order_index[child],
                        child,
                    ),
                )

        if len(ordered_nodes) != len(node_names):
            raise ValueError(
                "Invalid schedule hint dependency graph: cycle detected in flowmesh"
                " nodes"
            )

        return ordered_nodes, per_node_selected_worker_candidates

    def _rewrite_nodes_for_shard_intent(
        self,
        *,
        nodes: list[dict[str, Any]],
        worker_assignment: Mapping[str, Sequence[str]],
        output_node_names: Sequence[str] = (),
    ) -> ShardRewriteResult:
        node_map: dict[str, dict[str, Any]] = {}
        node_order: list[str] = []
        for node in nodes:
            name = node.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("FlowMesh node is missing a valid 'name'")
            if name in node_map:
                raise ValueError(f"Duplicate FlowMesh node name: {name}")
            node_map[name] = node
            node_order.append(name)

        node_candidates, normalized_assignment = self._collect_node_worker_candidates(
            worker_assignment=worker_assignment,
            node_names=node_order,
        )
        baseline_node_candidates = {
            node_id: list(workers) for node_id, workers in node_candidates.items()
        }
        explicit_shard_intent_nodes = {
            node_id: workers
            for node_id, workers in baseline_node_candidates.items()
            if len(workers) > 1
        }
        if not explicit_shard_intent_nodes:
            return ShardRewriteResult(
                nodes=[copy.deepcopy(node_map[name]) for name in node_order],
                worker_assignment=normalized_assignment,
                flowmesh_to_raw={name: name for name in node_order},
            )
        shard_nodes_by_raw: dict[str, list[str]] = {}
        partitions_by_raw: dict[str, list[tuple[int, int]]] = {}
        effective_node_candidates = {
            node_id: list(workers) for node_id, workers in node_candidates.items()
        }
        rewrite_order = self._build_shard_rewrite_topological_order(
            node_order=node_order,
            node_map=node_map,
        )

        for node_id in rewrite_order:
            workers = explicit_shard_intent_nodes.get(node_id)
            if workers is None:
                continue
            shard_count = len(workers)
            fail_reason: tuple[str, str] | None = None
            try:
                spec = node_map[node_id].get("spec")
                if not isinstance(spec, dict):
                    fail_reason = (
                        "non-partitionable boundary",
                        "node spec is not a mapping",
                    )
                else:
                    spec_data = spec.get("data")
                    if not isinstance(spec_data, Mapping):
                        fail_reason = (
                            "non-partitionable boundary",
                            "spec.data is missing or invalid",
                        )
                    else:
                        deps = node_map[node_id].get("dependsOn")
                        dep_list = (
                            [dep for dep in deps if isinstance(dep, str)]
                            if isinstance(deps, list)
                            else []
                        )
                        local_partition_total = self._resolve_static_partition_total(
                            raw_node_id=node_id,
                            data_spec=spec_data,
                            context_node_id=node_id,
                        )
                        dep_shard_counts = [
                            len(shard_nodes_by_raw[dep])
                            for dep in dep_list
                            if dep in shard_nodes_by_raw
                        ]
                        if fail_reason is None and local_partition_total is None:
                            if not dep_list:
                                fail_reason = (
                                    "non-partitionable boundary",
                                    (
                                        "node has no partitionable local inputs or"
                                        " dependencies"
                                    ),
                                )
                            elif not dep_shard_counts:
                                inferred_dep_total = (
                                    self._infer_unsharded_dependency_total(
                                        raw_node_id=node_id,
                                        dependency_ids=dep_list,
                                        node_map=node_map,
                                    )
                                )
                                if (
                                    inferred_dep_total is None
                                    or inferred_dep_total <= 1
                                ):
                                    fail_reason = (
                                        "unresolved sharded deps",
                                        (
                                            "node has no local partition and no sharded"
                                            " dependencies"
                                        ),
                                    )
                        if fail_reason is None and dep_shard_counts:
                            expected_dep_shards = dep_shard_counts[0]
                            if any(
                                count != expected_dep_shards
                                for count in dep_shard_counts
                            ):
                                fail_reason = (
                                    "cardinality mismatch",
                                    "dependency shard counts do not align",
                                )
                            else:
                                shard_count = min(shard_count, expected_dep_shards)
                        if fail_reason is None and shard_count <= 0:
                            fail_reason = (
                                "non-partitionable boundary",
                                "no active shard worker is available",
                            )
                        if fail_reason is None:
                            total_items = self._infer_shard_input_size(
                                raw_node_id=node_id,
                                spec=spec,
                                shard_count=shard_count,
                                dependency_ids=dep_list,
                                partitions_by_raw=partitions_by_raw,
                                node_map=node_map,
                            )
                            shard_count = min(shard_count, max(1, total_items))
                            active_workers = workers[:shard_count]
                            if len(active_workers) != shard_count:
                                fail_reason = (
                                    "non-partitionable boundary",
                                    "failed to resolve active shard workers",
                                )
                            else:
                                effective_node_candidates[node_id] = active_workers
                                partitions_by_raw[node_id] = (
                                    self._build_index_partitions(
                                        total_items, shard_count
                                    )
                                )
                                shard_nodes_by_raw[node_id] = [
                                    f"{node_id}__shard_{idx}"
                                    for idx in range(shard_count)
                                ]
            except ValueError as err:
                fail_reason = (
                    self._classify_shard_boundary_error(str(err)),
                    str(err),
                )

            if fail_reason is None:
                continue
            reason_category, reason_detail = fail_reason
            raise ValueError(
                "Explicit shard-intent rewrite failed for raw node "
                f"'{node_id}' (reason: {reason_category}): {reason_detail}"
            )

        self._pin_non_explicit_unsharded_nodes(
            explicit_shard_intent_nodes=set(explicit_shard_intent_nodes),
            shard_nodes_by_raw=shard_nodes_by_raw,
            node_candidates=effective_node_candidates,
            baseline_node_candidates=baseline_node_candidates,
        )
        rewritten_input_assignment = self._prune_worker_assignment_to_candidates(
            worker_assignment=normalized_assignment,
            node_candidates=effective_node_candidates,
        )

        merge_required_nodes = self._compute_merge_required_nodes(
            node_order=node_order,
            node_map=node_map,
            shard_nodes_by_raw=shard_nodes_by_raw,
            output_node_names=set(output_node_names),
        )

        rewritten_nodes: list[dict[str, Any]] = []
        flowmesh_to_raw: dict[str, str] = {}
        for node_id in node_order:
            base_node = node_map[node_id]
            shard_names = shard_nodes_by_raw.get(node_id)
            if shard_names is None:
                rewritten_node = copy.deepcopy(base_node)
                rewritten_nodes.append(rewritten_node)
                flowmesh_to_raw[node_id] = node_id
                continue

            partitions = partitions_by_raw[node_id]
            if len(partitions) != len(shard_names):
                raise ValueError(
                    f"Internal shard rewrite mismatch for raw node '{node_id}'"
                )
            for shard_idx, shard_name in enumerate(shard_names):
                rewritten_node = copy.deepcopy(base_node)
                rewritten_node["name"] = shard_name
                rewritten_spec = rewritten_node.get("spec")
                if not isinstance(rewritten_spec, dict):
                    raise ValueError(
                        f"FlowMesh node '{node_id}' has invalid spec type for rewrite"
                    )
                spec_data = rewritten_spec.get("data")
                if not isinstance(spec_data, dict):
                    raise ValueError(
                        f"Unsupported shard boundary for raw node '{node_id}':"
                        " spec.data is missing or invalid"
                    )
                start, end = partitions[shard_idx]
                rewritten_spec["data"] = self._slice_static_lists(
                    value=spec_data,
                    raw_node_id=node_id,
                    start=start,
                    end=end,
                    total=partitions[-1][1] if partitions else 0,
                )
                self._rewrite_shard_node_references(
                    raw_node_id=node_id,
                    shard_idx=shard_idx,
                    spec=rewritten_spec,
                    shard_nodes_by_raw=shard_nodes_by_raw,
                )
                self._inline_unsharded_dependency_slices(
                    raw_node_id=node_id,
                    start=start,
                    end=end,
                    total=partitions[-1][1] if partitions else 0,
                    spec=rewritten_spec,
                    shard_nodes_by_raw=shard_nodes_by_raw,
                    node_map=node_map,
                )
                deps = rewritten_node.get("dependsOn")
                rewritten_node["dependsOn"] = self._rewrite_shard_dependencies(
                    deps=deps,
                    shard_idx=shard_idx,
                    shard_nodes_by_raw=shard_nodes_by_raw,
                )
                rewritten_nodes.append(rewritten_node)
                flowmesh_to_raw[shard_name] = node_id
            if node_id in merge_required_nodes:
                merge_node = self._build_merge_node(
                    raw_node_id=node_id,
                    base_node=base_node,
                    shard_names=shard_names,
                    partitions=partitions,
                )
                rewritten_nodes.append(merge_node)
                flowmesh_to_raw[node_id] = node_id

        rewritten_assignment = self._rewrite_worker_assignment_for_shards(
            original_assignment=rewritten_input_assignment,
            shard_nodes_by_raw=shard_nodes_by_raw,
            node_candidates=effective_node_candidates,
            merge_nodes=merge_required_nodes,
        )
        rewritten_names = [str(node.get("name")) for node in rewritten_nodes]
        assigned_names = {
            node_id
            for nodes_per_worker in rewritten_assignment.values()
            for node_id in nodes_per_worker
        }
        missing_assignment = sorted(set(rewritten_names) - assigned_names)
        if missing_assignment:
            raise ValueError(
                "Rewritten schedule does not cover all flowmesh nodes. "
                f"Missing: {missing_assignment}"
            )
        return ShardRewriteResult(
            nodes=rewritten_nodes,
            worker_assignment=rewritten_assignment,
            flowmesh_to_raw=flowmesh_to_raw,
        )

    @staticmethod
    def _classify_shard_boundary_error(message: str) -> str:
        message_lower = message.lower()
        if any(
            token in message_lower
            for token in (
                "cardinality",
                "mismatch",
                "inconsistent static list lengths",
                "do not align",
            )
        ):
            return "cardinality mismatch"
        if "unresolved sharded deps" in message_lower:
            return "unresolved sharded deps"
        return "non-partitionable boundary"

    @staticmethod
    def _build_shard_rewrite_topological_order(
        *,
        node_order: Sequence[str],
        node_map: Mapping[str, Mapping[str, Any]],
    ) -> list[str]:
        node_set = set(node_order)
        in_degree: dict[str, int] = {node_id: 0 for node_id in node_order}
        children: dict[str, list[str]] = {node_id: [] for node_id in node_order}
        for node_id in node_order:
            deps = node_map.get(node_id, {}).get("dependsOn")
            if not isinstance(deps, list):
                continue
            for dep in deps:
                if not isinstance(dep, str) or dep not in node_set:
                    continue
                if dep == node_id:
                    raise ValueError(
                        "Invalid shard rewrite dependency graph: "
                        f"self dependency on '{node_id}'"
                    )
                in_degree[node_id] += 1
                children[dep].append(node_id)

        order_index = {node_id: idx for idx, node_id in enumerate(node_order)}
        heap: list[tuple[int, str]] = []
        for node_id in node_order:
            if in_degree[node_id] == 0:
                heapq.heappush(heap, (order_index[node_id], node_id))

        ordered_nodes: list[str] = []
        while heap:
            _, node_id = heapq.heappop(heap)
            ordered_nodes.append(node_id)
            for child in children[node_id]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    heapq.heappush(heap, (order_index[child], child))

        if len(ordered_nodes) != len(node_order):
            raise ValueError(
                "Invalid shard rewrite dependency graph: cycle detected in flowmesh"
                " nodes"
            )
        return ordered_nodes

    @staticmethod
    def _pin_non_explicit_unsharded_nodes(
        *,
        explicit_shard_intent_nodes: set[str],
        shard_nodes_by_raw: Mapping[str, Sequence[str]],
        node_candidates: dict[str, list[str]],
        baseline_node_candidates: Mapping[str, Sequence[str]],
    ) -> None:
        for node_id, workers in list(node_candidates.items()):
            if node_id in explicit_shard_intent_nodes or node_id in shard_nodes_by_raw:
                continue
            baseline_workers = list(baseline_node_candidates.get(node_id, ()))
            if baseline_workers:
                node_candidates[node_id] = [baseline_workers[0]]
                continue
            if workers:
                node_candidates[node_id] = [workers[0]]

    @staticmethod
    def _prune_worker_assignment_to_candidates(
        *,
        worker_assignment: Mapping[str, Sequence[str]],
        node_candidates: Mapping[str, Sequence[str]],
    ) -> dict[str, list[str]]:
        allowed_workers = {
            node_id: set(workers) for node_id, workers in node_candidates.items()
        }
        pruned_assignment: dict[str, list[str]] = {}
        for worker, node_ids in worker_assignment.items():
            deduped_nodes: list[str] = []
            seen: set[str] = set()
            for node_id in node_ids:
                node_allowed_workers = allowed_workers.get(node_id)
                if (
                    node_allowed_workers is not None
                    and worker not in node_allowed_workers
                ):
                    continue
                if node_id in seen:
                    continue
                seen.add(node_id)
                deduped_nodes.append(node_id)
            pruned_assignment[worker] = deduped_nodes
        return pruned_assignment

    @staticmethod
    def _compute_merge_required_nodes(
        *,
        node_order: Sequence[str],
        node_map: Mapping[str, Mapping[str, Any]],
        shard_nodes_by_raw: Mapping[str, Sequence[str]],
        output_node_names: set[str],
    ) -> set[str]:
        sharded_nodes = set(shard_nodes_by_raw.keys())
        required = {
            node_id for node_id in output_node_names if node_id in sharded_nodes
        }
        for consumer_id in node_order:
            if consumer_id in sharded_nodes:
                continue
            deps = node_map.get(consumer_id, {}).get("dependsOn")
            if not isinstance(deps, list):
                continue
            for dep in deps:
                if isinstance(dep, str) and dep in sharded_nodes:
                    required.add(dep)
        return required

    def _build_merge_node(
        self,
        *,
        raw_node_id: str,
        base_node: Mapping[str, Any],
        shard_names: Sequence[str],
        partitions: Sequence[tuple[int, int]],
    ) -> dict[str, Any]:
        if len(shard_names) != len(partitions):
            raise ValueError(
                f"Internal shard merge mismatch for raw node '{raw_node_id}'"
            )
        base_spec = base_node.get("spec")
        if not isinstance(base_spec, Mapping):
            raise ValueError(
                f"Unsupported shard boundary for raw node '{raw_node_id}': node spec is"
                " not a mapping"
            )

        merge_items: list[dict[str, str]] = []
        for shard_idx, shard_name in enumerate(shard_names):
            start, end = partitions[shard_idx]
            if end <= start:
                continue
            merge_items.append(
                NodeRead(
                    node=shard_name, path=paths.WHOLE_OUTPUT.as_dotted()
                ).model_dump()
            )

        merge_spec: dict[str, Any] = {
            "taskType": "echo",
            "data": {"type": "list", "items": merge_items},
        }
        return {
            "name": raw_node_id,
            "dependsOn": list(shard_names),
            "spec": merge_spec,
        }

    @staticmethod
    def _collect_node_worker_candidates(
        *,
        worker_assignment: Mapping[str, Sequence[str]],
        node_names: Sequence[str],
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        node_set = set(node_names)
        normalized_assignment = {
            worker: list(node_ids) for worker, node_ids in worker_assignment.items()
        }
        candidates: dict[str, list[str]] = {}
        seen_nodes: set[str] = set()
        for worker, node_ids in normalized_assignment.items():
            local_seen: set[str] = set()
            for node_id in node_ids:
                if node_id in local_seen:
                    raise ValueError(
                        "Worker assignment contains duplicate node IDs for worker "
                        f"'{worker}': {node_id}"
                    )
                local_seen.add(node_id)
                if node_id not in node_set:
                    raise ValueError(
                        f"Worker assignment references unknown node '{node_id}'"
                    )
                seen_nodes.add(node_id)
                worker_list = candidates.setdefault(node_id, [])
                if worker not in worker_list:
                    worker_list.append(worker)
        if seen_nodes != node_set:
            missing = sorted(node_set - seen_nodes)
            extra = sorted(seen_nodes - node_set)
            raise ValueError(
                "Worker assignment must cover all runtime nodes exactly at least once. "
                f"Missing: {missing}, extra: {extra}"
            )
        return candidates, normalized_assignment

    def _infer_shard_input_size(
        self,
        *,
        raw_node_id: str,
        spec: Mapping[str, Any],
        shard_count: int,
        dependency_ids: Sequence[str],
        partitions_by_raw: Mapping[str, Sequence[tuple[int, int]]],
        node_map: Mapping[str, Mapping[str, Any]],
    ) -> int:
        data_spec = spec.get("data")
        if not isinstance(data_spec, Mapping):
            raise ValueError(
                f"Unsupported shard boundary for raw node '{raw_node_id}': missing"
                " spec.data"
            )
        local_total = self._resolve_static_partition_total(
            raw_node_id=raw_node_id,
            data_spec=data_spec,
            context_node_id=raw_node_id,
        )
        if local_total is not None:
            return local_total
        dep_totals: list[int] = []
        for dep in dependency_ids:
            dep_partitions = partitions_by_raw.get(dep)
            if dep_partitions is None:
                continue
            if len(dep_partitions) != shard_count:
                raise ValueError(
                    "Unsupported shard boundary for raw node "
                    f"'{raw_node_id}': dependency '{dep}' shard count mismatch"
                )
            dep_totals.append(sum(end - start for start, end in dep_partitions))
        if dep_totals:
            first = dep_totals[0]
            if any(total != first for total in dep_totals):
                raise ValueError(
                    "Unsupported shard boundary for raw node "
                    f"'{raw_node_id}': dependency partition sizes do not align"
                )
            return max(1, first)

        # When direct dependency partitions are not available yet, infer from
        # ancestor nodes that carry static input lists.
        ancestor_totals = self._collect_ancestor_partition_totals(
            raw_node_id=raw_node_id,
            dependency_ids=dependency_ids,
            node_map=node_map,
        )
        if ancestor_totals:
            total = max(ancestor_totals)
            if any(value not in {1, total} for value in ancestor_totals):
                raise ValueError(
                    "Unsupported shard boundary for raw node "
                    f"'{raw_node_id}': ancestor static partition sizes do not align"
                )
            return max(1, total)
        raise ValueError(
            "Unsupported shard boundary for raw node "
            f"'{raw_node_id}': cannot infer static partition size"
        )

    def _collect_ancestor_partition_totals(
        self,
        *,
        raw_node_id: str,
        dependency_ids: Sequence[str],
        node_map: Mapping[str, Mapping[str, Any]],
    ) -> list[int]:
        totals: list[int] = []
        visited: set[str] = set()
        stack: list[str] = [dep for dep in dependency_ids if isinstance(dep, str)]
        while stack:
            node_id = stack.pop()
            if node_id in visited:
                continue
            visited.add(node_id)
            node = node_map.get(node_id)
            if not isinstance(node, Mapping):
                continue
            spec = node.get("spec")
            if isinstance(spec, Mapping):
                data_spec = spec.get("data")
                if isinstance(data_spec, Mapping):
                    total = self._resolve_static_partition_total(
                        raw_node_id=raw_node_id,
                        data_spec=data_spec,
                        context_node_id=node_id,
                    )
                    if total is not None:
                        totals.append(total)
            deps = node.get("dependsOn")
            if isinstance(deps, list):
                for dep in deps:
                    if isinstance(dep, str) and dep not in visited:
                        stack.append(dep)
        return totals

    def _infer_unsharded_dependency_total(
        self,
        *,
        raw_node_id: str,
        dependency_ids: Sequence[str],
        node_map: Mapping[str, Mapping[str, Any]],
    ) -> int | None:
        direct_totals: list[int] = []
        for dep in dependency_ids:
            dep_node = node_map.get(dep)
            if not isinstance(dep_node, Mapping):
                continue
            dep_spec = dep_node.get("spec")
            if not isinstance(dep_spec, Mapping):
                continue
            dep_data = dep_spec.get("data")
            if not isinstance(dep_data, Mapping):
                continue
            dep_total = self._resolve_static_partition_total(
                raw_node_id=raw_node_id,
                data_spec=dep_data,
                context_node_id=dep,
            )
            if dep_total is not None:
                direct_totals.append(dep_total)
        if direct_totals:
            max_total = max(direct_totals)
            if any(total not in {1, max_total} for total in direct_totals):
                raise ValueError(
                    "Unsupported shard boundary for raw node "
                    f"'{raw_node_id}': dependency static partition sizes do not align"
                )
            return max_total
        ancestor_totals = self._collect_ancestor_partition_totals(
            raw_node_id=raw_node_id,
            dependency_ids=dependency_ids,
            node_map=node_map,
        )
        if not ancestor_totals:
            return None
        max_total = max(ancestor_totals)
        if any(total not in {1, max_total} for total in ancestor_totals):
            raise ValueError(
                "Unsupported shard boundary for raw node "
                f"'{raw_node_id}': ancestor static partition sizes do not align"
            )
        return max_total

    def _resolve_static_partition_total(
        self,
        *,
        raw_node_id: str,
        data_spec: Mapping[str, Any],
        context_node_id: str,
    ) -> int | None:
        lengths = self._collect_static_list_lengths(data_spec)
        if not lengths:
            return None
        total = max(lengths)
        for length in lengths:
            if length not in {1, total}:
                raise ValueError(
                    f"Unsupported shard boundary for raw node '{raw_node_id}': node"
                    f" '{context_node_id}' has inconsistent static list lengths"
                    f" {sorted(set(lengths))}"
                )
        return max(1, total)

    @staticmethod
    def _collect_static_list_lengths(value: Any) -> list[int]:
        lengths: list[int] = []
        if isinstance(value, Mapping):
            value_type = value.get("type")
            items = value.get(paths.ITEMS.name)
            if value_type == "list" and isinstance(items, list):
                lengths.append(len(items))
            for item in value.values():
                lengths.extend(
                    FlowmeshRuntimeManager._collect_static_list_lengths(item)
                )
            return lengths
        if isinstance(value, list):
            for item in value:
                lengths.extend(
                    FlowmeshRuntimeManager._collect_static_list_lengths(item)
                )
        return lengths

    def _inline_unsharded_dependency_slices(
        self,
        *,
        raw_node_id: str,
        start: int,
        end: int,
        total: int,
        spec: dict[str, Any],
        shard_nodes_by_raw: Mapping[str, Sequence[str]],
        node_map: Mapping[str, Mapping[str, Any]],
    ) -> None:
        dep_total_cache: dict[str, int | None] = {}

        def dependency_static_total(dep_id: str) -> int | None:
            if dep_id in dep_total_cache:
                return dep_total_cache[dep_id]
            dep_node = node_map.get(dep_id)
            if not isinstance(dep_node, Mapping):
                dep_total_cache[dep_id] = None
                return None
            dep_spec = dep_node.get("spec")
            if not isinstance(dep_spec, Mapping):
                dep_total_cache[dep_id] = None
                return None
            dep_data = dep_spec.get("data")
            if not isinstance(dep_data, Mapping):
                dep_total_cache[dep_id] = None
                return None
            dep_total = self._resolve_static_partition_total(
                raw_node_id=raw_node_id,
                data_spec=dep_data,
                context_node_id=dep_id,
            )
            dep_total_cache[dep_id] = dep_total
            return dep_total

        def rewrite_inline_slice(
            column: dict[str, Any], dep_id: str, path: str
        ) -> None:
            dep_total = dependency_static_total(dep_id)
            if dep_total is not None and dep_total not in {1, total}:
                raise ValueError(
                    f"Unsupported shard boundary for raw node '{raw_node_id}':"
                    f" dependency '{dep_id}' static cardinality {dep_total} does not"
                    f" match shard source cardinality {total}"
                )
            suffix = self._extract_unindexed_items_suffix(path)
            value_rooted = paths.DotPath(path.strip()).is_relative_to(paths.VALUE_FIELD)
            prefix = paths.VALUE_FIELD if value_rooted else paths.DotPath()
            items: list[dict[str, str]] = []
            for source_idx in range(start, end):
                resolved_idx = 0 if dep_total == 1 else source_idx
                items.append(
                    NodeRead(
                        node=dep_id,
                        path=(
                            (prefix + paths.ITEMS)[resolved_idx] + suffix
                        ).as_dotted(),
                    ).model_dump()
                )
            column.pop("node", None)
            column.pop("path", None)
            column["data"] = {"type": "list", "items": items}

        def visit(node: Any) -> None:
            if isinstance(node, dict):
                ref_node = node.get("node")
                if (
                    isinstance(ref_node, str)
                    and ref_node not in shard_nodes_by_raw
                    and ref_node in node_map
                ):
                    ref_path = node.get("path")
                    if ref_path is None:
                        dep_total = dependency_static_total(ref_node)
                        if dep_total != 1:
                            raise ValueError(
                                "Unsupported shard boundary for raw node"
                                f" '{raw_node_id}': dependency '{ref_node}' missing"
                                " path for shard boundary rewrite"
                            )
                    elif isinstance(ref_path, str) and self._is_unindexed_items_path(
                        ref_path
                    ):
                        rewrite_inline_slice(node, ref_node, ref_path)
                for child in node.values():
                    visit(child)
                return
            if isinstance(node, list):
                for child in node:
                    visit(child)

        visit(spec)

    @staticmethod
    def _extract_unindexed_items_suffix(path: str) -> paths.DotPath:
        dotted = paths.DotPath(path.strip())
        root = (
            paths.VALUE_ITEMS
            if dotted.is_relative_to(paths.VALUE_ITEMS)
            else paths.ITEMS
        )
        if not dotted.is_relative_to(root):
            raise ValueError(
                f"Invalid shard boundary rewrite path: expected '{root}*', got '{path}'"
            )
        return dotted.relative_to(root)

    @staticmethod
    def _is_unindexed_items_path(path: str) -> bool:
        dotted = paths.DotPath(path.strip())
        if dotted.is_relative_to(paths.VALUE_ITEMS):
            dotted = dotted.relative_to(paths.VALUE_FIELD)
        indexed = len(dotted.parts) > len(paths.ITEMS.parts) and isinstance(
            dotted.parts[len(paths.ITEMS.parts)], int
        )
        return dotted.is_relative_to(paths.ITEMS) and not indexed

    @staticmethod
    def _build_index_partitions(total: int, shard_count: int) -> list[tuple[int, int]]:
        safe_total = max(1, total)
        safe_count = max(1, shard_count)
        base = safe_total // safe_count
        remainder = safe_total % safe_count
        partitions: list[tuple[int, int]] = []
        start = 0
        for idx in range(safe_count):
            size = base + (1 if idx < remainder else 0)
            end = start + size
            partitions.append((start, end))
            start = end
        return partitions

    def _slice_static_lists(
        self,
        *,
        value: Any,
        raw_node_id: str,
        start: int,
        end: int,
        total: int,
    ) -> Any:
        if isinstance(value, dict):
            cloned = copy.deepcopy(value)
            if cloned.get("type") == "list" and isinstance(
                cloned.get(paths.ITEMS.name), list
            ):
                items = list(cloned.get(paths.ITEMS.name, []))
                if len(items) == total:
                    cloned[paths.ITEMS.name] = items[start:end]
                elif len(items) != 1:
                    raise ValueError(
                        f"Unsupported shard boundary for raw node '{raw_node_id}':"
                        f" static list length {len(items)} cannot be partitioned to"
                        f" total {total}"
                    )
            for key, item in list(cloned.items()):
                if key == paths.ITEMS.name and isinstance(cloned.get("type"), str):
                    continue
                cloned[key] = self._slice_static_lists(
                    value=item,
                    raw_node_id=raw_node_id,
                    start=start,
                    end=end,
                    total=total,
                )
            return cloned
        if isinstance(value, list):
            return [
                self._slice_static_lists(
                    value=item,
                    raw_node_id=raw_node_id,
                    start=start,
                    end=end,
                    total=total,
                )
                for item in value
            ]
        return value

    def _rewrite_shard_node_references(
        self,
        *,
        raw_node_id: str,
        shard_idx: int,
        spec: dict[str, Any],
        shard_nodes_by_raw: Mapping[str, Sequence[str]],
    ) -> None:
        def visit(node: Any) -> None:
            if isinstance(node, dict):
                ref_node = node.get("node")
                if isinstance(ref_node, str):
                    if ref_node in shard_nodes_by_raw:
                        shards = shard_nodes_by_raw[ref_node]
                        if shard_idx >= len(shards):
                            raise ValueError(
                                "Unsupported shard boundary for raw node"
                                f" '{raw_node_id}': shard index mismatch for dependency"
                                f" '{ref_node}'"
                            )
                        node["node"] = shards[shard_idx]
                for item in node.values():
                    visit(item)
            elif isinstance(node, list):
                for item in node:
                    visit(item)

        visit(spec)

    @staticmethod
    def _rewrite_shard_dependencies(
        *,
        deps: Any,
        shard_idx: int,
        shard_nodes_by_raw: Mapping[str, Sequence[str]],
    ) -> list[str]:
        if deps is None:
            return []
        if not isinstance(deps, list):
            raise ValueError("Invalid shard boundary: 'dependsOn' must be a list")
        rewritten: list[str] = []
        for dep in deps:
            if not isinstance(dep, str):
                continue
            shard_nodes = shard_nodes_by_raw.get(dep)
            if shard_nodes is None:
                rewritten.append(dep)
                continue
            if shard_idx >= len(shard_nodes):
                raise ValueError(
                    f"Unsupported shard dependency rewrite for '{dep}': shard index out"
                    " of range"
                )
            rewritten.append(shard_nodes[shard_idx])
        return list(dict.fromkeys(rewritten))

    @staticmethod
    def _rewrite_worker_assignment_for_shards(
        *,
        original_assignment: Mapping[str, Sequence[str]],
        shard_nodes_by_raw: Mapping[str, Sequence[str]],
        node_candidates: Mapping[str, Sequence[str]],
        merge_nodes: set[str],
    ) -> dict[str, list[str]]:
        shard_index_by_worker: dict[str, dict[str, int]] = {}
        primary_worker_by_raw: dict[str, str] = {}
        for node_id, workers in node_candidates.items():
            if node_id not in shard_nodes_by_raw:
                continue
            if not workers:
                raise ValueError(
                    "Invalid shard rewrite assignment: missing worker candidates for "
                    f"node '{node_id}'"
                )
            expected_shard_nodes = shard_nodes_by_raw[node_id]
            if len(workers) != len(expected_shard_nodes):
                raise ValueError(
                    "Invalid shard rewrite assignment: shard worker count mismatch for "
                    f"node '{node_id}'"
                )
            primary_worker_by_raw[node_id] = workers[0]
            for idx, worker in enumerate(workers):
                shard_index_by_worker.setdefault(node_id, {})[worker] = idx

        merge_host_by_raw: dict[str, str] = {}
        worker_ids = list(original_assignment.keys())
        for node_id in merge_nodes:
            if node_id not in shard_nodes_by_raw:
                continue
            shard_workers = set(shard_index_by_worker.get(node_id, {}))
            preferred_workers = [
                worker for worker in worker_ids if worker not in shard_workers
            ]
            if preferred_workers:
                merge_host_by_raw[node_id] = preferred_workers[0]
                continue
            primary_worker = primary_worker_by_raw.get(node_id)
            if primary_worker is None:
                raise ValueError(
                    "Invalid shard rewrite assignment: missing primary worker for "
                    f"merge node '{node_id}'"
                )
            merge_host_by_raw[node_id] = primary_worker

        rewritten: dict[str, list[str]] = {}
        for worker, node_ids in original_assignment.items():
            out: list[str] = []
            seen: set[str] = set()
            for node_id in node_ids:
                shard_nodes = shard_nodes_by_raw.get(node_id)
                if shard_nodes is None:
                    mapped = node_id
                else:
                    shard_idx = shard_index_by_worker.get(node_id, {}).get(worker)
                    if shard_idx is None:
                        if node_id not in merge_nodes:
                            continue
                        merge_host = merge_host_by_raw.get(node_id)
                        if merge_host != worker:
                            continue
                        mapped = node_id
                    else:
                        mapped = shard_nodes[shard_idx]
                if mapped in seen:
                    continue
                seen.add(mapped)
                out.append(mapped)
                if (
                    node_id in merge_nodes
                    and merge_host_by_raw.get(node_id) == worker
                    and node_id not in seen
                ):
                    seen.add(node_id)
                    out.append(node_id)
            rewritten[worker] = out

        for node_id, worker in merge_host_by_raw.items():
            out = rewritten.setdefault(worker, [])
            if node_id not in out:
                out.append(node_id)

        return rewritten

    def release_executions(self, execution_ids: set[str]) -> None:
        """Drop ``_batch_workflow_id`` entries for the given executions.

        Called once a request's ``trace_ids`` have been persisted to
        ``JobStorage``; the in-memory tuple→workflow id map can then go. The
        status cursor of each workflow belongs to its execution loop and is
        dropped when that loop ends, whether or not the release has run yet.

        Snapshots the keys via ``.copy()`` before popping — entries can be
        added on the runtime async thread while we run on the FastAPI thread.
        """
        for key in self._batch_workflow_id.copy():
            if key[0] in execution_ids:
                self._batch_workflow_id.pop(key, None)

    def release_request_task_ids(self, request_id: str) -> None:
        """Drop the member request's owned task ids; other members of a shared
        execution keep theirs until they finish."""
        for key in self._request_task_ids.copy():
            if key[0] == request_id:
                self._request_task_ids.pop(key, None)

    async def _abort_workflow(self, workflow_id: str) -> None:
        """Cancel the workflow of a failing request so its remaining tasks stop
        holding workers."""
        try:
            await self.fm.workflows.cancel(workflow_id)
        except APIError as e:
            self.logger.warning(
                "Failed to cancel workflow %s: %s",
                workflow_id,
                _sanitize_flowmesh_api_error(e),
            )

    async def cancel_request(self, request_id: str) -> None:
        """Cancel all FM workflows for a request. Uses the scheduler
        credential so shutdown cancels (no bearer in scope) still authenticate."""
        async with self._task_status_lock:
            self._cancelled_requests.add(request_id)
            workflow_ids = [
                wf
                for (rid, _), workflows in self._batch_workflow_id.items()
                if rid == request_id
                for wf in workflows
            ]
        if not workflow_ids:
            self.logger.info(
                "Cancellation requested for %s before workflow submission", request_id
            )
            return
        fm = flowmesh_for_server()
        for workflow_id in workflow_ids:
            try:
                await fm.workflows.cancel(workflow_id)
                self.logger.info(f"Successfully cancelled workflow {workflow_id}")
            except APIError as e:
                sanitized = _sanitize_flowmesh_api_error(e)
                self.logger.warning(
                    f"Failed to cancel workflow {workflow_id}: {sanitized}"
                )
