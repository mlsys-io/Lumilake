import asyncio
import base64
import binascii
import copy
import datetime as dt
import hashlib
import io
import json
import re
import tarfile
import tempfile
import uuid
from collections.abc import AsyncIterator, Collection
from dataclasses import asdict
from typing import Any, Self
from urllib.parse import quote as urlquote
from urllib.parse import urlparse

import httpx
import yaml
from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    status,
)
from fastapi.responses import Response, StreamingResponse
from flowmesh import AsyncFlowMesh
from flowmesh.exceptions import (
    APIError,
    AuthenticationError,
    FlowMeshConnectionError,
    NotFoundError,
)
from flowmesh.models.common import LogEvent
from flowmesh.models.result import (
    AnyExecutorResult,
    APIResult,
    BaseExecutorResult,
    ClassificationResult,
    DataProfilingResult,
    DataRetrievalResult,
    EchoResult,
    GenerationUsage,
    InferenceResult,
    PythonResult,
    ServeResult,
    SSHResult,
)
from flowmesh.models.workflows import Workflow
from lumid_hooks import PrincipalContext
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from lumilake import envs
from lumilake.log import Logger, init_child_logger, set_trace_id
from lumilake_hook import DataProfileResultRow, ResourceAction, ResourceKind, UsageRow
from lumilake_server.data_specs import PYTHON_TASK_TYPE, PythonData
from lumilake_server.dynamic.blocks import INPUT_NODE_ID
from lumilake_server.dynamic.driver import (
    STOP,
    DriverProtocolError,
    StopPlan,
    SubgraphPlan,
    build_round,
    compute_observation,
    plan_to_dict,
    planner_messages,
    resolve_subgraph,
    result_outputs,
    round_output_location,
    validate_emitted_subgraph,
    validate_library,
    validate_plan,
    validate_plan_text,
    walk_archived_items,
)
from lumilake_server.dynamic.spec import DriverApi, DynamicSpec
from lumilake_server.dynamic.template import (
    DriverTemplate,
    archive_result_items,
    run_round,
    validate_template,
)
from lumilake_server.graphs import CompiledGraph
from lumilake_server.hooks import IDENTITY_PROVIDERS
from lumilake_server.hooks.security import (
    authenticate_request,
    emit_usage,
    get_runtime_token,
    register_resource,
    require_permission,
    require_scope,
    resolve_accessible_ids,
    run_submission_guards,
)
from lumilake_server.ops.router_ops import expand_routers
from lumilake_server.ops.util_ops import CLEARS_KEY
from lumilake_server.parser import parse_n8n_payload, parse_yaml_payload
from lumilake_server.parser.common import read_workflow_seed
from lumilake_server.parser.keyed_seed import SAMPLE_FN_NAME, rewrite_native_keys
from lumilake_server.parser.yaml_parser import check_keyed_seed_duplicates
from lumilake_server.records import (
    IO_LOCATION_ADAPTER,
    JOB_STATUS_DESCRIPTION,
    JOB_STATUS_VALUES,
    TERMINAL_JOB_STATUSES,
    JobRecord,
    JobStatus,
)
from lumilake_server.runtime import python_step
from lumilake_server.runtime.data_profile_utils import DataProfileSource
from lumilake_server.runtime.flowmesh_client import flowmesh_for, flowmesh_for_token
from lumilake_server.runtime.optimizer import (
    OPTIMIZER_PROVIDERS,
    OPTIMIZER_TYPES,
)
from lumilake_server.runtime.protocol import (
    HardwareRequirements,
    LumilakeRequestConfig,
    LumilakeResponse,
    Priority,
    RequestCancelledError,
)
from lumilake_server.runtime.record_lineage import (
    JobLineageResponse,
    build_lineage_payload,
)
from lumilake_server.runtime.request import WorkflowSliceMeta
from lumilake_server.runtime.runtime_graph import (
    _API_CREDENTIAL_PLACEHOLDER,
    RuntimeGraph,
)
from lumilake_server.runtime.runtime_graph.outputs import output_row_count
from lumilake_server.runtime.runtime_manager import DataCredential
from lumilake_server.runtime.server import LumilakeServer
from lumilake_server.schemas.dispatch import WorkflowDispatch
from lumilake_server.schemas.io import DBLocation, IOLocation, S3Location
from lumilake_server.schemas.progress import (
    JobProgress,
    ProgressDetails,
    ProgressStep,
    WorkflowUsage,
)
from lumilake_server.schemas.record import OpDecision, RecordFlags
from lumilake_server.utils.data_profile_offload import (
    build_request_data_profile_tasks,
    data_profile_registry,
    run_data_profile_task,
)
from lumilake_server.utils.io_locations import normalize_s3_literal
from lumilake_server.utils.job_storage import JobStorage, get_job_storage
from lumilake_server.utils.lumid_data_client import (
    acatalog_column_exists,
    alist_blob_keys,
    data_token_var,
    put_blob,
)
from lumilake_server.utils.parsing import split_bucket_prefix
from lumilake_server.utils.utils import unique_id


def _chunk_inputs(
    inputs: dict[str, list[str]],
    input_batch_size: int,
) -> list[dict[str, list[str]]]:
    lengths = [len(v) for v in inputs.values()]
    max_len = max(lengths) if lengths else 0
    if max_len <= input_batch_size:
        # Nothing is cut, so each column keeps its own length; a column of its
        # own length is read whole by a whole-run op or broadcast, never zipped
        # by position with a wider one.
        return [inputs]
    for vals in inputs.values():
        if len(vals) not in {1, max_len}:
            raise ValueError(
                "workflow inputs list lengths must match or be a single value, or"
                f" set input_batch_size to at least {max_len} so the job runs in"
                " one slice"
            )
    batches: list[dict[str, list[str]]] = []
    for start in range(0, max_len, input_batch_size):
        batch_inputs: dict[str, list[str]] = {}
        for key, vals in inputs.items():
            if len(vals) == 1:
                batch_inputs[key] = vals
            else:
                batch_inputs[key] = vals[start : start + input_batch_size]
        batches.append(batch_inputs)
    return batches


def _input_shape(inputs: dict[str, list[str]]) -> tuple[int, tuple[str, ...]]:
    lengths = [len(v) for v in inputs.values()]
    max_len = max(lengths) if lengths else 0
    varying = tuple(sorted(key for key, vals in inputs.items() if len(vals) > 1))
    return max_len, varying


def _redact_api_credentials(value: Any) -> Any:
    """Return a copy of ``value`` with every ``config.api.authorization``
    credential replaced by a constant, so the template hash is insensitive to
    the secret while remaining sensitive to every other workflow field."""
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            if key == "authorization" and isinstance(item, str):
                redacted[key] = _API_CREDENTIAL_PLACEHOLDER
            else:
                redacted[key] = _redact_api_credentials(item)
        return redacted
    if isinstance(value, list):
        return [_redact_api_credentials(item) for item in value]
    return value


def _workflow_template_hash(workflow_payload: Any, workflow_format: str) -> str:
    payload = {
        "format": workflow_format,
        "workflow": _redact_api_credentials(workflow_payload),
    }
    # `default=str` is a defensive fallback: YAML (and n8n workflows that
    # were loaded through a permissive parser) can contain non-JSON-native
    # scalars like ``datetime.date`` from unquoted ``YYYY-MM-DD`` fields.
    # Without this, a template hash computation would raise ``TypeError``
    # and surface as a 500. The str() representation is stable-enough for
    # hashing purposes since the same input always produces the same str.
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _refuse_non_string_yaml_keys(value: Any, idx: int, path: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"Invalid workflow YAML for index {idx}: mapping key "
                        f"{key!r} at {path} is not a string; quote the key"
                    ),
                )
            _refuse_non_string_yaml_keys(item, idx, f"{path}.{key}")
    elif isinstance(value, list):
        for position, item in enumerate(value):
            _refuse_non_string_yaml_keys(item, idx, f"{path}[{position}]")


def _decode_workflow_body(raw: str, workflow_format: str, idx: int) -> Any:
    """Decode the raw ``entry.workflow`` string for the declared format.

    ``native``/``n8n`` are JSON-encoded; ``yaml`` is a YAML document. The
    resulting Python object is stored as ``workflow_payload`` and flows into
    the template-hash + parser-dispatch paths below.
    """
    if workflow_format == "yaml":
        try:
            payload = yaml.safe_load(raw)
        except yaml.MarkedYAMLError as exc:
            mark = exc.problem_mark
            if mark is not None:
                line = mark.line + 1
                column = mark.column + 1
                detail = (
                    f"Invalid workflow YAML for index {idx} at "
                    f"line {line}, column {column}: {exc}"
                )
            else:
                detail = f"Invalid workflow YAML for index {idx}: {exc}"
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=detail,
            ) from exc
        except yaml.YAMLError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid workflow YAML for index {idx}: {exc}",
            ) from exc
        _refuse_non_string_yaml_keys(payload, idx, "$")
        return payload
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid workflow JSON for index {idx}: {exc}",
        ) from exc


def _decode_dynamic_spec(raw: str, idx: int) -> DynamicSpec:
    """Decode and validate a dynamic workflow YAML spec for index ``idx``.

    Raises ``HTTPException`` 422 for malformed YAML, a non-mapping top level,
    or a spec that fails ``DynamicSpec`` validation.
    """
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid dynamic workflow YAML for index {idx}: {exc}",
        ) from exc
    if not isinstance(data, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Dynamic workflow for index {idx} must contain a mapping at "
                "the top level"
            ),
        )
    try:
        return DynamicSpec.model_validate(data)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid dynamic workflow spec for index {idx}: {exc}",
        ) from exc


def _effective_dynamic_output_location(
    dynamic_output_location: dict[str, Any] | None,
    entry_output_location: Any,
) -> IOLocation:
    """Resolve the effective dynamic output location using the shared rule.

    A dynamic spec's declared ``driver.output_location`` takes precedence over
    the envelope's per-entry location; the shadowed entry location is ignored.
    DB output locations are rejected. Shared by submit and preview so both doors
    validate the same effective value.
    """
    if dynamic_output_location is not None:
        try:
            location = _resolve_output_location(
                IO_LOCATION_ADAPTER.validate_python(dynamic_output_location)
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Invalid dynamic workflow driver output_location: {exc}",
            ) from exc
    else:
        try:
            location = _resolve_output_location(entry_output_location)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
    if isinstance(location, DBLocation):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="DBLocation output is not supported",
        )
    return location


def _render_dynamic_round0(
    spec: DynamicSpec,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Render the round-0 native graph for a validated dynamic spec.

    With ``api`` set the graph is ``None`` because round 0 dispatches no graph.
    """
    if spec.driver.poll_interval != 2.0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "dynamic workflow poll_interval is not supported server-side; "
                "omit it or use the default"
            ),
        )
    declared_output_location = spec.driver.output_location
    try:
        validate_library(spec.library)
        if spec.driver.template is not None:
            validate_template(
                spec.driver.template,
                spec.library,
                max_nodes_per_round=spec.driver.max_nodes_per_round,
            )
        if spec.driver.api is not None or spec.driver.template is not None:
            return None, declared_output_location
        round_build = build_round(
            [],
            node_registry={},
            round_index=0,
            goal=spec.goal,
            observations=[],
            topology=[],
            preview_width=spec.driver.preview_width,
            model=spec.driver.model,
            max_tokens=spec.driver.max_tokens,
            temperature=spec.driver.temperature,
            threshold=spec.driver.threshold,
            library=spec.library,
            chat_template_kwargs=spec.driver.chat_template_kwargs,
            max_model_len=spec.driver.max_model_len,
            gpu_memory_utilization=spec.driver.gpu_memory_utilization,
            dtype=spec.driver.dtype,
            extra_engine_kwargs=spec.driver.extra_engine_kwargs,
            job_seed=spec.seed,
            symbols=[],
        )
        return round_build.graph, declared_output_location
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid dynamic workflow spec for index: {exc}",
        ) from exc


def _refuse_repeated_seed_keys(
    workflow_format: str, workflow_payload: Any, inputs: dict[str, list[str]]
) -> None:
    """Refuse a repeated seed key before slicing splits the input set."""
    if workflow_format != "yaml" or not isinstance(workflow_payload, dict):
        return
    try:
        check_keyed_seed_duplicates(workflow_payload, inputs)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


def _validate_dynamic_submission(
    resolved_inputs: dict[str, dict[str, list[str]]],
) -> None:
    """Enforce the dynamic symbol contract after input resolution.

    Shared by submit and preview so both doors reject the same invalid dynamic
    requests: at least one ``Symbols`` value, none of them blank.
    """
    name = next(iter(resolved_inputs))
    symbols = list(resolved_inputs[name].get(INPUT_NODE_ID, []))
    if not symbols or any(not symbol.strip() for symbol in symbols):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "dynamic workflow requires at least one symbol and no blank "
                f"symbols; got {symbols!r}"
            ),
        )


def _extract_archived_outputs(
    outputs: dict[str, Any], expected_names: list[str], prefix: str
) -> dict[str, list[str]]:
    """Extract the archived outputs for the expected output set.

    Every expected output must be present and be a list of strings; a non-string
    element is rejected rather than coerced.
    """
    present: dict[str, list[str]] = {}
    for graph_outputs in outputs.values():
        if not isinstance(graph_outputs, dict):
            continue
        for name, values in graph_outputs.items():
            if name in expected_names:
                if name in present:
                    raise DriverProtocolError(
                        f"output {name!r} was returned by more than one graph; "
                        "a round's slices must merge into one batch"
                    )
                present[name] = values
    archived: dict[str, list[str]] = {}
    for name in expected_names:
        if name not in present:
            raise DriverProtocolError(f"round is missing expected output {name!r}")
        values = present[name]
        if not isinstance(values, list):
            raise DriverProtocolError(
                f"output {name!r} must be a list of strings (documented "
                f"archive representation), got {values!r}"
            )
        for value in values:
            if not isinstance(value, str):
                raise DriverProtocolError(
                    f"output {name!r} must be a list of strings (documented "
                    f"archive representation), got {value!r}"
                )
        archived[name[len(prefix) :]] = list(values)
    return archived


def _extract_leaf_outputs(
    outputs: dict[str, Any], expected_names: list[str]
) -> dict[str, list[str]]:
    """Extract the archived leaf outputs for the expected leaf set."""
    return _extract_archived_outputs(outputs, expected_names, "leaf_")


def _flatten_leaf_outputs(
    leaf_outputs: dict[str, list[str]],
) -> dict[str, list[Any]]:
    """Decode each archived leaf value (a JSON string) into nested JSON.

    The archived leaf representation is a list containing exactly one JSON
    string; decode it so the stored result carries the actual data as nested
    JSON rather than a re-encoded string. A value that is not valid JSON is
    kept verbatim.
    """
    flattened: dict[str, list[Any]] = {}
    for leaf_id, values in leaf_outputs.items():
        decoded: list[Any] = []
        for value in values:
            try:
                decoded.append(json.loads(value))
            except (TypeError, ValueError):
                decoded.append(value)
        flattened[leaf_id] = decoded
    return flattened


def _dispatch_workflow_to_graph_specs(
    *,
    workflow_format: str,
    workflow_payload: Any,
    batch_inputs: dict[str, list[str]],
    graph_name: str,
    graph_specs: dict[str, dict[str, Any]],
    idx: int,
    parser_scope: str | None = None,
    cleared_ids: Collection[str] = (),
) -> None:
    """Parse one workflow slice and merge it into ``graph_specs`` in place.

    Handles the three formats accepted by the submit/preview endpoints:

    * ``native`` — ``workflow_payload`` already contains a compiled Lumilake
      graph (optionally wrapped under a ``graph`` key); stored verbatim.
    * ``n8n`` — wrap into ``{"graphs": [...]}`` and delegate to
      :func:`parse_n8n_payload`.
    * ``yaml`` — the YAML document parsed by :func:`parse_yaml_payload`
      (Lumilake-native op-shape only; users with an n8n workflow should
      submit it via ``Workflow-Format: n8n``). The endpoint overrides the
      YAML's top-level ``name``/``inputs`` with the per-batch values so
      slicing produces unique graph ids just like the ``n8n`` branch does.

    ``parser_scope`` (optional) overrides the value fed to
    :func:`lumilake_server.parser.common.make_id`. The submit path uses
    this to keep DSL ids stable across slices of the same parent
    workflow, which the multi-batch data-profile path depends on.

    ``cleared_ids`` names the native ops a server-built graph such as a dynamic round's
    drops markers on, from the ids its own expansion returned. That key is set on
    exactly those ops; any other graph declaring it is refused, because a router's
    expansion is its only source.
    """
    if workflow_format == "n8n":
        payload = {
            "graphs": [
                {
                    "workflow": workflow_payload,
                    "inputs": batch_inputs,
                    "name": graph_name,
                    "scope": parser_scope or graph_name,
                }
            ]
        }
        try:
            parsed_graphs = parse_n8n_payload(payload)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        overlap = set(parsed_graphs).intersection(graph_specs)
        if overlap:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"duplicate graph names after parsing: {sorted(overlap)}",
            )
        graph_specs.update(parsed_graphs)
        return
    if workflow_format == "yaml":
        if not isinstance(workflow_payload, dict):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"YAML workflow at index {idx} must be a mapping at the top level"
                ),
            )
        # Override the YAML document's top-level ``name``/``inputs`` with the
        # endpoint-chosen batch values so slicing produces distinct graph ids.
        yaml_dict = dict(workflow_payload)
        yaml_dict["name"] = graph_name
        yaml_dict["inputs"] = batch_inputs
        try:
            parsed_graphs = parse_yaml_payload(yaml_dict)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        overlap = set(parsed_graphs).intersection(graph_specs)
        if overlap:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"duplicate graph names after parsing: {sorted(overlap)}",
            )
        graph_specs.update(parsed_graphs)
        return
    # native
    if not isinstance(workflow_payload, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"workflow payload at index {idx} must be an object",
        )
    graph_payload = _native_graph_ops(workflow_payload)
    for op_id, op in graph_payload.items():
        if not isinstance(op, dict) or CLEARS_KEY not in op:
            continue
        if op_id not in cleared_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"native op '{op_id}' of the graph at index {idx} declares"
                    f" '{CLEARS_KEY}', which a router's expansion sets and is not a"
                    " workflow field"
                ),
            )
    job_seed = _native_job_seed(workflow_payload)
    try:
        graph = rewrite_native_keys(graph_payload, job_seed=job_seed)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    graph_specs[graph_name] = {
        "graph": graph,
        "inputs": batch_inputs,
        "seed": job_seed,
    }


def _native_graph_ops(workflow_payload: dict[str, Any]) -> dict[str, Any]:
    """A native workflow's ops, without a bare graph's workflow-level ``seed``."""
    if "graph" in workflow_payload:
        return workflow_payload["graph"]
    return {op_id: op for op_id, op in workflow_payload.items() if op_id != "seed"}


def _native_job_seed(workflow_payload: dict[str, Any]) -> int:
    """A native payload's job seed."""
    try:
        return read_workflow_seed(workflow_payload, "workflow")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


def _submitted_job_seed(
    graph_specs: dict[str, dict[str, Any]], dynamic_spec: DynamicSpec | None
) -> int:
    """The job seed to record: the dynamic spec's, else the workflows'."""
    if dynamic_spec is not None:
        return dynamic_spec.seed
    seeds = {spec["seed"] for spec in graph_specs.values()}
    if len(seeds) > 1:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="one job carries workflows with different seeds; submit each seed as"
            " its own job",
        )
    return seeds.pop() if seeds else 0


def _workflow_flags(workflow_payload: Any, graph_name: str) -> RecordFlags:
    """The record-store flags a workflow sets at its top level, off unless set.

    The flags sit at the top level of a YAML document or beside ``graph`` in a
    native payload. Only a mapping carries flags; the parser reports any other
    payload."""
    if not isinstance(workflow_payload, dict):
        return RecordFlags()
    try:
        return RecordFlags.model_validate(workflow_payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"workflow '{graph_name}': {_format_validation_errors(exc)}",
        ) from exc


class JobSubmitPayload(BaseModel):
    job_id: str = Field(description="Job identifier.")
    status: JobStatus = Field(description=JOB_STATUS_DESCRIPTION)


class JobSubmitResponse(BaseModel):
    ok: bool = Field(description="Whether the request succeeded.")
    data: JobSubmitPayload = Field(description="Job submission payload.")


class JobStatusPayload(BaseModel):
    job_id: str = Field(description="Job identifier.")
    status: JobStatus = Field(description=JOB_STATUS_DESCRIPTION)
    submitted_at: dt.datetime = Field(description="Submission timestamp.")
    started_at: dt.datetime | None = Field(default=None, description="Start timestamp.")
    finished_at: dt.datetime | None = Field(
        default=None, description="Finish timestamp."
    )
    optimization_seconds: float | None = Field(
        default=None,
        description="Accumulated optimizer scheduling time in seconds.",
    )
    selection_seconds: float | None = Field(
        default=None,
        description=(
            "Accumulated job-manager batch-selection time in seconds, excluding"
            " the substep reported in clustering_seconds."
        ),
    )
    clustering_seconds: float | None = Field(
        default=None,
        description=(
            "Accumulated time in seconds spent in the policy's batch selection"
            " when no candidate is starved, and in the starvation path's"
            " affinity clustering when one is, attributed to this request as"
            " its share of the batches it participated in."
        ),
    )
    error: str | None = Field(
        default=None,
        description="Error message, if any.",
    )
    parent_job_id: str | None = Field(
        default=None,
        description=(
            "Job id of the parent dynamic run this job is one round of, if any."
        ),
    )
    child_job_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Job ids of the rounds this dynamic run has created so far, in order."
        ),
    )
    workflow_dispatches: list[WorkflowDispatch] = Field(
        default_factory=list,
        description=(
            "Raw per-workflow scheduler dispatch rows, one per actual dispatch."
        ),
    )
    reuse_decisions: list[OpDecision] = Field(
        default_factory=list,
        description=(
            "One hit-or-miss decision per op when the job asked to reuse the record"
            " store, each with the first reason a miss ran and one row per record"
            " naming that record's own decision; empty otherwise."
        ),
    )


class JobStatusResponse(BaseModel):
    ok: bool = Field(description="Whether the request succeeded.")
    data: JobStatusPayload = Field(description="Job status payload.")


class JobListItem(BaseModel):
    job_id: str
    status: JobStatus = Field(description=JOB_STATUS_DESCRIPTION)
    submitted_at: dt.datetime
    started_at: dt.datetime | None = None
    finished_at: dt.datetime | None = None
    optimization_seconds: float | None = None
    selection_seconds: float | None = None
    clustering_seconds: float | None = None
    error: str | None = None


class JobListPayload(BaseModel):
    items: list[JobListItem]
    page: int
    page_size: int
    total: int
    total_pages: int


class JobListResponse(BaseModel):
    ok: bool
    data: JobListPayload


class JobProgressPayload(BaseModel):
    job_id: str = Field(description="Job identifier.")
    progress: JobProgress = Field(description="Progress payload.")


class JobProgressResponse(BaseModel):
    ok: bool = Field(description="Whether the request succeeded.")
    data: JobProgressPayload = Field(description="Progress payload.")


class JobResultPayload(BaseModel):
    job_id: str = Field(description="Job identifier.")
    result: LumilakeResponse = Field(description="Result payload.")


class JobResultResponse(BaseModel):
    ok: bool = Field(description="Whether the request succeeded.")
    data: JobResultPayload = Field(description="Result payload.")


class JobCancelPayload(BaseModel):
    job_id: str = Field(description="Job identifier.")
    status: JobStatus = Field(description=JOB_STATUS_DESCRIPTION)


class JobCancelResponse(BaseModel):
    ok: bool = Field(description="Whether the request succeeded.")
    data: JobCancelPayload = Field(description="Job cancellation payload.")


class JobInputsPayload(BaseModel):
    job_id: str = Field(description="Job identifier.")
    inputs: dict[str, dict[str, list[str]]] = Field(description="Inputs payload.")


class JobInputsResponse(BaseModel):
    ok: bool = Field(description="Whether the request succeeded.")
    data: JobInputsPayload = Field(description="Inputs payload.")


class EmptyInputsErrorDetail(BaseModel):
    message: str
    parsed_input_names: list[str]


class JobAlreadyFinishedDetail(BaseModel):
    message: str
    status: str
    job_id: str


def _format_validation_errors(exc: ValidationError) -> str:
    """Collapse Pydantic validation errors into a readable message."""
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"])
        parts.append(f"{loc}: {err['msg']}" if loc else err["msg"])
    return "; ".join(parts)


def _validate_optimizer_type(optimizer_type: str) -> None:
    """Raise HTTPException 422 if *optimizer_type* is unknown at submission time."""
    if optimizer_type.lower() in OPTIMIZER_TYPES:
        return
    for provider in OPTIMIZER_PROVIDERS:
        if optimizer_type.lower() in {t.lower() for t in provider.list_optimizers()}:
            return
    provider_types: list[str] = []
    for p in OPTIMIZER_PROVIDERS:
        provider_types.extend(p.list_optimizers())
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=(
            f"Unknown optimizer type '{optimizer_type}'. "
            f"Local: {sorted(OPTIMIZER_TYPES)}. "
            f"Provider-advertised: {sorted(set(provider_types))}."
        ),
    )


_IO_LOCATION_TYPES = {"db", "s3"}


def _validate_inputs_shape(data: Any) -> None:
    """Validate raw inputs before Pydantic union parsing to give clear errors."""
    if not isinstance(data, dict):
        return
    inputs = data.get("inputs")
    if inputs is None or not isinstance(inputs, dict):
        return
    for key, value in inputs.items():
        if isinstance(value, str):
            raise ValueError(
                f"inputs['{key}']: expected a list of strings, got a plain string. "
                f'Wrap it as ["{value}"]'
            )
        if isinstance(value, (int, float, bool)):
            raise ValueError(
                f"inputs['{key}']: expected a list of strings, got"
                f" {type(value).__name__}"
            )
        if isinstance(value, dict):
            if value.get("type") not in _IO_LOCATION_TYPES:
                raise ValueError(
                    f"inputs['{key}']: expected a list of strings or an IO location "
                    f'({{"type": "db"|"s3", ...}}), got a dict with keys '
                    f"{sorted(value.keys())}"
                )
        elif isinstance(value, list):
            if not value:
                raise ValueError(
                    f"inputs['{key}']: expected a non-empty list of strings, got []"
                )
            for idx, item in enumerate(value):
                if not isinstance(item, str):
                    raise ValueError(
                        f"inputs['{key}'][{idx}]: expected a string, "
                        f"got {type(item).__name__} ({item!r})"
                    )


class JobSubmitItem(BaseModel):
    workflow: str = Field(
        description=(
            "Workflow JSON string. For native submissions, this should be the "
            "serialized graph only (json.dumps of graph)."
        )
    )
    inputs: dict[str, list[str] | IOLocation] = Field(
        description="Input mapping from input name to list of strings or location."
    )
    output_location: IOLocation = Field(description="Output location.")
    input_batch_size: int | None = Field(
        default=None,
        description=(
            "Optional batch size for slicing list inputs. "
            "When omitted, list inputs are sliced with batch size 1."
        ),
    )
    name: str | None = Field(default=None, description="Optional workflow name.")

    @model_validator(mode="before")
    @classmethod
    def _check_inputs_shape(cls, data: Any) -> Any:
        _validate_inputs_shape(data)
        return data

    @model_validator(mode="after")
    def _validate_inputs(self) -> Self:
        if not self.inputs:
            raise ValueError("inputs is required")
        return self


LUMID_JOB_BIND_SCOPE = "lumid-job:bind"


class LumidJobBinding(BaseModel):
    """Binds a submission to a lum.id/data job. Its data steps then read with a
    token scoped to that job's declared sources (revoked when it ends) instead
    of the server's LUMID_DATA_TOKEN."""

    model_config = ConfigDict(extra="forbid")

    job_id: uuid.UUID = Field(description="lum.id/data job id.")


class LumidJobTokenRequest(BaseModel):
    """A token request on behalf of the submitting user."""

    for_sub: str = Field(min_length=1)


class LumidJobTokenResponse(BaseModel):
    """The jobs API's answer to a token request."""

    token: str = Field(min_length=1)


async def _lumid_job_credential(
    binding: LumidJobBinding, for_sub: str
) -> DataCredential:
    """Fetch a job-scoped data token for ``for_sub``, the job's owner."""
    if not envs.LUMID_JOBS_URL or not envs.LUMID_JOBS_RUNTIME_KEY:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="lumid_job requires LUMID_JOBS_URL (or LUMID_DATA_URL) and"
            " LUMID_JOBS_RUNTIME_KEY on this server",
        )
    url = f"{envs.LUMID_JOBS_URL.rstrip('/')}/jobs/v1/jobs/{binding.job_id}/token"
    try:
        async with httpx.AsyncClient(timeout=envs.LUMID_DATA_TIMEOUT_SECONDS) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {envs.LUMID_JOBS_RUNTIME_KEY}"},
                json=LumidJobTokenRequest(for_sub=for_sub).model_dump(),
            )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"lum.id/data jobs API unreachable: {type(exc).__name__}",
        ) from exc
    if resp.status_code == 403:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"lum.id/data refused a token for job {binding.job_id} to this"
            " caller (HTTP 403)",
        )
    if resp.status_code != 200:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"lum.id/data refused a token for job {binding.job_id} (HTTP"
            f" {resp.status_code})",
        )
    try:
        body = LumidJobTokenResponse.model_validate_json(resp.content)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="lum.id/data returned no job token",
        ) from exc
    data_url = envs.LUMID_DATA_WORKER_URL or envs.LUMID_DATA_URL
    return DataCredential(url=data_url.rstrip("/"), token=body.token)


class JobSubmitRequest(BaseModel):
    data: list[JobSubmitItem] = Field(description="Workflow submission entries.")
    lumid_job: LumidJobBinding | None = Field(
        default=None,
        description="Run this submission as a lum.id/data job (see LumidJobBinding).",
    )
    priority: Priority = Field(
        default=Priority.MEDIUM,
        description="Job scheduling priority: `low`, `medium`, or `high`.",
    )
    optimizer: str | None = Field(
        default=None,
        description=(
            "Select the optimizer for this job. Must be a name in"
            " ``OPTIMIZER_TYPES`` or advertised by a loaded"
            " ``OptimizerProvider`` (see GET /api/v1/optimizer). If omitted,"
            " ``LUMILAKE_DEFAULT_OPTIMIZER`` is used."
        ),
    )
    hardware: HardwareRequirements | None = Field(
        default=None,
        description=(
            "Per-job hardware overrides for the FlowMesh task spec. Unset"
            " fields fall back to ``HARDWARE_*`` env defaults. Jobs with"
            " different per-job override tuples land in distinct FlowMesh"
            " dispatches; the partition key uses the raw override, not the"
            " env-resolved value."
        ),
    )


class JobPreviewItem(BaseModel):
    """Preview entry accepting the same fields as ``JobSubmitItem``, so one
    payload works against both ``/jobs`` and ``/jobs/preview``.
    ``output_location`` is accepted but ignored during preview."""

    workflow: str = Field(
        description=(
            "Workflow JSON string. For native submissions, this should be the "
            "serialized graph only (json.dumps of graph)."
        )
    )
    inputs: dict[str, list[str] | IOLocation] = Field(
        description="Input mapping from input name to list of strings or location."
    )
    output_location: IOLocation | None = Field(
        default=None,
        description=(
            "Output location (accepted for payload compatibility, ignored during"
            " preview)."
        ),
    )
    input_batch_size: int | None = Field(
        default=None,
        description=(
            "Optional batch size for slicing list inputs. "
            "When omitted, list inputs are sliced with batch size 1."
        ),
    )
    name: str | None = Field(default=None, description="Optional workflow name.")

    @model_validator(mode="before")
    @classmethod
    def _check_inputs_shape(cls, data: Any) -> Any:
        _validate_inputs_shape(data)
        return data

    @model_validator(mode="after")
    def _validate_inputs(self) -> Self:
        if not self.inputs:
            raise ValueError("inputs is required")
        return self


class JobPreviewRequest(BaseModel):
    """Preview request accepting the same fields as ``JobSubmitRequest``, so
    one payload works against both ``/jobs`` and ``/jobs/preview``.
    ``priority`` and ``lumid_job`` are accepted but ignored during preview."""

    data: list[JobPreviewItem] = Field(description="Workflow preview entries.")
    priority: Priority = Field(
        default=Priority.MEDIUM,
        description="Accepted for payload compatibility; ignored during preview.",
    )
    optimizer: str | None = Field(
        default=None,
        description=(
            "Select the optimizer for this preview. Must be a name in"
            " ``OPTIMIZER_TYPES`` or advertised by a loaded"
            " ``OptimizerProvider`` (see GET /api/v1/optimizer). If omitted,"
            " ``LUMILAKE_DEFAULT_OPTIMIZER`` is used."
        ),
    )
    hardware: HardwareRequirements | None = Field(
        default=None,
        description=(
            "Hardware overrides applied during schedule preview. Accepts the"
            " same value as ``JobSubmitRequest.hardware`` so one payload works"
            " against both ``/jobs`` and ``/jobs/preview``."
        ),
    )
    lumid_job: LumidJobBinding | None = Field(
        default=None,
        description=(
            "Accepted for payload compatibility; ignored during preview, which reads"
            " with the server's data token."
        ),
    )


class JobPreviewPayload(BaseModel):
    request_id: str = Field(description="Preview request identifier.")
    selected_workers: list[str] = Field(
        description="Workers selected for schedule generation."
    )
    worker_assignment: dict[str, list[str]] = Field(
        description="Generated schedule mapping of worker to node execution order."
    )
    runtime_graph_node_counts: dict[str, int] = Field(
        description="Per-graph runtime node counts before merge optimization."
    )
    merged_runtime_node_count: int = Field(
        description="Merged runtime node count used by optimizer."
    )
    selection_seconds: float = Field(
        description=(
            "Wall-clock seconds spent inside the transient job manager's"
            " batch-selection path (excluding the substep reported in"
            " clustering_seconds)."
        ),
    )
    clustering_seconds: float = Field(
        description=(
            "Wall-clock seconds spent in the policy's batch selection when no"
            " candidate is starved, and in the starvation path's affinity"
            " clustering when one is, during the transient batch selection."
        ),
    )
    optimization_seconds: float = Field(
        description="Wall-clock seconds spent in optimizer.generate_schedule.",
    )


class JobPreviewResponse(BaseModel):
    ok: bool = Field(description="Whether the request succeeded.")
    data: JobPreviewPayload = Field(description="Preview schedule payload.")


jobs: dict[str, JobRecord] = {}
jobs_lock = asyncio.Lock()

router = APIRouter(tags=["Jobs"])
_job_storage: JobStorage = get_job_storage()

logger = init_child_logger("JobRoutes")

_DATA_URL_RE = re.compile(r"^data:(image/[^;]+);base64,(.+)$", re.DOTALL)
_ARTIFACT_PATH_TOKEN = "/artifacts/"


def _safe_tar_name(task_id: str) -> str:
    """Return a collision-free, filesystem-safe tar member name for a task log file.

    Uses URL-quoting on the original task_id so distinct IDs always produce
    distinct member names (``a/b`` → ``a%2Fb`` ≠ ``a_b``; `` abc `` → ``%20abc%20``
    ≠ ``abc``). Rejects empty / ``.`` / ``..`` since those resolve to parent or
    current directory regardless of quoting.
    """
    if task_id == "" or task_id == "." or task_id == "..":
        raise ValueError(f"task_id {task_id!r} produces an unsafe tar member name")
    safe = urlquote(task_id, safe="-_.")
    return f"{safe}-logs.jsonl"


_IMAGE_EXT = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
}


_OPENAPI_HARDWARE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "nullable": True,
    "default": None,
    "description": (
        "Per-job hardware overrides. Unset fields fall back to the"
        " server's ``HARDWARE_*`` env defaults. GPU constraints"
        " (``gpu`` / ``gpu_memory``) only apply to GPU-capable workers;"
        " CPU workers are filtered by ``cpu`` / ``memory`` only, so a"
        " mixed CPU+GPU graph that sets ``gpu=1`` still picks up CPU"
        " workers for its CPU ops. ``gpu=0`` against a workflow that"
        " contains a GPU op is rejected with HTTP 422 by the API before"
        " scheduling (both submit and preview)."
        " Jobs whose constraints no worker satisfies stay queued until"
        " a matching worker appears."
    ),
    "properties": {
        "cpu": {
            "type": "integer",
            "nullable": True,
            "default": None,
            "exclusiveMinimum": 0,
            "maximum": 1024,
            "description": "CPU cores per worker.",
        },
        "memory": {
            "type": "string",
            "nullable": True,
            "default": None,
            "pattern": r"^[1-9]\d{0,3}(Ki|Mi|Gi|Ti)$",
            "maxLength": 6,
            "description": "RAM per worker (e.g. ``16Gi``).",
        },
        "gpu": {
            "type": "integer",
            "nullable": True,
            "default": None,
            "minimum": 0,
            "maximum": 8,
            "description": "GPU count per worker. ``0`` = no GPU.",
        },
        "gpu_memory": {
            "type": "string",
            "nullable": True,
            "default": None,
            "pattern": r"^[1-9]\d{0,3}(Ki|Mi|Gi|Ti)$",
            "maxLength": 6,
            "description": "GPU memory per worker (e.g. ``24Gi``).",
        },
    },
    "additionalProperties": False,
}


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def _validate_runtime_graphs(
    server: LumilakeServer, graphs: dict[str, CompiledGraph]
) -> dict[str, RuntimeGraph]:
    """Reject compiled graphs that cannot be transformed into runtime graphs,
    and return the runtime graphs it builds."""
    builder = server._runtime_builder
    runtime_graphs: dict[str, RuntimeGraph] = {}
    for name, compiled in graphs.items():
        try:
            runtime_graphs[name] = builder.build(compiled, node_prefix=name)
        except (ValueError, KeyError, AssertionError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Workflow is not runnable: {exc}",
            ) from exc
    return runtime_graphs


def _validate_row_count_slice_span(
    runtime_graphs: dict[str, RuntimeGraph],
    workflow_slices: dict[str, list[WorkflowSliceMeta]],
) -> None:
    """Reject at submit a row-count-derived output that would span several slices."""
    for graph_name, graph in runtime_graphs.items():
        list_lambda_dependent = graph.list_lambda_cardinality_nodes()
        own_row_count = graph.own_row_count_nodes()
        join_row_count = graph.join_row_count_nodes()
        if not list_lambda_dependent and not own_row_count:
            continue
        slices = workflow_slices.get(graph_name, [])
        if len(slices) <= 1:
            continue
        for node_id, output_name in graph.output_node_map.items():
            if node_id in list_lambda_dependent:
                produced = (
                    "by a list, expand or reduce Lambda, which yields one whole-list"
                    " result per run"
                )
            elif node_id in join_row_count:
                produced = (
                    "by or below an inner, full or many_to_many join, whose own keys"
                    " set its rows"
                )
            elif node_id in own_row_count:
                produced = (
                    "below a list, expand or reduce Lambda whose fan-out sets its"
                    " row count"
                )
            else:
                continue
            if _reads_a_sample_fan_out(graph, node_id, list_lambda_dependent):
                produced = (
                    "by the per-sample fan-out the parser generates for a keyed chat"
                    " op whose config.n is greater than one, which emits one item per"
                    " (row, sample) over the whole input set"
                )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Workflow '{slices[0].public_graph_name}' output '{output_name}' "
                    f"is produced {produced}, so it cannot be split across "
                    f"{len(slices)} slice(s). Submit one input value per job, or a "
                    "larger input_batch_size so the whole input set runs in one slice."
                ),
            )


def _reads_a_sample_fan_out(
    graph: RuntimeGraph, node_id: str, whole_result: set[str]
) -> bool:
    """Whether the whole-result node behind ``node_id`` is the per-sample fan-out."""
    seen: set[str] = set()
    pending = [node_id]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        node = graph.nodes.get(current)
        if node is None:
            continue
        if node.task_type == PYTHON_TASK_TYPE and isinstance(
            node.data_spec, PythonData
        ):
            if node.data_spec.mode in python_step.WHOLE_RESULT_MODES:
                return node.data_spec.mode == "expand" and (
                    node.data_spec.fn_name == SAMPLE_FN_NAME
                )
        pending.extend(dep for dep in node.dependencies if dep in whole_result)
    return False


def _validate_output_row_counts(
    compiled_graphs: dict[str, CompiledGraph],
    workflow_slices: dict[str, WorkflowSliceMeta],
    runtime_graphs: dict[str, RuntimeGraph],
) -> None:
    """Reject at submit a declared output whose row count follows a column
    shorter than its slice's, which the step-5 remap would refuse after the run."""
    for graph_name, compiled in compiled_graphs.items():
        slice_meta = workflow_slices.get(graph_name)
        runtime_graph = runtime_graphs.get(graph_name)
        if slice_meta is None or runtime_graph is None:
            continue
        whole_run = runtime_graph.list_lambda_cardinality_nodes() | (
            runtime_graph.own_row_count_nodes()
        )
        whole_outputs = {
            output_name
            for node_id, output_name in runtime_graph.output_node_map.items()
            if node_id in whole_run
        }
        graph = compiled.graph
        graph_dict = graph.as_dict()
        for name, output in graph.output_ops.items():
            if name in whole_outputs:
                continue
            row_count = output_row_count(output.op, compiled.inputs, graph_dict)
            if row_count is not None and row_count < slice_meta.slice_length:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=(
                        f"Workflow '{slice_meta.public_graph_name}' output '{name}' "
                        f"carries {row_count} row(s) but the slice has "
                        f"{slice_meta.slice_length} rows; an output shorter than the "
                        "widest input must be returned whole (a `list` Lambda or an "
                        "`inner`/`full` join) or read a full-length column."
                    ),
                )


_GPU_ZERO_CONFLICT = (
    "hardware.gpu=0 conflicts with workflow: this graph contains ops that require a GPU"
    " worker (vLLM / transformers / diffusers / text-to-image, or a python step that"
    " asks for GPUs). Drop --gpu 0 or remove the GPU op."
)


def _any_graph_requires_gpu(
    server: LumilakeServer, graphs: dict[str, CompiledGraph]
) -> bool:
    """True when any runtime op across ``graphs`` needs a GPU worker.

    ``backend`` / ``task_type`` only exist on ``RuntimeOp``s built by
    ``RuntimeGraphBuilder.build``; the guard builds runtime graphs from the
    compiled DSL graphs before classifying so it shares the dispatcher's rule.
    """
    for name, compiled in graphs.items():
        runtime_graph = server._runtime_builder.build(compiled, node_prefix=name)
        for op in runtime_graph.nodes.values():
            if LumilakeServer._requires_gpu(op):
                return True
    return False


def _release_output_locations(_record: JobRecord) -> None:
    return


async def mark_running_jobs_failed(reason: str = "server shutdown") -> None:
    async with jobs_lock:
        active = [
            record
            for record in jobs.values()
            if record.status in {"pending", "running"}
        ]
        if not active:
            return
        for record in active:
            record.status = "failed"
            if not record.error:
                record.error = reason
            record.finished_at = _now()
    for record in active:
        await asyncio.to_thread(_job_storage.save, record)
        _release_output_locations(record)
    logger.warning("Marked %d jobs failed due to shutdown", len(active))


_ACTIVE_STATUSES = frozenset({"pending", "running"})


async def recover_in_flight_jobs(
    reason: str = "server restart during execution",
    submitted_before: dt.datetime | None = None,
) -> int:
    """Mark storage-side ``pending``/``running`` jobs as failed; the
    dispatch token they need only lives in process memory.

    The candidate list comes from the jobs index, which can lag the per-job
    record (a record write that lands while its index update does not). A job
    whose own record is already terminal is left as it is and its index entry
    re-saved, so a completed job is never reported failed. With
    ``submitted_before`` set, jobs submitted at or after that instant are
    skipped: they belong to this process even if not yet in memory. A job whose
    record cannot be read or written is retried by raising after the pass, so
    the caller's background retry runs again.
    """
    affected = 0
    repaired = 0
    unreachable: list[str] = []
    summaries = await asyncio.to_thread(
        lambda: list(_job_storage.iter_summaries(set(_ACTIVE_STATUSES)))
    )
    for summary in summaries:
        async with jobs_lock:
            if summary.job_id in jobs:
                continue
        try:
            loaded = await asyncio.to_thread(_job_storage.load, summary.job_id)
        except Exception:
            logger.exception(
                "Failed to load job %s during startup recovery", summary.job_id
            )
            unreachable.append(summary.job_id)
            continue
        if loaded is None:
            continue
        try:
            record = _record_from_payload(loaded)
        except (KeyError, ValueError, TypeError):
            logger.exception(
                "Failed to reconstruct job %s during startup recovery",
                summary.job_id,
            )
            continue
        submitted = dt.datetime.fromisoformat(record.submitted_at)
        if submitted_before is not None and submitted >= submitted_before:
            continue
        if record.status not in _ACTIVE_STATUSES:
            try:
                await asyncio.to_thread(_job_storage.save, record)
            except Exception:
                logger.exception(
                    "Failed to repair the index entry of job %s", record.job_id
                )
                unreachable.append(summary.job_id)
                continue
            repaired += 1
            continue
        record.status = "failed"
        if not record.error:
            record.error = reason
        record.finished_at = _now()
        try:
            await asyncio.to_thread(_job_storage.save, record)
        except Exception:
            logger.exception(
                "Failed to persist failed-status for job %s during startup recovery",
                summary.job_id,
            )
            unreachable.append(summary.job_id)
            continue
        _release_output_locations(record)
        affected += 1
    if repaired:
        logger.warning(
            "Repaired %d stale jobs-index entries whose record was already terminal",
            repaired,
        )
    if affected:
        logger.warning(
            "Recovered %d in-flight job(s) as failed (reason=%r)", affected, reason
        )
    if unreachable:
        raise RuntimeError(
            f"Startup recovery could not read or write {len(unreachable)} job(s):"
            f" {', '.join(unreachable)}"
        )
    return affected


async def recover_in_flight_jobs_until_done(
    submitted_before: dt.datetime,
    attempts: int = 10,
    first_delay_s: float = 5.0,
    max_delay_s: float = 300.0,
) -> bool:
    """Run :func:`recover_in_flight_jobs`, retrying with backoff while storage
    is unreachable. Returns whether a pass completed."""
    delay = first_delay_s
    for attempt in range(1, attempts + 1):
        try:
            await recover_in_flight_jobs(submitted_before=submitted_before)
            return True
        except Exception:
            if attempt == attempts:
                logger.warning(
                    "In-flight job recovery failed %d times; giving up. Jobs stuck "
                    "in pending/running will remain stuck until cleared manually.",
                    attempts,
                    exc_info=True,
                )
                return False
            logger.warning(
                "In-flight job recovery failed (attempt %d/%d); retrying in %.0fs",
                attempt,
                attempts,
                delay,
                exc_info=True,
            )
            await asyncio.sleep(delay)
            delay = min(delay * 2, max_delay_s)
    return False


def _record_from_payload(loaded: dict[str, Any]) -> JobRecord:
    """Rebuild a record from storage, treating a record already terminal as
    usage-finalized since its stored usage is the whole story."""
    finalized = loaded["status"] in TERMINAL_JOB_STATUSES
    return JobRecord(**{"terminal_usage_finalized": finalized, **loaded})


async def _load_job_record(job_id: str) -> JobRecord | None:
    record: JobRecord | None
    async with jobs_lock:
        record = jobs.get(job_id)
    if record is None:
        try:
            loaded = await asyncio.to_thread(_job_storage.load, job_id)
        except KeyError:
            loaded = None
        if loaded:
            try:
                record = _record_from_payload(loaded)
            except ValueError:
                record = None
            async with jobs_lock:
                if record is not None:
                    jobs[job_id] = record
    return record


async def _load_authorized_job_record(
    job_id: str,
    principal: PrincipalContext,
    action: ResourceAction,
    hook_logger: Logger,
) -> JobRecord:
    record = await _load_job_record(job_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="job not found"
        )
    await require_permission(principal, ResourceKind.JOB, job_id, action, hook_logger)
    return record


def _usage_row(record: JobRecord, principal: PrincipalContext) -> UsageRow:
    return {
        "org_id": record.org_id,
        "principal_id": principal.principal_id,
        "job_id": record.job_id,
        "status": record.status,
        "submitted_at": record.submitted_at,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "optimization_seconds": record.optimization_seconds,
        "trace_ids": list(record.trace_ids),
        "emitted_at": dt.datetime.now(dt.UTC),
    }


def _store_artifacts(job_id: str, payload: Any) -> Any:
    if isinstance(payload, dict):
        updated: dict[str, Any] = {}
        for key, value in payload.items():
            updated[key] = _store_artifacts(job_id, value)
        if "image_base64" in payload and isinstance(payload["image_base64"], str):
            encoded = payload["image_base64"]
            mime = payload.get("mime_type", "image/png")
            try:
                data = base64.b64decode(encoded)
            except (binascii.Error, ValueError):
                return updated
            ext = _IMAGE_EXT.get(mime, "bin")
            filename = f"{unique_id()}.{ext}"
            uri = _job_storage.save_artifact(job_id, filename, data, mime)
            updated["image_uri"] = uri
            updated.pop("image_base64", None)
        return updated
    if isinstance(payload, list):
        return [_store_artifacts(job_id, item) for item in payload]
    if isinstance(payload, str):
        match = _DATA_URL_RE.match(payload)
        if match:
            mime, encoded = match.groups()
            try:
                data = base64.b64decode(encoded)
            except (binascii.Error, ValueError):
                return payload
            ext = _IMAGE_EXT.get(mime, "bin")
            filename = f"{unique_id()}.{ext}"
            return _job_storage.save_artifact(job_id, filename, data, mime)
    return payload


def _artifact_name_from_uri(value: str) -> str | None:
    if _ARTIFACT_PATH_TOKEN not in value:
        return None
    parsed = urlparse(value)
    path = parsed.path or ""
    idx = path.rfind(_ARTIFACT_PATH_TOKEN)
    if idx < 0:
        return None
    name = path[idx + len(_ARTIFACT_PATH_TOKEN) :]
    if not name:
        return None
    name = name.split("/")[-1]
    return name or None


def _collect_artifact_uris(payload: Any) -> set[str]:
    uris: set[str] = set()
    if isinstance(payload, dict):
        for value in payload.values():
            uris.update(_collect_artifact_uris(value))
        return uris
    if isinstance(payload, list):
        for item in payload:
            uris.update(_collect_artifact_uris(item))
        return uris
    if isinstance(payload, str):
        # Per-row artifact output is a JSON-encoded ref, not a bare uri;
        # decode and recurse so the nested `output` uri is registered.
        try:
            decoded = json.loads(payload)
        except (json.JSONDecodeError, TypeError):
            decoded = None
        if isinstance(decoded, dict | list):
            uris.update(_collect_artifact_uris(decoded))
        elif _artifact_name_from_uri(payload):
            uris.add(payload)
    return uris


def _normalize_artifact_path(path: str) -> str:
    cleaned = path.strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="artifact path is required",
        )
    return cleaned


def _summarize_error_info(error_info: list[dict[str, Any]] | None) -> str | None:
    if not error_info:
        return None
    for entry in error_info:
        if not isinstance(entry, dict):
            continue
        batch_error = entry.get("batch_error")
        if isinstance(batch_error, str) and batch_error.strip():
            return batch_error.strip()
    first = error_info[0]
    if isinstance(first, dict):
        for key in ("error", "message", "detail"):
            value = first.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return json.dumps(first, sort_keys=True, default=str)
    if isinstance(first, str):
        return first
    return str(first)


def _location_to_literal(location: IOLocation) -> str:
    if isinstance(location, DBLocation):
        table = location.table.strip()
        if "." not in table:
            table = f"public.{table}"
        return f"db://{table}.{location.column.strip()}"
    return location.prefix.strip()


def _resolve_input_location(location: IOLocation) -> IOLocation:
    if isinstance(location, S3Location):
        return location.model_copy(
            update={"prefix": normalize_s3_literal(location.prefix)}
        )
    return location


def _resolve_output_location(location: IOLocation) -> IOLocation:
    if isinstance(location, S3Location):
        return location.model_copy(
            update={"prefix": normalize_s3_literal(location.prefix)}
        )
    return location


async def _require_location_permission(
    location: IOLocation,
    action: ResourceAction,
    principal: PrincipalContext,
    hook_logger: Logger,
) -> None:
    if isinstance(location, DBLocation):
        await require_permission(
            principal,
            ResourceKind.TABLE,
            location.table,
            action,
            hook_logger,
        )
        return
    await require_permission(
        principal,
        ResourceKind.OBJECT_PREFIX,
        location.prefix,
        action,
        hook_logger,
    )


def _coerce_output_values(graph_outputs: Any) -> list[str]:
    """Flatten ``{output_name: [values]}`` to a single string list.

    Picks the first output key's values when multiple are present; returns
    ``[]`` for malformed payloads.
    """
    if not isinstance(graph_outputs, dict):
        return []
    first: list[Any] | None = None
    for value in graph_outputs.values():
        if isinstance(value, list):
            first = value
            break
    if first is None:
        return []
    return [str(item) for item in first]


def _write_output_value_set(
    key_prefix: str,
    is_folder: bool,
    values: list[str],
) -> None:
    """Write ``values`` to blobs under ``key_prefix``.

    ``is_folder=True`` writes one ``item-000001.txt`` per value under the
    prefix; ``False`` concatenates values into a single blob at the key.
    """
    if is_folder:
        for idx, value in enumerate(values, start=1):
            blob_key = f"{key_prefix.rstrip('/')}/item-{idx:06d}.txt"
            data = str(value).encode("utf-8")
            put_blob(blob_key, data, "text/plain")
        return
    payload = "\n".join(values).encode("utf-8")
    put_blob(key_prefix, payload, "text/plain")


async def _dump_output_locations(
    *,
    output_locations: dict[str, IOLocation],
    response_outputs: dict[str, Any],
) -> None:
    """Write each graph's output to its declared location.

    Runs from the job-finalize task; a write failure is logged and the job
    still records as completed (best-effort dump semantics).
    """
    for graph_name, location in output_locations.items():
        graph_outputs = response_outputs.get(graph_name)
        values = _coerce_output_values(graph_outputs)
        if not values:
            continue
        assert isinstance(location, S3Location)
        normalized = normalize_s3_literal(location.prefix)
        key_prefix = _data_blob_prefix(normalized)
        is_folder = normalized.endswith("/")
        await asyncio.to_thread(
            _write_output_value_set,
            key_prefix,
            is_folder,
            values,
        )


def _parse_table_ref(table_ref: str) -> tuple[str, str]:
    """``schema.table`` or bare ``table`` -> ``(schema, table)`` tuple."""
    parts = table_ref.strip().split(".", 1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return "public", parts[0].strip()


async def _validate_db_location_live(location: DBLocation) -> DBLocation:
    """Validate that the referenced table/column actually exists via the catalog."""
    schema, table = _parse_table_ref(location.table)
    column = location.column.strip()
    if not column:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="column is required",
        )
    try:
        found = await acatalog_column_exists(schema, table, column)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    if not found:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"column {column} not found on {schema}.{table} (compute DB)",
        )
    return DBLocation(type="db", table=f"{schema}.{table}", column=column)


def _data_blob_prefix(logical: str) -> str:
    """Resolve a logical path to a blob key under ``S3_DATA_PREFIX``."""
    if not envs.S3_DATA_PREFIX:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="S3_DATA_PREFIX is not configured",
        )
    base = envs.S3_DATA_PREFIX.strip("/")
    rel = logical.lstrip("/")
    if base:
        return f"{base}/{rel}" if rel else base
    return rel


async def _validate_s3_location_live(
    location: S3Location, *, must_exist: bool
) -> S3Location:
    normalized = normalize_s3_literal(location.prefix)
    if not must_exist:
        return location.model_copy(update={"prefix": normalized})
    blob_prefix = _data_blob_prefix(normalized)
    keys = await alist_blob_keys(prefix=blob_prefix, recursive=False)
    if not keys:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"s3 prefix {normalized} missing on compute S3",
        )
    return location.model_copy(update={"prefix": normalized})


async def _validate_location(
    *,
    location: IOLocation,
    must_exist_for_s3: bool,
) -> IOLocation:
    """Validate a DBLocation or S3Location against the compute cluster."""
    if isinstance(location, DBLocation):
        return await _validate_db_location_live(location)
    assert isinstance(location, S3Location)
    return await _validate_s3_location_live(
        location,
        must_exist=must_exist_for_s3,
    )


async def _resolve_s3_input_values(
    *,
    input_name: str,
    location: S3Location,
) -> list[str]:
    """Expand an S3 prefix to ``s3://bucket/key`` URLs via lumid-data-app."""
    literal = location.prefix.strip()
    if not literal:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"s3 input {input_name!r} prefix is required",
        )
    normalized = normalize_s3_literal(literal)
    blob_prefix = _data_blob_prefix(normalized)
    keys = await alist_blob_keys(prefix=blob_prefix, recursive=True)
    if not keys:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"s3 resolve returned no files for input {input_name!r}",
        )
    bucket, _ = split_bucket_prefix(blob_prefix)
    bucket_segment = f"{bucket}/"
    return [
        f"s3://{bucket}/"
        f"{key[len(bucket_segment):] if key.startswith(bucket_segment) else key}"
        for key in keys
    ]


async def _resolve_input_values(
    *,
    input_name: str,
    raw: list[str] | IOLocation,
    principal: PrincipalContext,
    hook_logger: Logger,
) -> list[str]:
    values = await _resolve_input_values_raw(
        input_name=input_name,
        raw=raw,
        principal=principal,
        hook_logger=hook_logger,
    )
    if not values:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=EmptyInputsErrorDetail(
                message=f"input {input_name!r} resolved to an empty value list",
                parsed_input_names=[input_name],
            ).model_dump(),
        )
    return values


async def _resolve_input_values_raw(
    *,
    input_name: str,
    raw: list[str] | IOLocation,
    principal: PrincipalContext,
    hook_logger: Logger,
) -> list[str]:
    if isinstance(raw, list):
        return raw
    location = IO_LOCATION_ADAPTER.validate_python(raw)
    location = _resolve_input_location(location)
    await _require_location_permission(
        location,
        ResourceAction.READ,
        principal,
        hook_logger,
    )
    if isinstance(location, DBLocation):
        validated_location = await _validate_location(
            location=location,
            must_exist_for_s3=True,
        )
        return [_location_to_literal(validated_location)]
    if isinstance(location, S3Location):
        return await _resolve_s3_input_values(
            input_name=input_name,
            location=location,
        )
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=f"unsupported input location type for {input_name!r}",
    )


async def _submit_dynamic_child(
    *,
    parent_job_id: str,
    graph: dict[str, Any],
    symbols: list[str],
    forwarded_inputs: dict[str, list[str]],
    output_location: IOLocation,
    priority: Priority,
    principal: PrincipalContext,
    runtime_token: str | None,
    trace_id: str,
    round_index: int,
    optimizer_type: str | None = None,
    hardware_requirements: HardwareRequirements | None = None,
    job_timeout: float = 600.0,
    one_slice: bool = False,
    cleared_ids: Collection[str] = (),
    store_records: bool = False,
    reuse_records: bool = False,
    semantic_round: int | None = None,
) -> str | None:
    """Create and dispatch one dynamic round as a child job, returning its id.

    The caller must check the child record's status after this returns, because
    ``_run_job`` swallows failures. ``cleared_ids`` names the native ops this round's
    expansion cleared; ``semantic_round`` is the chain round a stored record's round
    comes from, defaulting to ``round_index``.
    """
    child_job_id = f"req-{unique_id()}"
    graph_name = f"round_{round_index}"
    if semantic_round is None:
        semantic_round = round_index
    inputs = {INPUT_NODE_ID: list(symbols)}
    inputs.update(forwarded_inputs)
    # Slice the round exactly as a static submission with ``input_batch_size:
    # 1`` does: one graph per row, merged back into one batch by the job
    # manager.
    if one_slice:
        # A template round runs its whole input set as one slice, whatever
        # lengths the forwarded inputs have.
        varying_input_keys: tuple[str, ...] = ()
        total_length, input_batches = 1, [inputs]
    else:
        total_length, varying_input_keys = _input_shape(inputs)
        input_batches = _chunk_inputs(inputs, 1)
    template_hash = _workflow_template_hash(graph, "native")
    graph_specs: dict[str, dict[str, Any]] = {}
    workflow_slices: dict[str, WorkflowSliceMeta] = {}
    slice_start = 0
    for batch_idx, batch_inputs in enumerate(input_batches):
        slice_name = (
            graph_name
            if len(input_batches) == 1
            else f"{graph_name}__slice_{batch_idx + 1}"
        )
        slice_length, _ = (1, ()) if one_slice else _input_shape(batch_inputs)
        workflow_slices[slice_name] = WorkflowSliceMeta(
            public_graph_name=graph_name,
            slice_index=batch_idx,
            slice_start=slice_start,
            slice_length=slice_length,
            total_length=total_length,
            template_hash=template_hash,
            varying_input_keys=varying_input_keys,
            whole_set=one_slice,
        )
        _dispatch_workflow_to_graph_specs(
            workflow_format="native",
            workflow_payload=graph,
            batch_inputs=batch_inputs,
            graph_name=slice_name,
            graph_specs=graph_specs,
            idx=0,
            cleared_ids=cleared_ids,
        )
        slice_start += slice_length
    # An api-driven run checks hardware.gpu == 0 per real round.
    child_graphs: dict[str, CompiledGraph] | None = None
    if hardware_requirements is not None and hardware_requirements.gpu == 0:
        server = LumilakeServer.get_started_instance()
        error: str | None = None
        try:
            child_graphs = server.parse_query(graph_specs)
        except (ValueError, KeyError, RuntimeError) as exc:
            error = f"dynamic round {round_index} failed to compile: {exc}"
        else:
            if _any_graph_requires_gpu(server, child_graphs):
                error = _GPU_ZERO_CONFLICT
        if error is not None:
            async with jobs_lock:
                parent_record = jobs.get(parent_job_id)
                if (
                    parent_record is None
                    or parent_record.status in TERMINAL_JOB_STATUSES
                ):
                    return None
                parent_record.status = "failed"
                parent_record.error = error
                parent_record.finished_at = _now()
            await asyncio.to_thread(_job_storage.save, parent_record)
            return None
    child_record = JobRecord(
        job_id=child_job_id,
        status="pending",
        submitted_at=_now(),
        inputs={graph_name: inputs},
        output_location={graph_name: output_location},
        org_id=principal.org_id,
        user_id=principal.external_id,
        progress=JobProgress(),
        parent_job_id=parent_job_id,
        store=store_records,
        reuse=reuse_records,
    )
    async with jobs_lock:
        parent_record = jobs.get(parent_job_id)
        if parent_record is None or parent_record.status in TERMINAL_JOB_STATUSES:
            return None
        jobs[child_job_id] = child_record
        if child_job_id not in parent_record.child_job_ids:
            parent_record.child_job_ids.append(child_job_id)
    await asyncio.to_thread(_job_storage.save, child_record)
    if parent_record is not None:
        await asyncio.to_thread(_job_storage.save, parent_record)
    await register_resource(
        principal,
        ResourceKind.JOB,
        child_job_id,
        {"workflow_count": 1, "status": child_record.status},
        logger,
    )
    # A round reads with its parent's lum.id/data job credential.
    if parent_record is not None and parent_record.lumid_job_id is not None:
        runtime_manager = LumilakeServer.get_started_instance().runtime_manager
        runtime_manager.set_data_credential(
            child_job_id, runtime_manager.get_data_credential(parent_job_id)
        )
    task = asyncio.create_task(
        _run_job(
            child_job_id,
            graph_specs,
            workflow_slices,
            child_record,
            priority,
            principal,
            runtime_token,
            trace_id,
            optimizer_type,
            hardware_requirements,
            parsed_graphs=child_graphs,
            suppress_hooks=True,
            chain_id=parent_job_id,
            chain_round=semantic_round,
            store=store_records,
            reuse=reuse_records,
        )
    )
    try:
        await asyncio.wait_for(task, timeout=job_timeout)
    except TimeoutError:
        task.cancel()
        try:
            server = LumilakeServer.get_started_instance()
            await server.cancel_request(child_job_id)
        except Exception as exc:
            async with jobs_lock:
                child_record.status = "failed"
                child_record.error = f"cancellation failed after timeout: {exc}"
                child_record.finished_at = _now()
            await asyncio.to_thread(_job_storage.save, child_record)
            raise TimeoutError(
                f"dynamic round {round_index} ({child_job_id}) exceeded "
                f"job_timeout {job_timeout}s and backend cancellation failed"
            ) from exc
        async with jobs_lock:
            child_record.status = "cancelled"
            child_record.finished_at = _now()
        await asyncio.to_thread(_job_storage.save, child_record)
        raise TimeoutError(
            f"dynamic round {round_index} ({child_job_id}) exceeded "
            f"job_timeout {job_timeout}s"
        ) from None
    return child_job_id


def _release_parent_credentials(parent_job_id: str) -> None:
    """Drop the credentials a dynamic parent held for its rounds."""
    server = LumilakeServer.get_started_instance()
    server.runtime_manager.clear_dispatch_token(parent_job_id)


async def _fire_parent_terminal_hooks(
    record: JobRecord,
    principal: PrincipalContext,
    parent_job_id: str,
    runtime_token: str | None,
) -> None:
    """Fire the parent's lifecycle hooks once for a terminal dynamic run.

    Aggregates the children's trace ids onto the parent record, persists its
    terminal usage, then emits usage and registers the trace resources.
    No-op unless the record has reached a terminal state.
    """
    async with jobs_lock:
        if record.status not in TERMINAL_JOB_STATUSES or record.finished_at is None:
            return
    trace_ids: list[str] = []
    async with jobs_lock:
        for child_id in record.child_job_ids:
            child_record = jobs.get(child_id)
            if child_record is not None:
                trace_ids.extend(child_record.trace_ids)
    try:
        server = LumilakeServer.get_started_instance()
        trace_ids.extend(server.trace_ids_for_request(parent_job_id))
    except Exception:
        logger.exception("Failed to resolve trace ids for job %s", parent_job_id)
    trace_ids = list(dict.fromkeys(trace_ids))
    async with jobs_lock:
        record.trace_ids = trace_ids
    await _persist_terminal_usage(record, flowmesh_for_token(runtime_token), logger)
    async with jobs_lock:
        snapshot = copy.deepcopy(record)
    await asyncio.to_thread(_job_storage.save, snapshot)
    await emit_usage([_usage_row(record, principal)], logger)
    for trace_id in trace_ids:
        try:
            await register_resource(
                principal,
                ResourceKind.TRACE,
                trace_id,
                {"job_id": parent_job_id},
                logger,
            )
        except Exception:
            logger.exception("Failed to register trace %s", trace_id)


async def _call_api_planner(
    api: DriverApi,
    *,
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float,
    chat_template_kwargs: dict[str, Any] | None,
) -> str:
    """POST the planner messages to ``api.url`` and return the reply text.

    A failed call, after ``api.retries`` retries, raises
    :class:`DriverProtocolError`.
    """
    body: dict[str, Any] = {
        "model": api.model or model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if chat_template_kwargs:
        body["chat_template_kwargs"] = chat_template_kwargs
    headers = {"Content-Type": "application/json"}
    if api.authorization:
        headers["Authorization"] = api.authorization
    timeout = api.timeout_sec or envs.LUMILAKE_HTTP_TIMEOUT_SECONDS
    attempts = (api.retries or 0) + 1
    last_error = ""
    for _ in range(attempts):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(api.url, json=body, headers=headers)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            continue
        if not isinstance(content, str):
            last_error = f"reply content is {type(content).__name__}, not a string"
            continue
        return content
    raise DriverProtocolError(
        f"planner endpoint {api.url} failed after {attempts} attempt(s): {last_error}"
    )


def _admit_subgraph(
    plan: SubgraphPlan,
    node_registry: dict[str, dict[str, Any]],
    max_nodes: int,
    library: dict[str, dict[str, Any]] | None,
    results: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """Validate an emitted subgraph, resolve it, and register its nodes."""
    ops, cleared = expand_routers(plan.ops)
    validate_emitted_subgraph(
        ops,
        node_registry,
        max_nodes,
        library,
        export=plan.export,
        results=results,
    )
    resolved = resolve_subgraph(ops, library)
    for op in resolved:
        node_registry[op["id"]] = op
    return resolved, cleared


async def _run_dynamic_job(
    parent_job_id: str,
    spec: DynamicSpec,
    record: JobRecord,
    symbols: list[str],
    output_location: IOLocation,
    priority: Priority,
    principal: PrincipalContext,
    runtime_token: str | None,
    trace_id: str,
    optimizer_type: str | None = None,
    hardware_requirements: HardwareRequirements | None = None,
) -> None:
    """Run the dynamic planning-agent loop server-side.

    Each round is a child job. After awaiting each round's ``_run_job``, the
    child record's status is checked: a failed/cancelled round fails the
    parent. The loop stops on ``StopPlan`` or ``max_rounds``. A
    template-driven spec runs :func:`_run_template_job` instead.
    """
    if spec.driver.template is not None:
        return await _run_template_job(
            parent_job_id,
            spec,
            record,
            symbols,
            output_location,
            priority,
            principal,
            runtime_token,
            trace_id,
            spec.driver.template,
            optimizer_type=optimizer_type,
            hardware_requirements=hardware_requirements,
        )
    set_trace_id(trace_id)
    try:
        async with jobs_lock:
            terminal_before_start = record.status in TERMINAL_JOB_STATUSES
            if not terminal_before_start:
                record.status = "running"
                record.started_at = _now()
        if terminal_before_start:
            return
        await asyncio.to_thread(_job_storage.save, record)

        run_namespace = f"run-{uuid.uuid4().hex}"
        max_rounds = spec.driver.max_rounds
        max_nodes = spec.driver.max_nodes_per_round
        node_registry: dict[str, dict[str, Any]] = {}
        observations: list[str] = []
        stopped_by: str | None = None
        plans: list[dict[str, Any]] = []
        round_results: list[dict[str, list[str]]] = []
        all_results: dict[str, list[dict[str, Any]]] = {}

        async with jobs_lock:
            record.progress.execution = ProgressStep(
                completed=False,
                details=ProgressDetails(
                    succeeded=0,
                    failed=0,
                    pending=max_rounds,
                    dispatched=0,
                ),
            )
        await asyncio.to_thread(_job_storage.save, record)

        round_index = 0
        current_subgraph: list[dict[str, Any]] = []
        current_export: list[str] = []
        current_cleared: frozenset[str] = frozenset()
        api = spec.driver.api
        include_proposer = api is None
        while round_index < max_rounds:
            topology = list(node_registry.keys())
            if api is not None and round_index == 0:
                # Round 0 dispatches no graph: the planner is asked for the
                # first subgraph directly, which round 1 then runs.
                try:
                    system, user = planner_messages(
                        goal=spec.goal,
                        observations=observations,
                        topology=topology,
                        threshold=spec.driver.threshold,
                        library=spec.library,
                        has_subgraph=False,
                    )
                    plan = validate_plan_text(
                        await _call_api_planner(
                            api,
                            model=spec.driver.model,
                            system=system,
                            user=user,
                            max_tokens=spec.driver.max_tokens,
                            temperature=spec.driver.temperature,
                            chat_template_kwargs=spec.driver.chat_template_kwargs,
                        )
                    )
                    plans.append(plan_to_dict(plan))
                    if isinstance(plan, StopPlan):
                        stopped_by = STOP
                        break
                    current_subgraph, current_cleared = _admit_subgraph(
                        plan, node_registry, max_nodes, spec.library, all_results
                    )
                    current_export = plan.export
                except (DriverProtocolError, ValueError) as exc:
                    async with jobs_lock:
                        if record.status in TERMINAL_JOB_STATUSES:
                            return
                        record.status = "failed"
                        record.error = (
                            f"dynamic round {round_index} produced an invalid plan: "
                            f"{exc}"
                        )
                        record.finished_at = _now()
                    await asyncio.to_thread(_job_storage.save, record)
                    return
                round_index += 1
                continue
            try:
                round_build = build_round(
                    current_subgraph,
                    node_registry=node_registry,
                    round_index=round_index,
                    goal=spec.goal,
                    observations=observations,
                    topology=topology,
                    preview_width=spec.driver.preview_width,
                    model=spec.driver.model,
                    max_tokens=spec.driver.max_tokens,
                    temperature=spec.driver.temperature,
                    threshold=spec.driver.threshold,
                    library=spec.library,
                    results=all_results,
                    export=current_export,
                    chat_template_kwargs=spec.driver.chat_template_kwargs,
                    max_model_len=spec.driver.max_model_len,
                    gpu_memory_utilization=spec.driver.gpu_memory_utilization,
                    dtype=spec.driver.dtype,
                    extra_engine_kwargs=spec.driver.extra_engine_kwargs,
                    include_proposer=include_proposer,
                    rows=len(symbols),
                    job_seed=spec.seed,
                    cleared_ids=current_cleared,
                    symbols=symbols,
                )
            except (DriverProtocolError, ValueError) as exc:
                async with jobs_lock:
                    if record.status in TERMINAL_JOB_STATUSES:
                        return
                    record.status = "failed"
                    record.error = f"dynamic round {round_index} failed to build: {exc}"
                    record.finished_at = _now()
                await asyncio.to_thread(_job_storage.save, record)
                return
            try:
                child_job_id = await _submit_dynamic_child(
                    parent_job_id=parent_job_id,
                    graph=round_build.graph,
                    symbols=symbols,
                    forwarded_inputs=round_build.forwarded_inputs,
                    output_location=round_output_location(
                        output_location, run_namespace, round_index
                    ),
                    priority=priority,
                    principal=principal,
                    runtime_token=runtime_token,
                    trace_id=trace_id,
                    round_index=round_index,
                    optimizer_type=optimizer_type,
                    hardware_requirements=hardware_requirements,
                    job_timeout=spec.driver.job_timeout,
                    cleared_ids=round_build.cleared_native_ids,
                    store_records=record.store,
                    reuse_records=record.reuse,
                )
            except TimeoutError as exc:
                async with jobs_lock:
                    if record.status in TERMINAL_JOB_STATUSES:
                        return
                    record.status = "failed"
                    record.error = str(exc)
                    record.finished_at = _now()
                await asyncio.to_thread(_job_storage.save, record)
                return
            if child_job_id is None:
                return
            async with jobs_lock:
                child = jobs[child_job_id]
                child_status = child.status
            if child_status != "completed":
                async with jobs_lock:
                    if record.status in TERMINAL_JOB_STATUSES:
                        return
                    if child_status == "cancelled":
                        record.status = "cancelled"
                        record.error = (
                            f"dynamic round {round_index} ({child_job_id}) "
                            "was cancelled"
                        )
                    else:
                        record.status = "failed"
                        record.error = (
                            f"dynamic round {round_index} ({child_job_id}) "
                            f"terminated with status {child_status!r}"
                        )
                    record.finished_at = _now()
                await asyncio.to_thread(_job_storage.save, record)
                return
            result = child.result
            if result is None:
                async with jobs_lock:
                    if record.status in TERMINAL_JOB_STATUSES:
                        return
                    record.status = "failed"
                    record.error = f"dynamic round {round_index} produced no result"
                    record.finished_at = _now()
                await asyncio.to_thread(_job_storage.save, record)
                return
            try:
                outputs = result_outputs({"result": {"outputs": result.outputs}})
                leaf_outputs = _extract_leaf_outputs(
                    outputs, round_build.leaf_output_names
                )
                export_outputs = _extract_archived_outputs(
                    outputs, round_build.export_output_names, "export_"
                )
                # Leaf and export outputs archive the whole result item; walk
                # each with its producer's default path so the observation and
                # stored round results keep the pre-forwarding text values.
                internal_configs: dict[str, dict[str, Any]] = {}
                for name, user_id in zip(
                    round_build.leaf_output_names, round_build.leaf_user_ids
                ):
                    internal_configs[name[len("leaf_") :]] = node_registry[user_id]
                for name, user_id in zip(
                    round_build.export_output_names, round_build.export_user_ids
                ):
                    internal_configs[name[len("export_") :]] = node_registry[user_id]
                walked_leaves = walk_archived_items(leaf_outputs, internal_configs)
                round_results.append(_flatten_leaf_outputs(walked_leaves))
                observation = compute_observation(
                    walked_leaves, spec.driver.preview_width
                )
                if api is None:
                    plan = validate_plan(outputs)
                else:
                    system, user = planner_messages(
                        goal=spec.goal,
                        observations=observations,
                        topology=topology,
                        threshold=spec.driver.threshold,
                        library=spec.library,
                        has_subgraph=bool(current_subgraph),
                        round_observation=(
                            observation if round_build.leaf_output_names else None
                        ),
                    )
                    plan = validate_plan_text(
                        await _call_api_planner(
                            api,
                            model=spec.driver.model,
                            system=system,
                            user=user,
                            max_tokens=spec.driver.max_tokens,
                            temperature=spec.driver.temperature,
                            chat_template_kwargs=spec.driver.chat_template_kwargs,
                        )
                    )
                plans.append(plan_to_dict(plan))
                observations.append(observation)
                # Decode the archived whole items into results keyed by user id
                # so a later round can forward references to them.
                leaf_internal_to_user = dict(
                    zip(
                        (
                            name[len("leaf_") :]
                            for name in round_build.leaf_output_names
                        ),
                        round_build.leaf_user_ids,
                    )
                )
                for internal_id, values in leaf_outputs.items():
                    all_results[leaf_internal_to_user[internal_id]] = (
                        _flatten_leaf_outputs({internal_id: values})[internal_id]
                    )
                export_internal_to_user = dict(
                    zip(
                        (
                            name[len("export_") :]
                            for name in round_build.export_output_names
                        ),
                        round_build.export_user_ids,
                    )
                )
                for internal_id, values in export_outputs.items():
                    all_results[export_internal_to_user[internal_id]] = (
                        _flatten_leaf_outputs({internal_id: values})[internal_id]
                    )
                if isinstance(plan, StopPlan):
                    stopped_by = STOP
                    break
                current_subgraph, current_cleared = _admit_subgraph(
                    plan, node_registry, max_nodes, spec.library, all_results
                )
                current_export = plan.export
            except (DriverProtocolError, ValueError) as exc:
                async with jobs_lock:
                    if record.status in TERMINAL_JOB_STATUSES:
                        return
                    record.status = "failed"
                    record.error = (
                        f"dynamic round {round_index} produced an invalid plan: {exc}"
                    )
                    record.finished_at = _now()
                await asyncio.to_thread(_job_storage.save, record)
                return
            round_index += 1
            async with jobs_lock:
                if record.status in TERMINAL_JOB_STATUSES:
                    return
                record.progress.execution = ProgressStep(
                    completed=False,
                    details=ProgressDetails(
                        succeeded=round_index,
                        failed=0,
                        pending=max_rounds - round_index,
                        dispatched=0,
                    ),
                )
            await asyncio.to_thread(_job_storage.save, record)
        if stopped_by is None:
            stopped_by = "max_rounds"
        async with jobs_lock:
            if record.status in TERMINAL_JOB_STATUSES:
                return
            record.status = "completed"
            record.finished_at = _now()
            record.progress.execution = ProgressStep(
                completed=True,
                details=ProgressDetails(
                    succeeded=len(plans),
                    failed=0,
                    pending=0,
                    dispatched=0,
                ),
            )
            record.result = LumilakeResponse(
                outputs={
                    "round": {
                        "plan": plans,
                        "results": round_results,
                    }
                }
            )
        await asyncio.to_thread(_job_storage.save, record)
    except Exception as exc:  # noqa: BLE001 - any escape must fail the parent
        async with jobs_lock:
            if record.status in TERMINAL_JOB_STATUSES:
                return
            record.status = "failed"
            record.error = f"dynamic run failed: {exc}"
            record.finished_at = _now()
        try:
            await asyncio.to_thread(_job_storage.save, record)
        except Exception as save_exc:  # noqa: BLE001 - persistence is best-effort
            logger.error(
                "failed to persist failed dynamic parent %s: %s",
                parent_job_id,
                save_exc,
            )
    finally:
        _release_parent_credentials(parent_job_id)
        await _fire_parent_terminal_hooks(
            record, principal, parent_job_id, runtime_token
        )


async def _run_template_job(
    parent_job_id: str,
    spec: DynamicSpec,
    record: JobRecord,
    symbols: list[str],
    output_location: IOLocation,
    priority: Priority,
    principal: PrincipalContext,
    runtime_token: str | None,
    trace_id: str,
    template: DriverTemplate,
    optimizer_type: str | None = None,
    hardware_requirements: HardwareRequirements | None = None,
) -> None:
    """Run a template-driven dynamic job, one child job per round: round 1
    renders ``first`` and every later round ``next``, each round runs as one
    whole-set slice, a round whose predecessor exported no rows stops the loop,
    and the parent fails if any child round does not complete."""
    set_trace_id(trace_id)
    try:
        async with jobs_lock:
            terminal_before_start = record.status in TERMINAL_JOB_STATUSES
            if not terminal_before_start:
                record.status = "running"
                record.started_at = _now()
        if terminal_before_start:
            return
        await asyncio.to_thread(_job_storage.save, record)

        run_namespace = f"run-{uuid.uuid4().hex}"
        max_rounds = spec.driver.max_rounds
        max_nodes = spec.driver.max_nodes_per_round
        node_registry: dict[str, dict[str, Any]] = {}
        observations: list[str] = []
        plans: list[dict[str, Any]] = []
        round_results: list[dict[str, list[str]]] = []
        all_results: dict[str, list[dict[str, Any]]] = {}

        async with jobs_lock:
            record.progress.execution = ProgressStep(
                completed=False,
                details=ProgressDetails(
                    succeeded=0,
                    failed=0,
                    pending=max_rounds,
                    dispatched=0,
                ),
            )
        await asyncio.to_thread(_job_storage.save, record)

        round_index = 1
        while round_index <= max_rounds:
            topology = list(node_registry.keys())
            try:
                template_round = run_round(template, round_index, node_registry)
                if template_round.stopped(all_results):
                    plans.append({"next": STOP, "source": "template"})
                    break
                current_subgraph, current_cleared = _admit_subgraph(
                    template_round.plan,
                    node_registry,
                    max_nodes,
                    spec.library,
                    all_results,
                )
                plans.append(template_round.record())
                round_build = build_round(
                    current_subgraph,
                    node_registry=node_registry,
                    round_index=round_index,
                    goal=spec.goal,
                    observations=observations,
                    topology=topology,
                    preview_width=spec.driver.preview_width,
                    model=spec.driver.model,
                    max_tokens=spec.driver.max_tokens,
                    temperature=spec.driver.temperature,
                    threshold=spec.driver.threshold,
                    library=spec.library,
                    results=all_results,
                    export=template_round.plan.export,
                    chat_template_kwargs=spec.driver.chat_template_kwargs,
                    max_model_len=spec.driver.max_model_len,
                    gpu_memory_utilization=spec.driver.gpu_memory_utilization,
                    dtype=spec.driver.dtype,
                    extra_engine_kwargs=spec.driver.extra_engine_kwargs,
                    include_proposer=False,
                    rows=1,
                    job_seed=spec.seed,
                    template_ids=template_round.plan.template_ids,
                    cleared_ids=current_cleared,
                    symbols=symbols,
                )
            except (DriverProtocolError, ValueError) as exc:
                async with jobs_lock:
                    if record.status in TERMINAL_JOB_STATUSES:
                        return
                    record.status = "failed"
                    record.error = f"dynamic round {round_index} failed to build: {exc}"
                    record.finished_at = _now()
                await asyncio.to_thread(_job_storage.save, record)
                return
            try:
                child_job_id = await _submit_dynamic_child(
                    parent_job_id=parent_job_id,
                    graph=round_build.graph,
                    symbols=symbols,
                    forwarded_inputs=round_build.forwarded_inputs,
                    output_location=round_output_location(
                        output_location, run_namespace, round_index
                    ),
                    priority=priority,
                    principal=principal,
                    runtime_token=runtime_token,
                    trace_id=trace_id,
                    round_index=round_index,
                    semantic_round=round_index - 1,
                    optimizer_type=optimizer_type,
                    hardware_requirements=hardware_requirements,
                    job_timeout=spec.driver.job_timeout,
                    one_slice=True,
                    cleared_ids=round_build.cleared_native_ids,
                    store_records=record.store,
                    reuse_records=record.reuse,
                )
            except TimeoutError as exc:
                async with jobs_lock:
                    if record.status in TERMINAL_JOB_STATUSES:
                        return
                    record.status = "failed"
                    record.error = str(exc)
                    record.finished_at = _now()
                await asyncio.to_thread(_job_storage.save, record)
                return
            if child_job_id is None:
                return
            async with jobs_lock:
                child = jobs[child_job_id]
                child_status = child.status
            if child_status != "completed":
                async with jobs_lock:
                    if record.status in TERMINAL_JOB_STATUSES:
                        return
                    if child_status == "cancelled":
                        record.status = "cancelled"
                        record.error = (
                            f"dynamic round {round_index} ({child_job_id}) "
                            "was cancelled"
                        )
                    else:
                        record.status = "failed"
                        record.error = (
                            f"dynamic round {round_index} ({child_job_id}) "
                            f"terminated with status {child_status!r}"
                        )
                    record.finished_at = _now()
                await asyncio.to_thread(_job_storage.save, record)
                return
            result = child.result
            if result is None:
                async with jobs_lock:
                    if record.status in TERMINAL_JOB_STATUSES:
                        return
                    record.status = "failed"
                    record.error = f"dynamic round {round_index} produced no result"
                    record.finished_at = _now()
                await asyncio.to_thread(_job_storage.save, record)
                return
            outputs = result_outputs({"result": {"outputs": result.outputs}})
            leaf_outputs = _extract_leaf_outputs(outputs, round_build.leaf_output_names)
            export_outputs = _extract_archived_outputs(
                outputs, round_build.export_output_names, "export_"
            )
            internal_configs: dict[str, dict[str, Any]] = {}
            for name, user_id in zip(
                round_build.leaf_output_names, round_build.leaf_user_ids
            ):
                internal_configs[name[len("leaf_") :]] = node_registry[user_id]
            for name, user_id in zip(
                round_build.export_output_names, round_build.export_user_ids
            ):
                internal_configs[name[len("export_") :]] = node_registry[user_id]
            walked_leaves = walk_archived_items(leaf_outputs, internal_configs)
            round_results.append(_flatten_leaf_outputs(walked_leaves))
            observations.append(
                compute_observation(walked_leaves, spec.driver.preview_width)
            )
            leaf_internal_to_user = {
                name[len("leaf_") :]: user
                for name, user in zip(
                    round_build.leaf_output_names, round_build.leaf_user_ids
                )
            }
            for internal_id, values in leaf_outputs.items():
                user_id = leaf_internal_to_user[internal_id]
                all_results[user_id] = archive_result_items(
                    _flatten_leaf_outputs({internal_id: values})[internal_id]
                )
            export_internal_to_user = {
                name[len("export_") :]: user
                for name, user in zip(
                    round_build.export_output_names, round_build.export_user_ids
                )
            }
            for internal_id, values in export_outputs.items():
                user_id = export_internal_to_user[internal_id]
                all_results[user_id] = archive_result_items(
                    _flatten_leaf_outputs({internal_id: values})[internal_id]
                )
            round_index += 1
            completed_rounds = round_index - 1
            async with jobs_lock:
                if record.status in TERMINAL_JOB_STATUSES:
                    return
                record.progress.execution = ProgressStep(
                    completed=False,
                    details=ProgressDetails(
                        succeeded=completed_rounds,
                        failed=0,
                        pending=max_rounds - completed_rounds,
                        dispatched=0,
                    ),
                )
            await asyncio.to_thread(_job_storage.save, record)
        async with jobs_lock:
            if record.status in TERMINAL_JOB_STATUSES:
                return
            record.status = "completed"
            record.finished_at = _now()
            record.progress.execution = ProgressStep(
                completed=True,
                details=ProgressDetails(
                    succeeded=len(plans),
                    failed=0,
                    pending=0,
                    dispatched=0,
                ),
            )
            record.result = LumilakeResponse(
                outputs={"round": {"plan": plans, "results": round_results}}
            )
        await asyncio.to_thread(_job_storage.save, record)
    except Exception as exc:  # noqa: BLE001 - any escape must fail the parent
        async with jobs_lock:
            if record.status in TERMINAL_JOB_STATUSES:
                return
            record.status = "failed"
            record.error = f"dynamic run failed: {exc}"
            record.finished_at = _now()
        try:
            await asyncio.to_thread(_job_storage.save, record)
        except Exception as save_exc:  # noqa: BLE001 - persistence is best-effort
            logger.error(
                "failed to persist failed dynamic parent %s: %s",
                parent_job_id,
                save_exc,
            )
    finally:
        _release_parent_credentials(parent_job_id)
        await _fire_parent_terminal_hooks(
            record, principal, parent_job_id, runtime_token
        )


def _collect_api_credential(graph_specs: dict[str, dict[str, Any]]) -> str | None:
    """Return the caller-supplied API credential for a job, if any. The
    credential is stored in the in-process dispatch-token store keyed by job id
    and resolved at dispatch time, so it never enters the persisted graph.

    A job carrying two distinct untrusted API credentials is rejected: the
    store holds one credential per job, so silently keeping only the first
    would send one endpoint's secret to another."""
    credential: str | None = None
    for spec in graph_specs.values():
        for op in spec["graph"].values():
            if op.get("_op") != "LLMChatOp":
                continue
            api_config = op.get("config", {}).get("api")
            if api_config is None or not api_config.get("authorization"):
                continue
            op_credential = api_config["authorization"]
            if credential is not None and op_credential != credential:
                raise ValueError(
                    "job carries two distinct API credentials; a job may use "
                    "only one caller-supplied credential"
                )
            credential = op_credential
    return credential


def _attach_dispatches_and_task_ids(
    record: JobRecord, server: LumilakeServer, job_id: str
) -> None:
    """Copy the job's task ids and dispatch rows onto ``record``."""
    record.workflow_dispatches = server.workflow_dispatches_for_request(job_id)
    try:
        record.job_task_ids = server.task_ids_for_request(job_id)
    except Exception:
        logger.exception("Failed to resolve task ids for job %s", job_id)


async def _run_job(
    job_id: str,
    graph_specs: dict[str, dict[str, Any]],
    workflow_slices: dict[str, WorkflowSliceMeta],
    record: JobRecord,
    priority: Priority,
    principal: PrincipalContext,
    runtime_token: str | None,
    trace_id: str,
    optimizer_type: str | None = None,
    hardware_requirements: HardwareRequirements | None = None,
    parsed_graphs: dict[str, CompiledGraph] | None = None,
    suppress_hooks: bool = False,
    chain_id: str | None = None,
    chain_round: int = 0,
    store: bool = False,
    reuse: bool = False,
) -> None:
    set_trace_id(trace_id)
    server = LumilakeServer.get_started_instance()

    async with jobs_lock:
        if record.status in TERMINAL_JOB_STATUSES:
            terminal_before_start = True
        else:
            terminal_before_start = False
            record.status = "running"
            record.started_at = _now()
            record.progress.queuing.completed = True
    if terminal_before_start:
        await _persist_terminal_usage(record, flowmesh_for_token(runtime_token), logger)
    await asyncio.to_thread(_job_storage.save, record)
    if terminal_before_start:
        if record.finished_at and not suppress_hooks:
            await emit_usage([_usage_row(record, principal)], logger)
        return

    server.runtime_manager.set_dispatch_token(job_id, runtime_token)
    try:
        graphs = (
            parsed_graphs
            if parsed_graphs is not None
            else server.parse_query(graph_specs)
        )
        api_credential = _collect_api_credential(graph_specs)
        server.runtime_manager.set_api_credential(job_id, api_credential)
        record.progress.query_parsing.completed = True
        if envs.LUMILAKE_DISABLE_DATA_PROFILE:
            logger.info(
                "Skipping inline data profile build/run for job %s "
                "(LUMILAKE_DISABLE_DATA_PROFILE)",
                job_id,
            )
        else:
            data_profile_tasks = build_request_data_profile_tasks(
                request_id=job_id,
                graphs=graphs,
                workflow_slices=workflow_slices,
            )
            for task in data_profile_tasks:
                result = await asyncio.to_thread(run_data_profile_task, task.payload)
                data_profile_registry[task.task_key] = result
            if data_profile_tasks:
                logger.info(
                    "Ran %d data profile task(s) inline for job %s",
                    len(data_profile_tasks),
                    job_id,
                )
        response = await server.execute(
            graphs,
            job_id,
            LumilakeRequestConfig(
                priority=priority,
                user_id=principal.external_id,
                org_id=principal.org_id,
                principal_id=principal.principal_id,
                optimizer_type=optimizer_type,
                hardware_requirements=hardware_requirements,
                chain_id=chain_id,
                chain_round=chain_round,
                store=store,
                reuse=reuse,
            ),
            workflow_slices=workflow_slices,
        )
        trace_ids: list[str] = []
        try:
            trace_ids = server.trace_ids_for_request(job_id)
        except Exception:
            logger.exception("Failed to resolve trace ids for job %s", job_id)
        trace_ids = [trace_id.strip() for trace_id in trace_ids if trace_id.strip()]
        do_dump = False
        stored_payload = await asyncio.to_thread(
            _store_artifacts, job_id, response.model_dump()
        )
        artifact_uris = _collect_artifact_uris(stored_payload)
        validated_result = LumilakeResponse.model_validate(stored_payload)
        try:
            reuse_decisions = server.reuse_decisions_for_request(job_id)
        except Exception:
            reuse_decisions = []
            logger.exception("Failed to resolve reuse decisions for job %s", job_id)
        try:
            optimization_seconds = server.optimization_seconds_for_request(job_id)
        except Exception:
            optimization_seconds = None
            logger.exception(
                "Failed to resolve optimizer timing for job %s",
                job_id,
            )
        try:
            selection_seconds = server.selection_seconds_for_request(job_id)
            clustering_seconds = server.clustering_seconds_for_request(job_id)
        except Exception:
            selection_seconds = None
            clustering_seconds = None
            logger.exception(
                "Failed to resolve job-manager timing for job %s",
                job_id,
            )
        already_terminal = False
        async with jobs_lock:
            if record.status in TERMINAL_JOB_STATUSES:
                already_terminal = True
            else:
                record.result = validated_result
                record.trace_ids = list(trace_ids)
                record.reuse_decisions = reuse_decisions
                if optimization_seconds is not None:
                    record.optimization_seconds = optimization_seconds
                if selection_seconds is not None:
                    record.selection_seconds = selection_seconds
                if clustering_seconds is not None:
                    record.clustering_seconds = clustering_seconds
                record.finished_at = _now()
                _attach_dispatches_and_task_ids(record, server, job_id)
                if validated_result.error_info:
                    record.status = "failed"
                    summary = _summarize_error_info(validated_result.error_info)
                    if summary:
                        record.error = summary
                else:
                    record.status = "completed"
                    do_dump = True
        if not already_terminal:
            await asyncio.to_thread(_job_storage.save, record)
        if not suppress_hooks:
            for trace_id in trace_ids:
                try:
                    await register_resource(
                        principal,
                        ResourceKind.TRACE,
                        trace_id,
                        {"job_id": job_id},
                        logger,
                    )
                except Exception:
                    logger.exception("Failed to register trace %s", trace_id)
            for artifact_uri in sorted(artifact_uris):
                filename = _artifact_name_from_uri(artifact_uri)
                if not filename:
                    continue
                artifact_id = f"{job_id}/{filename}"
                try:
                    await register_resource(
                        principal,
                        ResourceKind.ARTIFACT,
                        artifact_id,
                        {"job_id": job_id, "uri": artifact_uri},
                        logger,
                    )
                except Exception:
                    logger.exception("Failed to register artifact %s", artifact_id)
        if do_dump:
            try:
                result_outputs = record.result.outputs if record.result else {}
                await _dump_output_locations(
                    output_locations=record.output_location,
                    response_outputs=result_outputs,
                )
            except Exception:
                logger.exception(
                    "Failed to write outputs for job %s",
                    job_id,
                )
    except RequestCancelledError:
        logger.info("Job %s cancelled", job_id)
        async with jobs_lock:
            if record.status not in TERMINAL_JOB_STATUSES:
                _attach_dispatches_and_task_ids(record, server, job_id)
                record.status = "cancelled"
                record.finished_at = _now()
        return
    except Exception as exc:  # pragma: no cover
        logger.exception("Job %s failed with exception", job_id)
        async with jobs_lock:
            if record.status not in TERMINAL_JOB_STATUSES:
                _attach_dispatches_and_task_ids(record, server, job_id)
                record.status = "failed"
                if not record.error:
                    record.error = str(exc)
                record.finished_at = _now()
    finally:
        final_trace_ids: list[str] = []
        try:
            final_trace_ids = server.trace_ids_for_request(job_id)
        except Exception:
            logger.exception("Failed to resolve trace ids for job %s", job_id)
        final_trace_ids = [
            trace_id.strip() for trace_id in final_trace_ids if trace_id.strip()
        ]
        if final_trace_ids:
            async with jobs_lock:
                record.trace_ids = list(
                    dict.fromkeys([*record.trace_ids, *final_trace_ids])
                )
        async with jobs_lock:
            _attach_dispatches_and_task_ids(record, server, job_id)
        if record.status in TERMINAL_JOB_STATUSES:
            await _persist_terminal_usage(
                record, flowmesh_for_token(runtime_token), logger
            )
        await asyncio.to_thread(_job_storage.save, record)
        prefix = f"request::{job_id}::"
        stale_keys = [key for key in data_profile_registry if key.startswith(prefix)]
        for key in stale_keys:
            data_profile_registry.pop(key, None)
        try:
            server.release_request_workflows(job_id)
        except Exception:
            logger.exception("Failed to release runtime trace state for job %s", job_id)
        if (
            not suppress_hooks
            and record.status in TERMINAL_JOB_STATUSES
            and record.finished_at
        ):
            await emit_usage([_usage_row(record, principal)], logger)


@router.post(
    "/jobs/preview",
    summary="Preview job schedule",
    description=(
        "Compile workflow(s) and generate optimizer schedule without runtime "
        "execution. Accepts the same payload shape as POST /jobs so clients "
        "can reuse the request body. Fields `priority` and `output_location` "
        "are accepted for compatibility but ignored."
    ),
    response_description="Preview schedule result.",
    status_code=status.HTTP_200_OK,
    response_model=JobPreviewResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "data": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "workflow": {
                                            "type": "string",
                                            "description": (
                                                "Workflow body. Use the "
                                                "Workflow-Format header to indicate "
                                                "whether this is a native Lumilake "
                                                "graph, an n8n workflow payload, or a "
                                                "Lumilake YAML document."
                                            ),
                                        },
                                        "inputs": {
                                            "type": "object",
                                            "additionalProperties": {
                                                "oneOf": [
                                                    {
                                                        "type": "array",
                                                        "items": {"type": "string"},
                                                    },
                                                    {
                                                        "type": "object",
                                                        "properties": {
                                                            "type": {
                                                                "type": "string",
                                                                "enum": ["db", "s3"],
                                                            },
                                                            "table": {"type": "string"},
                                                            "column": {
                                                                "type": "string"
                                                            },
                                                            "prefix": {
                                                                "type": "string"
                                                            },
                                                        },
                                                        "required": ["type"],
                                                        "additionalProperties": False,
                                                    },
                                                ],
                                            },
                                        },
                                        "output_location": {
                                            "type": "object",
                                            "description": (
                                                "Accepted but ignored during preview."
                                            ),
                                            "properties": {
                                                "type": {
                                                    "type": "string",
                                                    "enum": ["db", "s3"],
                                                },
                                                "table": {"type": "string"},
                                                "column": {"type": "string"},
                                                "prefix": {"type": "string"},
                                            },
                                            "required": ["type"],
                                            "additionalProperties": False,
                                        },
                                        "input_batch_size": {
                                            "type": "integer",
                                            "minimum": 1,
                                            "description": (
                                                "Optional server-side slice size for"
                                                " list inputs. Defaults to 1 when"
                                                " omitted. Only the first batch is used"
                                                " for preview."
                                            ),
                                        },
                                        "name": {"type": "string"},
                                    },
                                    "required": ["workflow", "inputs"],
                                    "additionalProperties": False,
                                },
                            },
                            "priority": {
                                "type": "string",
                                "enum": ["low", "medium", "high"],
                                "default": "medium",
                                "description": "Accepted but ignored during preview.",
                            },
                            "optimizer": {
                                "type": "string",
                                "nullable": True,
                                "default": None,
                                "description": (
                                    "Select the optimizer for this preview."
                                    " Must be a name in ``OPTIMIZER_TYPES`` or"
                                    " advertised by a loaded ``OptimizerProvider``"
                                    " (see GET /api/v1/optimizer). If omitted,"
                                    " ``LUMILAKE_DEFAULT_OPTIMIZER`` is used."
                                ),
                            },
                            "hardware": _OPENAPI_HARDWARE_SCHEMA,
                        },
                        "required": ["data"],
                    }
                }
            },
        },
    },
)
async def preview_job(
    request: Request,
    principal: PrincipalContext = Depends(authenticate_request),
    workflow_format: str = Header(
        default="native",
        alias="Workflow-Format",
        description=(
            "Workflow format: `native` (compiled Lumilake graph JSON), "
            "`n8n` (n8n workflow payload), `yaml` (Lumilake YAML workflow)."
        ),
    ),
) -> dict[str, Any]:
    hook_logger = request.app.state.logger
    await require_permission(
        principal, ResourceKind.JOB, None, ResourceAction.WRITE, hook_logger
    )
    await run_submission_guards(principal, hook_logger)
    try:
        json_body = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON body: {exc}",
        ) from exc
    workflow_format = workflow_format.lower()
    if workflow_format not in {"native", "n8n", "yaml"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Workflow-Format must be 'native', 'n8n', or 'yaml'",
        )

    try:
        preview_request = JobPreviewRequest.model_validate(json_body)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=_format_validation_errors(exc),
        ) from exc
    optimizer = preview_request.optimizer
    if optimizer is not None:
        _validate_optimizer_type(optimizer)
        optimizer = optimizer.lower()
    preview_hardware = preview_request.hardware
    entries = preview_request.data
    if not entries:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="data must contain at least one entry",
        )
    graph_specs: dict[str, dict[str, Any]] = {}
    workflow_slices: dict[str, WorkflowSliceMeta] = {}
    seen_public_names: set[str] = set()
    preview_request_id = f"preview-{unique_id()}"
    dynamic_spec: DynamicSpec | None = None

    for idx, entry in enumerate(entries):
        workflow_payload = _decode_workflow_body(entry.workflow, workflow_format, idx)
        is_dynamic = (
            workflow_format == "yaml"
            and isinstance(workflow_payload, dict)
            and workflow_payload.get("type") == "dynamic"
        )
        if is_dynamic and len(entries) != 1:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="dynamic workflow requires exactly one entry per submission",
            )
        if is_dynamic:
            dynamic_spec = _decode_dynamic_spec(entry.workflow, idx)
            if dynamic_spec.driver.api is not None:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=(
                        "preview is not available for an api-driven dynamic "
                        "workflow: its rounds come from the external planner "
                        "at run time"
                    ),
                )
            if dynamic_spec.driver.template is not None:
                _render_dynamic_round0(dynamic_spec)
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=(
                        "preview is not available for a template-driven dynamic "
                        "workflow: its rounds are rendered when the job runs"
                    ),
                )
            workflow_payload, dynamic_output_location = _render_dynamic_round0(
                dynamic_spec
            )
            _effective_dynamic_output_location(
                dynamic_output_location, entry.output_location
            )

        name = entry.name or f"graph_{idx}"
        if name in seen_public_names:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"duplicate workflow name: {name}",
            )
        seen_public_names.add(name)

        inputs: dict[str, list[str]] = {}
        for input_name, raw in entry.inputs.items():
            inputs[input_name] = await _resolve_input_values(
                input_name=input_name,
                raw=raw,
                principal=principal,
                hook_logger=hook_logger,
            )

        total_length, varying_input_keys = _input_shape(inputs)

        if is_dynamic:
            _validate_dynamic_submission({name: inputs})

        _refuse_repeated_seed_keys(workflow_format, workflow_payload, inputs)

        input_batch_size = entry.input_batch_size
        if input_batch_size is not None and input_batch_size <= 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="input_batch_size must be a positive integer",
            )
        # Preview uses only the first batch per entry — enough to generate
        # a representative schedule without processing the full input set.
        effective_batch_size = input_batch_size or 1
        try:
            input_batches = _chunk_inputs(inputs, effective_batch_size)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

        first_batch = input_batches[0]
        graph_name = name
        if graph_name in graph_specs:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"duplicate internal graph name: {graph_name}",
            )
        _dispatch_workflow_to_graph_specs(
            workflow_format="native" if is_dynamic else workflow_format,
            workflow_payload=workflow_payload,
            batch_inputs=first_batch,
            graph_name=graph_name,
            graph_specs=graph_specs,
            idx=idx,
        )
        slice_length, _ = _input_shape(first_batch)
        workflow_slices[graph_name] = WorkflowSliceMeta(
            public_graph_name=name,
            slice_index=0,
            slice_start=0,
            slice_length=slice_length,
            total_length=total_length,
            template_hash=_workflow_template_hash(workflow_payload, workflow_format),
            varying_input_keys=varying_input_keys,
        )

    server = LumilakeServer.get_started_instance()
    try:
        graphs = server.parse_query(graph_specs)
    except (ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Graph compilation failed: {exc}",
        ) from exc
    _validate_output_row_counts(
        graphs,
        workflow_slices,
        _validate_runtime_graphs(server, graphs),
    )
    if (
        preview_hardware is not None
        and preview_hardware.gpu == 0
        and _any_graph_requires_gpu(server, graphs)
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=_GPU_ZERO_CONFLICT,
        )

    preview_task_keys: list[str] = []
    preview_data_profile_sources: dict[str, list[DataProfileSource]] = {}
    try:
        if envs.LUMILAKE_DISABLE_DATA_PROFILE:
            logger.info(
                "Skipping inline data profile build/run for preview %s "
                "(LUMILAKE_DISABLE_DATA_PROFILE)",
                preview_request_id,
            )
        else:
            try:
                data_profile_tasks = build_request_data_profile_tasks(
                    request_id=preview_request_id,
                    graphs=graphs,
                    workflow_slices=workflow_slices,
                )
                for task in data_profile_tasks:
                    result = await asyncio.to_thread(
                        run_data_profile_task, task.payload
                    )
                    data_profile_registry[task.task_key] = result
                    preview_task_keys.append(task.task_key)
                    preview_data_profile_sources.setdefault(
                        task.payload.public_graph_name, []
                    ).append(
                        DataProfileSource(task_key=task.task_key, org_id="default")
                    )
                if data_profile_tasks:
                    logger.info(
                        "Ran %d data profile task(s) inline for preview %s",
                        len(data_profile_tasks),
                        preview_request_id,
                    )
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"data profile preflight failed: {exc}",
                ) from exc

        preview_data_profile_results: dict[str, list[DataProfileResultRow]] | None = (
            {} if envs.LUMILAKE_DISABLE_DATA_PROFILE else None
        )
        try:
            preview = await server.preview_schedule(
                graphs=graphs,
                request_id=preview_request_id,
                data_profile_results=preview_data_profile_results,
                data_profile_sources=preview_data_profile_sources or None,
                config=LumilakeRequestConfig(
                    user_id=preview_request_id,
                    principal_id=preview_request_id,
                    optimizer_type=optimizer,
                    hardware_requirements=preview_hardware,
                ),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"schedule preview failed: {exc}",
            ) from exc
    finally:
        for key in preview_task_keys:
            data_profile_registry.pop(key, None)

    return {
        "ok": True,
        "data": {
            "request_id": preview.request_id,
            "selected_workers": preview.selected_workers,
            "worker_assignment": preview.schedule.worker_assignment,
            "runtime_graph_node_counts": preview.runtime_graph_node_counts,
            "merged_runtime_node_count": preview.merged_runtime_node_count,
            "selection_seconds": preview.selection_seconds,
            "clustering_seconds": preview.clustering_seconds,
            "optimization_seconds": preview.optimization_seconds,
        },
    }


@router.post(
    "/jobs",
    summary="Submit a job",
    description=(
        "Submit one or more compiled graphs for execution. "
        "Use Workflow-Format header for n8n or yaml payloads."
    ),
    response_description="Job submission result.",
    status_code=status.HTTP_200_OK,
    response_model=JobSubmitResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "data": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "workflow": {"type": "string"},
                                        "inputs": {
                                            "type": "object",
                                            "additionalProperties": {
                                                "oneOf": [
                                                    {
                                                        "type": "array",
                                                        "items": {"type": "string"},
                                                    },
                                                    {
                                                        "type": "object",
                                                        "properties": {
                                                            "type": {
                                                                "type": "string",
                                                                "enum": ["db", "s3"],
                                                            },
                                                            "table": {"type": "string"},
                                                            "column": {
                                                                "type": "string"
                                                            },
                                                            "prefix": {
                                                                "type": "string"
                                                            },
                                                        },
                                                        "required": ["type"],
                                                        "additionalProperties": False,
                                                    },
                                                ],
                                            },
                                        },
                                        "output_location": {
                                            "type": "object",
                                            "properties": {
                                                "type": {
                                                    "type": "string",
                                                    "enum": ["db", "s3"],
                                                },
                                                "table": {"type": "string"},
                                                "column": {"type": "string"},
                                                "prefix": {"type": "string"},
                                            },
                                            "required": ["type"],
                                            "additionalProperties": False,
                                        },
                                        "input_batch_size": {
                                            "type": "integer",
                                            "minimum": 1,
                                            "description": (
                                                "Optional server-side slice size for"
                                                " list inputs. Defaults to 1 when"
                                                " omitted."
                                            ),
                                        },
                                        "name": {"type": "string"},
                                    },
                                    "required": [
                                        "workflow",
                                        "inputs",
                                        "output_location",
                                    ],
                                    "additionalProperties": False,
                                },
                            },
                            "priority": {
                                "type": "string",
                                "enum": ["low", "medium", "high"],
                                "default": "medium",
                            },
                            "optimizer": {
                                "type": "string",
                                "nullable": True,
                                "default": None,
                                "description": (
                                    "Select the optimizer for this job."
                                    " Must be a name in ``OPTIMIZER_TYPES`` or"
                                    " advertised by a loaded ``OptimizerProvider``"
                                    " (see GET /api/v1/optimizer). If omitted,"
                                    " ``LUMILAKE_DEFAULT_OPTIMIZER`` is used."
                                ),
                            },
                            "hardware": _OPENAPI_HARDWARE_SCHEMA,
                        },
                        "required": ["data"],
                    }
                }
            },
        },
    },
)
async def submit_job(
    request: Request,
    principal: PrincipalContext = Depends(authenticate_request),
    workflow_format: str = Header(
        default="native",
        alias="Workflow-Format",
        description=(
            "Workflow format: `native` (compiled Lumilake graph JSON), "
            "`n8n` (n8n workflow payload), `yaml` (Lumilake YAML workflow)."
        ),
    ),
) -> dict[str, Any]:
    hook_logger = request.app.state.logger
    await require_permission(
        principal, ResourceKind.JOB, None, ResourceAction.WRITE, hook_logger
    )
    await run_submission_guards(principal, hook_logger)
    try:
        json_body = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON body: {exc}",
        ) from exc
    workflow_format = workflow_format.lower()
    if workflow_format not in {"native", "n8n", "yaml"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Workflow-Format must be 'native', 'n8n', or 'yaml'",
        )

    try:
        submit_request = JobSubmitRequest.model_validate(json_body)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=_format_validation_errors(exc),
        ) from exc
    entries = submit_request.data
    priority = submit_request.priority
    optimizer = submit_request.optimizer
    if optimizer is not None:
        _validate_optimizer_type(optimizer)
        optimizer = optimizer.lower()
    hardware = submit_request.hardware
    if not entries:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="data must contain at least one entry",
        )
    data_credential: DataCredential | None = None
    if submit_request.lumid_job is not None:
        require_scope(principal, LUMID_JOB_BIND_SCOPE)
        if not IDENTITY_PROVIDERS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="lumid_job requires an authenticated lum.id principal",
            )
        data_credential = await _lumid_job_credential(
            submit_request.lumid_job, principal.external_id
        )
    if data_credential is not None:
        data_token_var.set(data_credential.token)
    job_id = f"req-{unique_id()}"
    graph_specs: dict[str, dict[str, Any]] = {}
    workflow_slices: dict[str, WorkflowSliceMeta] = {}
    resolved_inputs: dict[str, dict[str, list[str]]] = {}
    output_locations: dict[str, IOLocation] = {}
    seen_public_names: set[str] = set()
    dynamic_spec: DynamicSpec | None = None
    store_records = False
    reuse_records = False
    for idx, entry in enumerate(entries):
        dynamic_output_location: dict[str, Any] | None = None
        workflow_payload = _decode_workflow_body(entry.workflow, workflow_format, idx)
        is_dynamic = (
            workflow_format == "yaml"
            and isinstance(workflow_payload, dict)
            and workflow_payload.get("type") == "dynamic"
        )
        if is_dynamic and len(entries) != 1:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="dynamic workflow requires exactly one entry per submission",
            )
        if is_dynamic:
            dynamic_spec = _decode_dynamic_spec(entry.workflow, idx)
            store_records = store_records or dynamic_spec.store
            reuse_records = reuse_records or dynamic_spec.reuse
            workflow_payload, dynamic_output_location = _render_dynamic_round0(
                dynamic_spec
            )

        name = entry.name or f"graph_{idx}"
        if name in seen_public_names:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"duplicate workflow name: {name}",
            )
        seen_public_names.add(name)
        flags = _workflow_flags(workflow_payload, name)
        store_records = store_records or flags.store
        reuse_records = reuse_records or flags.reuse
        inputs: dict[str, list[str]] = {}
        output_location = _effective_dynamic_output_location(
            dynamic_output_location, entry.output_location
        )
        await _require_location_permission(
            output_location,
            ResourceAction.WRITE,
            principal,
            hook_logger,
        )
        output_location = await _validate_location(
            location=output_location,
            must_exist_for_s3=False,
        )
        for input_name, raw in entry.inputs.items():
            inputs[input_name] = await _resolve_input_values(
                input_name=input_name,
                raw=raw,
                principal=principal,
                hook_logger=hook_logger,
            )
        total_length, varying_input_keys = _input_shape(inputs)

        _refuse_repeated_seed_keys(workflow_format, workflow_payload, inputs)

        input_batch_size = entry.input_batch_size
        if input_batch_size is not None and input_batch_size <= 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="input_batch_size must be a positive integer",
            )
        effective_batch_size = input_batch_size or 1
        try:
            input_batches = _chunk_inputs(inputs, effective_batch_size)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

        resolved_inputs[name] = inputs
        output_locations[name] = output_location

        if workflow_payload is not None:
            template_hash = _workflow_template_hash(workflow_payload, workflow_format)
            slice_start = 0
            for batch_idx, batch_inputs in enumerate(input_batches):
                graph_name = (
                    name
                    if len(input_batches) == 1
                    else f"{name}__slice_{batch_idx + 1}"
                )
                if graph_name in graph_specs:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                        detail=f"duplicate internal graph name: {graph_name}",
                    )
                slice_length, _ = _input_shape(batch_inputs)
                workflow_slices[graph_name] = WorkflowSliceMeta(
                    public_graph_name=name,
                    slice_index=batch_idx,
                    slice_start=slice_start,
                    slice_length=slice_length,
                    total_length=total_length,
                    template_hash=template_hash,
                    varying_input_keys=varying_input_keys,
                )
                logger.debug(
                    "Resolved inputs for %s: %s",
                    graph_name,
                    {key: list(vals) for key, vals in batch_inputs.items()},
                )
                _dispatch_workflow_to_graph_specs(
                    workflow_format="native" if is_dynamic else workflow_format,
                    workflow_payload=workflow_payload,
                    batch_inputs=batch_inputs,
                    graph_name=graph_name,
                    graph_specs=graph_specs,
                    idx=idx,
                    parser_scope=name,
                )
                slice_start += slice_length

            logger.info(
                "Prepared workflow '%s' into %d slice(s) with batch size %d",
                name,
                len(input_batches),
                effective_batch_size,
            )

    server = LumilakeServer.get_started_instance()
    graphs: dict[str, CompiledGraph] = {}
    if graph_specs:
        try:
            graphs = server.parse_query(graph_specs)
        except (ValueError, KeyError, RuntimeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Graph compilation failed: {exc}",
            ) from exc
        runtime_graphs = _validate_runtime_graphs(server, graphs)
        _validate_output_row_counts(graphs, workflow_slices, runtime_graphs)
        if (
            hardware is not None
            and hardware.gpu == 0
            and _any_graph_requires_gpu(server, graphs)
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=_GPU_ZERO_CONFLICT,
            )
        _validate_row_count_slice_span(
            runtime_graphs,
            {
                name: [
                    meta
                    for slice_name, meta in workflow_slices.items()
                    if meta.public_graph_name == workflow_slices[name].public_graph_name
                ]
                for name in graphs
            },
        )

    if is_dynamic and dynamic_spec is not None:
        _validate_dynamic_submission(resolved_inputs)

    record = JobRecord(
        job_id=job_id,
        status="pending",
        submitted_at=_now(),
        inputs=resolved_inputs,
        output_location=output_locations,
        seed=_submitted_job_seed(graph_specs, dynamic_spec),
        org_id=principal.org_id,
        user_id=principal.external_id,
        progress=JobProgress(),
        lumid_job_id=(
            str(submit_request.lumid_job.job_id)
            if submit_request.lumid_job is not None
            else None
        ),
        store=store_records,
        reuse=reuse_records,
    )

    async with jobs_lock:
        jobs[job_id] = record
    await asyncio.to_thread(_job_storage.save, record)
    await register_resource(
        principal,
        ResourceKind.JOB,
        job_id,
        {"workflow_count": len(entries), "status": record.status},
        hook_logger,
    )
    if data_credential is not None:
        server.runtime_manager.set_data_credential(job_id, data_credential)

    if is_dynamic and dynamic_spec is not None:
        name = next(iter(resolved_inputs))
        symbols = list(resolved_inputs[name].get(INPUT_NODE_ID, []))
        effective_location = output_locations[name]
        task = asyncio.create_task(
            _run_dynamic_job(
                job_id,
                dynamic_spec,
                record,
                symbols,
                effective_location,
                priority,
                principal,
                get_runtime_token(request),
                str(getattr(request.state, "trace_id", job_id)),
                optimizer,
                hardware,
            )
        )
    else:
        task = asyncio.create_task(
            _run_job(
                job_id,
                graph_specs,
                workflow_slices,
                record,
                priority,
                principal,
                get_runtime_token(request),
                str(getattr(request.state, "trace_id", job_id)),
                optimizer,
                hardware,
                graphs,
                store=record.store,
                reuse=record.reuse,
            )
        )
    request.app.state.background_tasks.add(task)
    task.add_done_callback(request.app.state.background_tasks.discard)
    return {"ok": True, "data": {"job_id": job_id, "status": record.status}}


@router.get(
    "/jobs",
    summary="List jobs",
    description="List jobs with pagination and optional status filters.",
    response_description="Paginated job list.",
    status_code=status.HTTP_200_OK,
    response_model=JobListResponse,
)
async def list_jobs(
    request: Request,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    principal: PrincipalContext = Depends(authenticate_request),
    status_filter: list[str] | None = Query(
        default=None,
        alias="status",
        description=(
            "Optional status filters (repeat query key). "
            "Allowed values: pending, running, completed, failed, cancelled."
        ),
    ),
) -> dict[str, Any]:
    hook_logger = request.app.state.logger
    allowed = set(JOB_STATUS_VALUES)
    statuses = set(status_filter or [])
    invalid = sorted(status for status in statuses if status not in allowed)
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"invalid status filters: {', '.join(invalid)}",
        )

    await require_permission(
        principal,
        ResourceKind.JOB,
        None,
        ResourceAction.READ,
        hook_logger,
    )
    accessible_job_ids = await resolve_accessible_ids(
        principal,
        ResourceKind.JOB,
        ResourceAction.READ,
        hook_logger,
    )
    items, total = await asyncio.to_thread(
        _job_storage.list_summaries,
        org_id=principal.org_id,
        user_id=None,
        job_ids=accessible_job_ids,
        statuses=statuses or None,
        page=page,
        page_size=page_size,
    )
    total_pages = (total + page_size - 1) // page_size if total else 0
    return {
        "ok": True,
        "data": {
            "items": [item.model_dump(mode="json") for item in items],
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": total_pages,
        },
    }


@router.get(
    "/jobs/{job_id}",
    summary="Get job status",
    description="Fetch job status metadata.",
    response_description="Job status metadata.",
    status_code=status.HTTP_200_OK,
    response_model=JobStatusResponse,
    openapi_extra={
        "responses": {
            "404": {"description": "Job not found"},
        },
    },
)
async def get_job(
    job_id: str,
    request: Request,
    principal: PrincipalContext = Depends(authenticate_request),
) -> dict[str, Any]:
    hook_logger = request.app.state.logger
    record = await _load_authorized_job_record(
        job_id,
        principal,
        ResourceAction.READ,
        hook_logger,
    )

    data = asdict(record)
    data.pop("progress", None)
    data.pop("result", None)
    return {"ok": True, "data": data}


@router.post(
    "/jobs/{job_id}/cancel",
    summary="Cancel a job",
    description="Request cancellation for a pending or running job.",
    response_description="Job cancellation result.",
    status_code=status.HTTP_200_OK,
    response_model=JobCancelResponse,
    openapi_extra={
        "responses": {
            "404": {"description": "Job not found"},
            "409": {"description": "Job already finished"},
        },
    },
)
async def cancel_job(
    job_id: str,
    request: Request,
    principal: PrincipalContext = Depends(authenticate_request),
) -> dict[str, Any]:
    hook_logger = request.app.state.logger
    record = await _load_authorized_job_record(
        job_id,
        principal,
        ResourceAction.CANCEL,
        hook_logger,
    )

    server = LumilakeServer.get_instance()
    async with jobs_lock:
        if record.status in TERMINAL_JOB_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=JobAlreadyFinishedDetail(
                    message="job already finished",
                    status=record.status,
                    job_id=job_id,
                ).model_dump(),
            )
        _attach_dispatches_and_task_ids(record, server, job_id)
        record.status = "cancelled"
        if not record.error:
            record.error = "cancelled by user"
        record.finished_at = _now()
    await asyncio.to_thread(_job_storage.save, record)

    _release_output_locations(record)

    if server.is_started:
        try:
            await server.cancel_request(job_id)
        except Exception:
            logger.warning(
                "Failed to cancel job %s in runtime backend", job_id, exc_info=True
            )

    for child_id in list(record.child_job_ids):
        async with jobs_lock:
            child = jobs.get(child_id)
            if child is None or child.status in TERMINAL_JOB_STATUSES:
                continue
            _attach_dispatches_and_task_ids(child, server, child_id)
            child.status = "cancelled"
            if not child.error:
                child.error = "cancelled by parent"
            child.finished_at = _now()
        await asyncio.to_thread(_job_storage.save, child)
        if server.is_started:
            try:
                await server.cancel_request(child_id)
            except Exception as exc:
                async with jobs_lock:
                    child.status = "failed"
                    child.error = f"cancellation failed: {exc}"
                    child.finished_at = _now()
                await asyncio.to_thread(_job_storage.save, child)
                logger.warning(
                    "Failed to cancel child %s in runtime backend",
                    child_id,
                    exc_info=True,
                )

    return {"ok": True, "data": {"job_id": job_id, "status": record.status}}


@router.get(
    "/jobs/{job_id}/progress",
    summary="Get job progress",
    description=(
        "Fetch job progress details (available while job is pending/running and after"
        " completion)."
    ),
    response_description="Job progress payload.",
    status_code=status.HTTP_200_OK,
    response_model=JobProgressResponse,
    openapi_extra={
        "responses": {
            "404": {"description": "Job not found"},
        },
    },
)
async def get_job_progress(
    job_id: str,
    request: Request,
    principal: PrincipalContext = Depends(authenticate_request),
) -> dict[str, Any]:
    hook_logger = request.app.state.logger
    record = await _load_authorized_job_record(
        job_id,
        principal,
        ResourceAction.READ,
        hook_logger,
    )

    if record.status == "cancelled":
        cancelled_progress = record.progress.model_copy(deep=True)
        return {
            "ok": True,
            "data": {
                "job_id": job_id,
                "progress": cancelled_progress.model_dump(by_alias=True),
            },
        }

    server = LumilakeServer.get_started_instance()
    runtime_status = await server.get_request_status(job_id)
    if runtime_status is not None:
        progress_model = record.progress.model_copy(deep=True)
        progress_model.apply_status(runtime_status)
        needs_save = False
        async with jobs_lock:
            if record.progress != progress_model:
                record.progress = progress_model
                needs_save = True
        if needs_save:
            await asyncio.to_thread(_job_storage.save, record)

    if (
        record.status not in TERMINAL_JOB_STATUSES
        or not record.terminal_usage_finalized
    ):
        # ``trace_ids`` and ``job_task_ids`` are persisted only once the job
        # finishes, so a job failed by startup recovery has none to read.
        task_ids_by_workflow = record.job_task_ids or server.task_ids_for_request(
            job_id
        )
        workflow_ids = list(
            dict.fromkeys([*_job_workflow_ids(record), *task_ids_by_workflow])
        )
        terminal = record.status in TERMINAL_JOB_STATUSES
        # A finished job is read only for its own tasks: without task
        # attribution a workflow can hold other jobs' tasks, and a sum over
        # them would be finalized as this job's usage.
        recompute = not terminal or (bool(workflow_ids) and bool(task_ids_by_workflow))
        finalize = terminal and recompute
        if recompute:
            fm = flowmesh_for(request)
            try:
                computed = await _compute_job_usage(
                    fm,
                    workflow_ids,
                    hook_logger,
                    task_ids_by_workflow=task_ids_by_workflow or None,
                )
            except HTTPException as exc:
                if not terminal or exc.status_code != status.HTTP_502_BAD_GATEWAY:
                    raise
                hook_logger.warning(
                    "Failed to read usage of a finished job; serving the stored usage",
                    exc_info=True,
                )
                computed = None
                finalize = False
        needs_save = False
        async with jobs_lock:
            if not record.terminal_usage_finalized:
                if recompute and (not terminal or finalize):
                    if record.progress.usage != computed:
                        record.progress.usage = computed
                        needs_save = True
                if finalize:
                    record.terminal_usage_finalized = True
                    needs_save = True
        if needs_save:
            await asyncio.to_thread(_job_storage.save, record)

    return {
        "ok": True,
        "data": {
            "job_id": job_id,
            "progress": record.progress.model_dump(by_alias=True),
        },
    }


@router.get(
    "/jobs/{job_id}/result",
    summary="Get job result",
    description="Fetch job result for a completed job (returns 409 if not completed).",
    response_description="Job result payload.",
    status_code=status.HTTP_200_OK,
    response_model=JobResultResponse,
    openapi_extra={
        "responses": {
            "404": {"description": "Job not found"},
            "409": {"description": "Job not finished yet"},
        },
    },
)
async def get_job_result(
    job_id: str,
    request: Request,
    principal: PrincipalContext = Depends(authenticate_request),
) -> dict[str, Any]:
    hook_logger = request.app.state.logger
    record = await _load_authorized_job_record(
        job_id,
        principal,
        ResourceAction.READ,
        hook_logger,
    )

    if record.status == "cancelled":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="job cancelled",
        )
    if record.status not in {"completed", "failed"} or record.result is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="job not finished yet",
        )
    try:
        result_model = LumilakeResponse.model_validate(record.result)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"Stored result is malformed: {exc.error_count()} validation error(s)"
            ),
        ) from exc
    return {
        "ok": True,
        "data": {
            "job_id": job_id,
            "result": result_model,
        },
    }


@router.get(
    "/jobs/{job_id}/lineage",
    summary="Get a record's lineage",
    description=(
        "Walk the stored records at the requested op and round back through the"
        " records they were computed from. A record is followed by the records it"
        " read, and a record several of them read is listed once. Each entry names"
        " the job, round, task and worker that produced it."
    ),
    response_description="Record lineage payload.",
    status_code=status.HTTP_200_OK,
    response_model=JobLineageResponse,
    openapi_extra={
        "responses": {
            "404": {"description": "Job not found, or the record was not stored."},
        },
    },
)
async def get_job_lineage(
    job_id: str,
    request: Request,
    op: str = Query(description="Logical op id the record belongs to."),
    record: str | None = Query(
        default=None, description="Record key; omit for an op stored whole."
    ),
    round_number: int | None = Query(
        default=None,
        alias="round",
        description="Semantic round; defaults to the newest round stored.",
    ),
    principal: PrincipalContext = Depends(authenticate_request),
) -> dict[str, Any]:
    await _load_authorized_job_record(
        job_id,
        principal,
        ResourceAction.READ,
        request.app.state.logger,
    )
    payload = build_lineage_payload(
        _job_storage,
        job_id=job_id,
        op=op,
        record=record,
        round_number=round_number,
    )
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="record not found in the store; submit the job with 'store: true'",
        )
    return {"ok": True, "data": payload}


@router.get(
    "/jobs/{job_id}/inputs",
    summary="Get job inputs",
    description="Fetch job inputs payload.",
    response_description="Job inputs payload.",
    status_code=status.HTTP_200_OK,
    response_model=JobInputsResponse,
    openapi_extra={
        "responses": {
            "404": {"description": "Job not found"},
        },
    },
)
async def get_job_inputs(
    job_id: str,
    request: Request,
    principal: PrincipalContext = Depends(authenticate_request),
) -> dict[str, Any]:
    hook_logger = request.app.state.logger
    record = await _load_authorized_job_record(
        job_id,
        principal,
        ResourceAction.READ,
        hook_logger,
    )

    return {"ok": True, "data": {"job_id": job_id, "inputs": record.inputs}}


@router.get(
    "/jobs/{job_id}/artifact",
    summary="Download job artifact",
    description="Download a stored artifact referenced by the job result.",
    response_description="Artifact file stream.",
    status_code=status.HTTP_200_OK,
    openapi_extra={
        "responses": {
            "404": {"description": "Job or artifact not found"},
            "409": {"description": "Job not finished yet"},
        },
    },
)
async def get_job_artifact(
    job_id: str,
    request: Request,
    artifact_path: str = Query(
        ...,
        alias="path",
        description="Artifact path to download (as shown in results).",
    ),
    principal: PrincipalContext = Depends(authenticate_request),
) -> Response:
    hook_logger = request.app.state.logger
    record = await _load_authorized_job_record(
        job_id,
        principal,
        ResourceAction.READ,
        hook_logger,
    )

    if record.status == "cancelled":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="job cancelled",
        )
    if record.status not in {"completed", "failed"} or record.result is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="job not finished yet",
        )

    requested_path = _normalize_artifact_path(artifact_path)
    result_payload = (
        record.result.model_dump()
        if isinstance(record.result, LumilakeResponse)
        else record.result
    )
    available = _collect_artifact_uris(result_payload)
    if requested_path not in available:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="artifact not found"
        )
    filename = _artifact_name_from_uri(requested_path)
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="artifact path is invalid",
        )
    await require_permission(
        principal,
        ResourceKind.ARTIFACT,
        f"{job_id}/{filename}",
        ResourceAction.READ,
        hook_logger,
    )

    try:
        data, content_type = await asyncio.to_thread(
            _job_storage.get_artifact, job_id, filename
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="artifact not found"
        ) from exc

    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    return Response(content=data, media_type=content_type, headers=headers)


class JobWorkflowInfo(BaseModel):
    workflow_id: str = Field(description="FlowMesh workflow identifier.")
    status: str = Field(description="FlowMesh workflow status.")
    submitted_at: str | None = Field(
        default=None, description="ISO timestamp when the workflow was submitted."
    )
    task_count: int | None = Field(
        default=None, description="Total number of tasks in the workflow."
    )
    succeeded_count: int | None = Field(
        default=None, description="Number of succeeded tasks."
    )
    failed_count: int | None = Field(
        default=None, description="Number of failed tasks."
    )
    usage: WorkflowUsage | None = Field(
        default=None, description="Token usage summed over the workflow's task results."
    )


class JobWorkflowsPayload(BaseModel):
    job_id: str = Field(description="Job identifier.")
    workflows: list[JobWorkflowInfo] = Field(
        default_factory=list,
        description="FlowMesh workflows associated with the job.",
    )


class JobWorkflowsResponse(BaseModel):
    ok: bool = Field(description="Whether the request succeeded.")
    data: JobWorkflowsPayload = Field(description="Job workflows payload.")


class LogEventPayload(LogEvent):
    model_config = ConfigDict(from_attributes=True)


class LogEntryPayload(BaseModel):
    cursor: str = Field(description="Opaque pagination cursor for this entry.")
    event: LogEventPayload = Field(description="Structured log event fields.")


class LogQueryPayload(BaseModel):
    job_id: str = Field(description="Job identifier.")
    workflow_id: str = Field(description="FlowMesh workflow identifier.")
    entries: list[LogEntryPayload] = Field(
        default_factory=list,
        description="Log entries returned for this page, oldest-first.",
    )
    next_cursor: str | None = Field(
        default=None,
        description="Cursor to pass as ``after`` to fetch newer entries.",
    )
    prev_cursor: str | None = Field(
        default=None,
        description="Cursor to pass as ``before`` to fetch older entries.",
    )


class JobWorkflowLogsResponse(BaseModel):
    ok: bool = Field(description="Whether the request succeeded.")
    data: LogQueryPayload = Field(description="Workflow log query payload.")


def _job_workflow_ids(record: JobRecord) -> list[str]:
    return [trace_id for trace_id in record.trace_ids if trace_id]


_NO_USAGE_RESULT_TYPES: tuple[type[Any], ...] = (
    EchoResult,
    SSHResult,
    ServeResult,
    DataProfilingResult,
    DataRetrievalResult,
    PythonResult,
)


class _UnknownUsage:
    pass


_UNKNOWN_USAGE = _UnknownUsage()


def _task_usage_from_result(
    result: AnyExecutorResult,
) -> WorkflowUsage | None | _UnknownUsage:
    """Map one task result to its usage, ``None`` when it made no model call."""
    if isinstance(result, APIResult):
        if result.usage_summary is None:
            return _UNKNOWN_USAGE
        return WorkflowUsage(
            prompt_tokens=result.usage_summary.prompt_tokens,
            completion_tokens=result.usage_summary.completion_tokens,
            reasoning_tokens=result.usage_summary.reasoning_tokens,
            calls=result.usage_summary.calls,
            retries=result.usage_summary.retries,
            truncated_calls=result.usage_summary.truncated_calls,
            wall_sec=result.usage_summary.wall_sec,
        )
    if isinstance(result, InferenceResult):
        if not isinstance(result.usage, GenerationUsage):
            return _UNKNOWN_USAGE
        return _inference_usage(result)
    if isinstance(result, ClassificationResult):
        return _classification_usage(result)
    if isinstance(result, _NO_USAGE_RESULT_TYPES):
        return None
    if _is_skipped_task(result):
        return None
    return _UNKNOWN_USAGE


def _classification_usage(
    result: ClassificationResult,
) -> WorkflowUsage | _UnknownUsage:
    """Map a classification result's pooling usage; the pass generates no
    completion tokens."""
    usage = result.usage
    if usage is None:
        return _UNKNOWN_USAGE
    return WorkflowUsage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=0,
        reasoning_tokens=0,
        calls=usage.num_requests,
        retries=0,
        truncated_calls=0,
        wall_sec=usage.latency_sec,
    )


def _is_skipped_task(result: AnyExecutorResult) -> bool:
    """Whether a result is a condition-skipped task's bare executor result,
    the only skip signal ``GET /results/{id}`` exposes."""
    return type(result) is BaseExecutorResult and not (result.__pydantic_extra__ or {})


def _inference_usage(result: InferenceResult) -> WorkflowUsage:
    """Map an inference result; a merged parent's usage is the batch total, so
    subtract the children's shares, which are fetched on their own."""
    usage = result.usage
    prompt = usage.prompt_tokens
    completion = usage.completion_tokens
    calls = usage.num_requests
    wall_sec = usage.latency_sec
    for child in result.children.values():
        if not isinstance(child, InferenceResult):
            continue
        child_usage = child.usage
        if not isinstance(child_usage, GenerationUsage):
            continue
        prompt -= child_usage.prompt_tokens
        completion -= child_usage.completion_tokens
        calls -= child_usage.num_requests
        wall_sec -= child_usage.latency_sec
    return WorkflowUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        reasoning_tokens=0,
        calls=calls,
        retries=0,
        truncated_calls=0,
        wall_sec=wall_sec,
    )


async def _fetch_workflow_usage(
    fm: AsyncFlowMesh,
    workflow: Workflow,
    owned_task_ids: set[str] | None,
    logger: Logger,
) -> WorkflowUsage | None:
    """Sum usage over a workflow's completed task results that belong to the
    job, or ``None`` when any is unavailable. Raises NotFoundError for a
    missing task result.

    ``owned_task_ids`` restricts the summed tasks to the ones this job's
    graphs mapped to after dedup; ``None`` keeps every completed task (jobs
    dispatched before per-job task attribution)."""
    if owned_task_ids is None:
        completed = workflow.completed_tasks
    else:
        completed = [
            task_id for task_id in workflow.completed_tasks if task_id in owned_task_ids
        ]
    results = await _fetch_task_results(fm, completed, logger)
    contributions: list[WorkflowUsage] = []
    for task_id, result in results:
        contribution = _task_usage_from_result(result)
        if isinstance(contribution, _UnknownUsage):
            logger.warning(
                "Task %s usage unavailable at job total time; storing null",
                task_id,
            )
            return None
        if contribution is not None:
            contributions.append(contribution)
    return _sum_usage(contributions)


async def _fetch_task_results(
    fm: AsyncFlowMesh, task_ids: list[str], logger: Logger
) -> list[tuple[str, AnyExecutorResult]]:
    """Fetch each task's result concurrently with a small bound."""
    semaphore = asyncio.Semaphore(8)

    async def _fetch(task_id: str) -> tuple[str, AnyExecutorResult]:
        async with semaphore:
            try:
                result = await fm.results.retrieve(task_id)
            except NotFoundError:
                raise
            except AuthenticationError as exc:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="upstream authentication failed",
                ) from exc
            except (APIError, FlowMeshConnectionError, httpx.TransportError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="upstream task result fetch failed",
                ) from exc
            except ValidationError as exc:
                logger.exception(
                    "FlowMesh task %s returned a malformed result", task_id
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="upstream task result malformed",
                ) from exc
            return task_id, result

    return await asyncio.gather(*(_fetch(t) for t in task_ids))


def _sum_usage(usages: list[WorkflowUsage]) -> WorkflowUsage:
    return WorkflowUsage(
        prompt_tokens=sum(u.prompt_tokens for u in usages),
        completion_tokens=sum(u.completion_tokens for u in usages),
        reasoning_tokens=sum(u.reasoning_tokens for u in usages),
        calls=sum(u.calls for u in usages),
        retries=sum(u.retries for u in usages),
        truncated_calls=sum(u.truncated_calls for u in usages),
        wall_sec=sum(u.wall_sec for u in usages),
    )


async def _compute_job_usage(
    fm: AsyncFlowMesh,
    workflow_ids: list[str],
    logger: Logger,
    task_ids_by_workflow: dict[str, list[str]] | None = None,
) -> WorkflowUsage | None:
    """Sum usage over the workflows, or ``None`` when any is unavailable.

    ``task_ids_by_workflow`` restricts each workflow's summed tasks to the
    job's own tasks; when absent, every completed task counts (jobs dispatched
    before per-job task attribution)."""
    usages: list[WorkflowUsage] = []
    for workflow_id in workflow_ids:
        owned = (
            set(task_ids_by_workflow[workflow_id])
            if task_ids_by_workflow is not None and workflow_id in task_ids_by_workflow
            else None
        )
        try:
            workflow = await fm.workflows.retrieve(workflow_id)
        except NotFoundError:
            usage = None
        except AuthenticationError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="upstream authentication failed",
            ) from exc
        except (APIError, FlowMeshConnectionError, httpx.TransportError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="upstream workflow usage fetch failed",
            ) from exc
        else:
            try:
                usage = await _fetch_workflow_usage(fm, workflow, owned, logger)
            except NotFoundError:
                usage = None
        if usage is None:
            logger.warning(
                "Workflow %s usage unavailable at job total time; storing null",
                workflow_id,
            )
            return None
        usages.append(usage)
    return _sum_usage(usages)


async def _persist_terminal_usage(
    record: JobRecord, fm: AsyncFlowMesh, logger: Logger
) -> None:
    """Persist the summed usage onto a terminal job's progress; ``None`` when
    it cannot be read, never a partial sum. A record a progress read already
    finalized keeps that usage if this read fails."""
    try:
        computed = await _compute_job_usage(
            fm,
            _job_workflow_ids(record),
            logger,
            task_ids_by_workflow=record.job_task_ids or None,
        )
    except HTTPException:
        logger.exception(
            "Failed to read workflow usage at terminal time; storing null job usage"
        )
        computed = None
    async with jobs_lock:
        if (
            computed is None
            and record.terminal_usage_finalized
            and record.progress.usage is not None
        ):
            return
        record.progress.usage = computed
        record.terminal_usage_finalized = True


@router.get(
    "/jobs/{job_id}/workflows",
    summary="List FlowMesh workflows for a job",
    description=(
        "List the FlowMesh workflow IDs associated with this job (one per "
        "execution batch). Calls ``flowmesh.workflows.retrieve`` for each "
        "workflow id stored on the job record to fetch current status."
    ),
    response_description="Job workflows payload.",
    status_code=status.HTTP_200_OK,
    response_model=JobWorkflowsResponse,
    openapi_extra={
        "responses": {
            "404": {"description": "Job not found"},
            "502": {"description": "Upstream FlowMesh enumeration failed"},
        },
    },
)
async def list_job_workflows(
    job_id: str,
    request: Request,
    principal: PrincipalContext = Depends(authenticate_request),
) -> dict[str, Any]:
    """List FlowMesh workflows for a job.

    Upstream error mapping: auth → 401, not found → skipped (per workflow),
    other API errors → 502.
    """
    hook_logger = request.app.state.logger
    record = await _load_authorized_job_record(
        job_id,
        principal,
        ResourceAction.READ,
        hook_logger,
    )
    workflow_ids = _job_workflow_ids(record)
    if not workflow_ids:
        return {"ok": True, "data": {"job_id": job_id, "workflows": []}}

    fm = flowmesh_for(request)
    collected: list[JobWorkflowInfo] = []
    for workflow_id in workflow_ids:
        try:
            wf = await fm.workflows.retrieve(workflow_id)
        except NotFoundError:
            continue
        except AuthenticationError as exc:
            request.app.state.logger.exception(
                "FlowMesh workflows.retrieve auth failed for workflow %s", workflow_id
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="upstream authentication failed",
            ) from exc
        except (APIError, FlowMeshConnectionError, httpx.TransportError) as exc:
            request.app.state.logger.exception(
                "FlowMesh workflows.retrieve failed for workflow %s", workflow_id
            )
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="upstream workflow enumeration failed",
            ) from exc
        try:
            owned = (
                set(record.job_task_ids[workflow_id])
                if workflow_id in record.job_task_ids
                else None
            )
            usage_model = await _fetch_workflow_usage(fm, wf, owned, hook_logger)
        except NotFoundError:
            usage_model = None
        collected.append(
            JobWorkflowInfo(
                workflow_id=workflow_id,
                status=str(wf.status),
                submitted_at=wf.submitted_at,
                task_count=len(wf.task_ids),
                succeeded_count=len(wf.completed_tasks),
                failed_count=len(wf.failed_tasks),
                usage=usage_model,
            )
        )
    return {
        "ok": True,
        "data": {
            "job_id": job_id,
            "workflows": [w.model_dump() for w in collected],
        },
    }


@router.get(
    "/jobs/{job_id}/workflows/{workflow_id}/logs",
    summary="Query logs for a FlowMesh workflow",
    description=(
        "Fetch one page of logs for a FlowMesh workflow associated with the job. "
        "Cursor pagination: pass ``after`` to fetch newer entries, ``before`` "
        "to fetch older ones."
    ),
    response_description="Workflow log query payload.",
    status_code=status.HTTP_200_OK,
    response_model=JobWorkflowLogsResponse,
    openapi_extra={
        "responses": {
            "404": {"description": "Job or workflow not found"},
            "502": {"description": "Upstream FlowMesh log fetch failed"},
        },
    },
)
async def get_job_workflow_logs(
    job_id: str,
    workflow_id: str,
    request: Request,
    limit: int = Query(default=200, ge=1, le=1000),
    before: str | None = Query(default=None),
    after: str | None = Query(default=None),
    principal: PrincipalContext = Depends(authenticate_request),
) -> dict[str, Any]:
    """Fetch one page of logs for a FlowMesh workflow.

    Upstream error mapping: auth → 401, not found → 404, other API errors → 502.
    """
    hook_logger = request.app.state.logger
    record = await _load_authorized_job_record(
        job_id,
        principal,
        ResourceAction.READ,
        hook_logger,
    )
    if workflow_id not in set(_job_workflow_ids(record)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow '{workflow_id}' not found in job '{job_id}'.",
        )
    fm = flowmesh_for(request)
    try:
        response = await fm.workflows.get_logs(
            workflow_id,
            limit=limit,
            before=before,
            after=after,
        )
    except NotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"FlowMesh log stream for workflow '{workflow_id}' not found. "
                "FlowMesh holds workflow logs as a Redis stream that expires "
                "LOG_STREAM_TTL_SEC after the workflow closes; the workflow "
                "may have produced no log events, or the stream has aged out."
            ),
        ) from exc
    except AuthenticationError as exc:
        request.app.state.logger.exception(
            "FlowMesh workflows.get_logs auth failed for workflow %s", workflow_id
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="upstream authentication failed",
        ) from exc
    except APIError as exc:
        request.app.state.logger.exception(
            "FlowMesh workflows.get_logs failed for workflow %s", workflow_id
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="upstream workflow log fetch failed",
        ) from exc
    entries = [
        LogEntryPayload(
            cursor=entry.cursor,
            event=LogEventPayload.model_validate(entry.event),
        )
        for entry in response.entries
    ]
    payload = LogQueryPayload(
        job_id=job_id,
        workflow_id=workflow_id,
        entries=entries,
        next_cursor=response.next_cursor,
        prev_cursor=response.prev_cursor,
    )
    return {"ok": True, "data": payload.model_dump()}


@router.get(
    "/jobs/{job_id}/workflows/{workflow_id}/logs/stream",
    summary="Stream logs for a FlowMesh workflow",
    description=(
        "SSE pass-through for streaming logs from a FlowMesh workflow "
        "associated with the job. Pass ``cursor`` to resume from a position."
    ),
    status_code=status.HTTP_200_OK,
    openapi_extra={
        "responses": {
            "404": {"description": "Job or workflow not found"},
            "502": {"description": "Upstream FlowMesh stream failed"},
        },
    },
)
async def stream_job_workflow_logs(
    job_id: str,
    workflow_id: str,
    request: Request,
    cursor: str | None = Query(default=None),
    principal: PrincipalContext = Depends(authenticate_request),
) -> StreamingResponse:
    """Stream logs for a FlowMesh workflow as SSE.

    Ownership check happens before opening the upstream stream. On upstream
    error mid-stream an SSE error event is emitted and the stream closes.
    """
    hook_logger = request.app.state.logger
    record = await _load_authorized_job_record(
        job_id,
        principal,
        ResourceAction.READ,
        hook_logger,
    )
    if workflow_id not in set(_job_workflow_ids(record)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow '{workflow_id}' not found in job '{job_id}'.",
        )
    fm = flowmesh_for(request)

    async def _generate() -> AsyncIterator[str]:
        try:
            async for entry in fm.workflows.stream_logs(workflow_id, cursor=cursor):
                data = json.dumps(
                    LogEntryPayload(
                        cursor=entry.cursor,
                        event=LogEventPayload.model_validate(entry.event),
                    ).model_dump()
                )
                yield f"data: {data}\n\n"
        except NotFoundError:
            request.app.state.logger.exception(
                "FlowMesh workflows.stream_logs error for workflow %s", workflow_id
            )
            yield (
                "event: error\n"
                + "data: "
                + json.dumps(
                    {
                        "kind": "stream_error",
                        "code": "NotFoundError",
                        "message": "FlowMesh log stream ended (not found or expired).",
                    }
                )
                + "\n\n"
            )
        except AuthenticationError:
            request.app.state.logger.exception(
                "FlowMesh workflows.stream_logs error for workflow %s", workflow_id
            )
            yield (
                "event: error\n"
                + "data: "
                + json.dumps(
                    {
                        "kind": "stream_error",
                        "code": "AuthenticationError",
                        "message": "Upstream authentication failed.",
                    }
                )
                + "\n\n"
            )
        except APIError:
            request.app.state.logger.exception(
                "FlowMesh workflows.stream_logs error for workflow %s", workflow_id
            )
            yield (
                "event: error\n"
                + "data: "
                + json.dumps(
                    {
                        "kind": "stream_error",
                        "code": "APIError",
                        "message": "Upstream stream error.",
                    }
                )
                + "\n\n"
            )

    return StreamingResponse(_generate(), media_type="text/event-stream")


@router.get(
    "/jobs/{job_id}/workflows/{workflow_id}/logs/download",
    summary="Download per-task archived logs for a FlowMesh workflow",
    description=(
        "Download per-task archived log files as a tar archive. "
        "Each task that has archived logs contributes one ``<task_id>-logs.jsonl`` "
        "file. Tasks whose archive returns 404 are skipped silently. "
        "Returns an empty tar if no tasks had archived logs."
    ),
    status_code=status.HTTP_200_OK,
    openapi_extra={
        "responses": {
            "404": {"description": "Job or workflow not found"},
            "401": {"description": "Upstream authentication failed"},
            "502": {"description": "Upstream FlowMesh archive fetch failed"},
        },
    },
)
async def download_job_workflow_logs(
    job_id: str,
    workflow_id: str,
    request: Request,
    principal: PrincipalContext = Depends(authenticate_request),
) -> Response:
    """Download per-task archived logs for a FlowMesh workflow as a tar archive.

    Ownership check: ``workflow_id`` must be in ``record.trace_ids``.
    Per-task 404s are skipped; non-404 upstream errors map to 401/502.
    Returns an empty tar (zero members) when all task archives are missing.
    """
    hook_logger = request.app.state.logger
    record = await _load_authorized_job_record(
        job_id,
        principal,
        ResourceAction.READ,
        hook_logger,
    )
    if workflow_id not in set(_job_workflow_ids(record)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow '{workflow_id}' not found in job '{job_id}'.",
        )
    fm = flowmesh_for(request)
    try:
        workflow = await fm.workflows.retrieve(workflow_id)
    except NotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow '{workflow_id}' not found in FlowMesh.",
        ) from exc
    except AuthenticationError as exc:
        request.app.state.logger.exception(
            "FlowMesh auth failed retrieving workflow %s for log download", workflow_id
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="upstream authentication failed",
        ) from exc
    except APIError as exc:
        request.app.state.logger.exception(
            "FlowMesh API error retrieving workflow %s for log download", workflow_id
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="upstream workflow fetch failed",
        ) from exc

    task_ids: list[str] = list(workflow.task_ids)

    spool_max_bytes = envs.LUMILAKE_LOG_DOWNLOAD_SPOOL_MAX_MB * 1024 * 1024
    spool = tempfile.SpooledTemporaryFile(max_size=spool_max_bytes)
    try:
        with tarfile.open(fileobj=spool, mode="w") as tf:
            for task_id in task_ids:
                try:
                    member_name = _safe_tar_name(task_id)
                except ValueError:
                    request.app.state.logger.warning(
                        "Skipping task_id unsafe for tar member: %r", task_id
                    )
                    continue
                safe_task_id = urlquote(task_id, safe="")
                try:
                    resp = await fm._request_raw("GET", f"/results/{safe_task_id}/logs")
                except NotFoundError:
                    continue
                except AuthenticationError as exc:
                    request.app.state.logger.exception(
                        "FlowMesh auth error fetching archived logs for task %s",
                        task_id,
                    )
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="upstream authentication failed",
                    ) from exc
                except APIError as exc:
                    request.app.state.logger.exception(
                        "FlowMesh API error fetching archived logs for task %s",
                        task_id,
                    )
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail="upstream log archive fetch failed",
                    ) from exc
                data = resp.content
                info = tarfile.TarInfo(name=member_name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    except BaseException:
        spool.close()
        raise
    spool.seek(0)

    async def _stream_archive() -> AsyncIterator[bytes]:
        try:
            chunk_size = 64 * 1024
            while True:
                chunk = spool.read(chunk_size)
                if not chunk:
                    break
                yield chunk
        finally:
            spool.close()

    return StreamingResponse(
        _stream_archive(),
        media_type="application/x-tar",
        headers={
            "Content-Disposition": f'attachment; filename="{workflow_id}-logs.tar"',
        },
    )
