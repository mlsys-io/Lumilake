"""Standalone Python steps: a LambdaOp that no LLM consumes.

A LambdaOp that is an output, or feeds only other LambdaOps, runs as its own
FlowMesh ``python`` task in a per-task container.
"""

import hashlib
import inspect
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

from lumilake import envs
from lumilake_server.data_specs import (
    PYTHON_TASK_TYPE,
    SEED_ROLE,
    ColumnPlanEntry,
    ExpandOnEmpty,
    ParseSpec,
    PlanKind,
    PythonData,
    PythonMode,
    ReduceOnFail,
)
from lumilake_server.ops.util_ops import UNSEEDED_MODES
from lumilake_server.runtime import join_step, lambda_task_helpers
from lumilake_server.runtime.scripts.render import program, render
from lumilake_server.utils import lambda_runtime
from lumilake_server.utils.lumid_data_client import encode_blob_key

TASK_RUNTIME_MOUNT = "/mnt/blobs/lumilake-runtime.py"
TASK_RUNTIME_MODULE = "lumilake_runtime"
LITERAL_INLINE_MAX_BYTES = 1024
LITERAL_MOUNT_ROOT = "/mnt/blobs/literals"

WHOLE_RESULT_MODES = frozenset({PythonMode.LIST, PythonMode.EXPAND, PythonMode.REDUCE})
WHOLE_RESULT_LAMBDA_WORDS = "a list, expand or reduce Lambda"
BACKEND = "python"
DEFAULT_TIMEOUT_SECONDS = 600
MAX_BLOBS_PER_TASK = 16
MAX_CHAIN_CODE_BYTES = 256 * 1024
MAX_CHAIN_TIMEOUT_SECONDS = 3600

_WRAPPER_PROGRAMS = {
    PythonMode.ROW: "wrapper_row",
    PythonMode.LIST: "wrapper_list",
    PythonMode.ALIGNED: "wrapper_aligned",
    PythonMode.EXPAND: "wrapper_expand",
    PythonMode.REDUCE: "wrapper_reduce",
}

# Column plan entries: a stage reads an upstream node, a literal carries values.
ColumnPlan = list[ColumnPlanEntry]


def plan_json(plan: ColumnPlan) -> str:
    """A plan as the JSON the generated task code embeds."""
    return json.dumps([entry.model_dump(exclude_none=True) for entry in plan])


@dataclass(frozen=True)
class PublishedBlob:
    key: str
    object_name: str
    body: bytes
    content_type: str
    sha256: str
    mount_path: str


def flatten_source(node_id: str, plan: ColumnPlan, template: str) -> str:
    """The python-task code for a flatten step: one rendered prompt per image."""
    return render(
        program("flatten_task"),
        {
            "__OP_ID__": node_id,
            "__MODULE__": TASK_RUNTIME_MODULE,
            "__MOUNT__": TASK_RUNTIME_MOUNT,
            "__PLAN__": plan_json(plan),
            "__TEMPLATE__": template,
        },
    )


def flatten_step_source(node_id: str, plan: ColumnPlan) -> str:
    """The python-task code for expanding a grouped upstream column to one
    value per row."""
    return render(
        program("flatten_step_task"),
        {
            "__OP_ID__": node_id,
            "__MODULE__": TASK_RUNTIME_MODULE,
            "__MOUNT__": TASK_RUNTIME_MOUNT,
            "__PLAN__": plan_json(plan),
        },
    )


def pairs_source(node_id: str, plan: ColumnPlan) -> str:
    """The python-task code for reshaping query and candidate columns to pairs."""
    return render(
        program("pairs_task"),
        {
            "__OP_ID__": node_id,
            "__MODULE__": TASK_RUNTIME_MODULE,
            "__MOUNT__": TASK_RUNTIME_MOUNT,
            "__PLAN__": plan_json(plan),
        },
    )


def regroup_source(node_id: str, plan: ColumnPlan) -> str:
    """The python-task code for a regroup step: outputs back to one item per
    symbol."""
    return render(
        program("regroup_task"),
        {
            "__OP_ID__": node_id,
            "__MODULE__": TASK_RUNTIME_MODULE,
            "__MOUNT__": TASK_RUNTIME_MOUNT,
            "__PLAN__": plan_json(plan),
        },
    )


@cache
def runtime_blob() -> PublishedBlob:
    """The worker-side runtime source mounted by every generated task."""
    body = (
        inspect.getsource(lambda_runtime)
        + "\n\n"
        + inspect.getsource(lambda_task_helpers)
    ).encode("utf-8")
    digest = hashlib.sha256(body).hexdigest()
    key = f"lambda-runtime/{digest}.py"
    return PublishedBlob(
        key=key,
        object_name=key,
        body=body,
        content_type="text/x-python",
        sha256=digest,
        mount_path=TASK_RUNTIME_MOUNT,
    )


def literal_blob(entry: ColumnPlanEntry) -> PublishedBlob | None:
    """The mounted blob for one literal entry, or None when it stays inline."""
    encoded = json.dumps(entry.values, ensure_ascii=False).encode("utf-8")
    if len(encoded) <= LITERAL_INLINE_MAX_BYTES:
        return None
    digest = hashlib.sha256(encoded).hexdigest()
    key = f"literals/{digest}.json"
    return PublishedBlob(
        key=key,
        object_name=key,
        body=encoded,
        content_type="application/json",
        sha256=digest,
        mount_path=f"{LITERAL_MOUNT_ROOT}/{digest}.json",
    )


def literal_blobs(plan: ColumnPlan) -> dict[str, PublishedBlob]:
    """Content-addressed JSON blobs for literal payloads above the inline cutoff."""
    blobs: dict[str, PublishedBlob] = {}
    for entry in plan:
        if entry.kind is not PlanKind.LITERAL:
            continue
        blob = literal_blob(entry)
        if blob is not None:
            blobs[blob.key] = blob
    return blobs


def blob_url(object_name: str) -> str:
    base = envs.LUMID_DATA_WORKER_URL or envs.LUMID_DATA_URL
    if not base:
        raise RuntimeError("LUMID_DATA_URL is required for LambdaOp task blobs")
    return f"{base.rstrip('/')}/blobs/{encode_blob_key(object_name)}"


def resolve_plan(
    plan: ColumnPlan,
    published: Mapping[str, PublishedBlob],
) -> tuple[ColumnPlan, list[PublishedBlob]]:
    """Return a final plan with large literals mounted, plus its blobs.

    Every entry that resolves to the same digest points at one shared mount,
    because FlowMesh rejects a task spec that mounts a path twice.
    """
    task_plan = [entry.model_copy() for entry in plan]
    mounts: dict[str, PublishedBlob] = {}
    for entry in task_plan:
        if entry.kind is not PlanKind.LITERAL:
            continue
        blob = literal_blob(entry)
        if blob is None:
            continue
        blob = published[blob.key]
        entry.values = None
        entry.file = blob.mount_path
        mounts[blob.key] = blob
    task_blobs = list(mounts.values())
    if len(task_blobs) + 1 > MAX_BLOBS_PER_TASK:
        raise ValueError(
            f"python step mounts {len(task_blobs) + 1} blobs, above the FlowMesh"
            f" limit of {MAX_BLOBS_PER_TASK} per task"
        )
    return task_plan, task_blobs


def _blob_entry(blob: PublishedBlob) -> dict[str, Any]:
    token = envs.LUMID_DATA_TOKEN
    if not token:
        raise RuntimeError("LUMID_DATA_TOKEN is required for LambdaOp task blobs")
    return {
        "url": blob_url(blob.object_name),
        "sha256": blob.sha256,
        "headers": {"Authorization": f"Bearer {token}"},
        "mountPath": blob.mount_path,
    }


def parse_source(op_id: str, plan: ColumnPlan, parse_spec: ParseSpec) -> str:
    """The python-task code for a ParseOp: one parsed record per row."""
    return render(
        program("parse_task"),
        {
            "__OP_ID__": op_id,
            "__MODULE__": TASK_RUNTIME_MODULE,
            "__MOUNT__": TASK_RUNTIME_MOUNT,
            "__PLAN__": plan_json(plan),
            "__PARSER__": json.dumps(
                {"op": op_id, **parse_spec.model_dump(exclude_none=True)}
            ),
        },
    )


def wrapper_source(
    op_id: str,
    fn_name: str,
    user_code: str,
    plan: ColumnPlan,
    on_fail: ReduceOnFail,
    on_empty: ExpandOnEmpty,
    mode: PythonMode = PythonMode.ROW,
    by: str | None = None,
) -> str:
    """The python-task code for one standalone LambdaOp, seeded or not."""
    program_name = _WRAPPER_PROGRAMS[mode]
    slots: dict[str, Any] = {
        "__OP_ID__": op_id,
        "__MODULE__": TASK_RUNTIME_MODULE,
        "__MOUNT__": TASK_RUNTIME_MOUNT,
        "__CODE__": user_code,
        "__FN_NAME__": fn_name,
        "__PLAN__": plan_json(plan),
    }
    if mode not in UNSEEDED_MODES:
        slots["__SEED_ROLE__"] = SEED_ROLE
    if mode is PythonMode.REDUCE:
        slots["__BY__"] = by
        slots["__ON_FAIL__"] = on_fail.value
    elif mode is PythonMode.EXPAND:
        slots["__ON_EMPTY__"] = on_empty.value
    return render(program(program_name), slots)


def _required[T](value: T | None, field: str, mode: PythonMode) -> T:
    """A field a python step of ``mode`` must carry."""
    if value is None:
        raise ValueError(f"a {mode.value}-mode python step requires {field!r}")
    return value


def step_code(
    node_id: str,
    data_spec: PythonData,
    plan: ColumnPlan,
) -> str:
    """The program text of one standalone python step over its resolved plan."""
    mode = data_spec.mode or PythonMode.ROW
    if mode is PythonMode.JOIN:
        return join_step.join_source(
            node_id,
            _required(data_spec.join, "join", mode),
            plan,
            TASK_RUNTIME_MOUNT,
        )
    if mode is PythonMode.FLATTEN:
        return flatten_source(
            node_id, plan, _required(data_spec.template, "template", mode)
        )
    if mode is PythonMode.REGROUP:
        return regroup_source(node_id, plan)
    if mode is PythonMode.PAIRS:
        return pairs_source(node_id, plan)
    if mode is PythonMode.FLATTEN_STEP:
        return flatten_step_source(node_id, plan)
    if mode is PythonMode.PARSE:
        return parse_source(node_id, plan, _required(data_spec.parse, "parse", mode))
    return wrapper_source(
        node_id,
        _required(data_spec.fn_name, "fn_name", mode),
        _required(data_spec.code, "code", mode),
        plan,
        data_spec.on_fail,
        data_spec.on_empty,
        mode,
        data_spec.by,
    )


def chain_source(members: Sequence[tuple[str, str]]) -> str:
    """The program text of a fused chain from ``(node_id, member_code)`` pairs."""
    return render(
        program("chain_task"),
        {
            "__MEMBERS__": [{"node": node, "code": code} for node, code in members],
            "__MODULE__": TASK_RUNTIME_MODULE,
            "__MOUNT__": TASK_RUNTIME_MOUNT,
        },
    )


def batch_source(lanes: Sequence[Sequence[tuple[str, str]]]) -> str:
    """The program text of a cross-question batch from per-lane member pairs."""
    return render(
        program("batch_task"),
        {
            "__LANES__": [
                [{"node": node, "code": code} for node, code in lane] for lane in lanes
            ],
            "__MODULE__": TASK_RUNTIME_MODULE,
            "__MOUNT__": TASK_RUNTIME_MOUNT,
        },
    )


def batch_spec(
    units: Sequence[Sequence[tuple[str, PythonData]]],
    published_blobs: Mapping[str, PublishedBlob],
) -> dict[str, Any]:
    """The FlowMesh ``python`` task spec for one cross-question batch.

    ``units`` lists each lane's ``(node_id, step)`` pairs, head first; the task
    takes the first lane's tail step's image, memory, GPU and cache and the
    summed default timeouts of every member. Every member reads its own plan.
    """
    lanes: list[list[tuple[str, str]]] = []
    mounts: dict[str, PublishedBlob] = {}
    stages: list[str] = []
    for unit in units:
        member_ids = {member_id for member_id, _ in unit}
        lane: list[tuple[str, str]] = []
        for member_id, step in unit:
            plan, resolved = resolve_plan(step.plan, published_blobs)
            for blob in resolved:
                mounts.setdefault(blob.key, blob)
            stages.extend(
                str(entry.node)
                for entry in plan
                if entry.kind is PlanKind.STAGE and entry.node not in member_ids
            )
            lane.append((member_id, step_code(member_id, step, plan)))
        lanes.append(lane)
    tail = units[0][-1][1]
    spec: dict[str, Any] = {
        "taskType": PYTHON_TASK_TYPE,
        "code": batch_source(lanes),
        "entrypoint": "main",
        "timeoutSeconds": sum(step.timeout_s for unit in units for _, step in unit),
    }
    if tail.image:
        spec["image"] = tail.image
    if tail.cache is not None:
        spec["cache"] = tail.cache
    runtime = published_blobs[runtime_blob().key]
    spec["blobs"] = [_blob_entry(runtime)] + [
        _blob_entry(blob) for blob in mounts.values()
    ]
    if stages:
        spec["inputs"] = [{"stage": stage} for stage in dict.fromkeys(stages)]
    hardware: dict[str, Any] = {}
    if tail.memory_mb is not None:
        hardware["memory"] = f"{tail.memory_mb}Mi"
    if tail.gpu is not None:
        hardware["gpu"] = tail.gpu.model_dump(exclude_none=True)
    if hardware:
        spec["resources"] = {"hardware": hardware}
    return spec


def flowmesh_spec(
    node_id: str,
    data_spec: PythonData,
    published_blobs: Mapping[str, PublishedBlob],
    members: Sequence[tuple[str, PythonData]] = (),
) -> dict[str, Any]:
    """The FlowMesh ``python`` task spec for a runtime python step or a chain.

    For a chain, ``members`` are its earlier steps, head first, and ``data_spec``
    is the tail step; the task takes the tail's image, memory, GPU and cache and
    the sum of member timeouts.
    """
    nodes = [*members, (node_id, data_spec)]
    member_ids = {member_id for member_id, _ in members}
    plans: list[ColumnPlan] = []
    mounts: dict[str, PublishedBlob] = {}
    stages: list[str] = []
    for member_id, step in nodes:
        plan, resolved = resolve_plan(step.plan, published_blobs)
        plans.append(plan)
        for blob in resolved:
            mounts.setdefault(blob.key, blob)
        stages.extend(
            str(entry.node)
            for entry in plan
            if entry.kind is PlanKind.STAGE and entry.node not in member_ids
        )
    if members:
        code = chain_source(
            [
                (member_id, step_code(member_id, step, plan))
                for (member_id, step), plan in zip(nodes, plans)
            ]
        )
    else:
        code = step_code(node_id, data_spec, plans[0])
    spec: dict[str, Any] = {
        "taskType": PYTHON_TASK_TYPE,
        "code": code,
        "entrypoint": "main",
        "timeoutSeconds": sum(step.timeout_s for _, step in nodes),
    }
    if data_spec.image:
        spec["image"] = data_spec.image
    if data_spec.cache is not None:
        spec["cache"] = data_spec.cache
    runtime = published_blobs[runtime_blob().key]
    spec["blobs"] = [_blob_entry(runtime)] + [
        _blob_entry(blob) for blob in mounts.values()
    ]
    if stages:
        spec["inputs"] = [{"stage": stage} for stage in dict.fromkeys(stages)]
    hardware: dict[str, Any] = {}
    if data_spec.memory_mb is not None:
        hardware["memory"] = f"{data_spec.memory_mb}Mi"
    if data_spec.gpu is not None:
        hardware["gpu"] = data_spec.gpu.model_dump(exclude_none=True)
    if hardware:
        spec["resources"] = {"hardware": hardware}
    return spec
