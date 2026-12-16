"""Record-reuse identity, projections, admission and job report."""

import hashlib
import json
import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from lumilake_server import data_specs as ds
from lumilake_server.parser import keyed_seed
from lumilake_server.runtime.runtime_ops import RuntimeOp

MEMO_MOUNT_ENV = "LUMILAKE_MEMO_MOUNT"
IMAGE_DIGEST = r"^(?:@)?sha256:[0-9a-f]{64}$"
COMMIT = r"^[0-9a-f]{40}$"
_J: dict[str, Any] = {
    "ensure_ascii": False,
    "separators": (",", ":"),
    "allow_nan": False,
}


class MemoKind(StrEnum):
    PYTHON = "python_step"
    MODEL = "model_op"


class ReuseIneligible(StrEnum):
    DISABLED = "reuse_disabled"
    API = "api_task"
    RETRIEVAL = "retrieval"
    EMBEDDING = "embedding"
    UNSEEDED = "unseeded_sampling"
    KEYED_SEED = "keyed_seed_function"
    AGGREGATE = "aggregate_table"
    UNPINNED = "unpinned_revision"
    UNSUPPORTED = "unsupported_op"
    UNSUPPORTED_INPUT = "unsupported_input"
    UNAVAILABLE_VERSION = "unavailable_version"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MemoFingerprint(_M):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: MemoKind
    runtime_version: str = Field(pattern=r"^[0-9][0-9A-Za-z._+-]*$")
    image_digest: str = Field(pattern=IMAGE_DIGEST)
    semantic: str


class UnitReceipt(_M):
    key: str
    disposition: str


class Origin(_M):
    job_id: str
    workflow_id: str
    task_id: str
    unit_index: int = Field(ge=0)


class OpReuse(_M):
    op: str
    positions_served: int = 0
    positions_computed: int = 0
    unique_keys_computed: int = 0
    engine_calls: int = 0
    ineligible: list[ReuseIneligible] = []
    clashes: list[str] = []
    served: dict[int, Origin] = {}
    reuse_unavailable: str | None = None


class JobReuse(_M):
    ops: list[OpReuse] = []


R = ReuseIneligible


def encode(value: object) -> str:
    return json.dumps(value, **_J)


def semantic_digest(fields: object) -> str:
    text = json.dumps(fields, sort_keys=True, **_J)
    return hashlib.sha256(text.encode()).hexdigest()


def unit_key(fp: MemoFingerprint, unit_input: object) -> str:
    body = semantic_digest(fp.model_dump(mode="json")) + encode(unit_input)
    return hashlib.sha256(body.encode()).hexdigest()


def _py_fields(spec: ds.PythonData) -> list[object]:
    inc = {"mode", "by", "on_fail", "on_empty", "parse", "template", "join"}
    policy = spec.model_dump(mode="json", include=inc)
    policy["mode"] = (spec.mode or ds.PythonMode.ROW).value
    if spec.join is not None:
        policy["join"] = spec.join.model_dump(mode="json", exclude={"node"})
    slot = {"kind", "path", "role", "flatten", "grouped", "whole"}
    slots = [e.model_dump(mode="json", include=slot) for e in spec.plan]
    code = hashlib.sha256((spec.code or "").encode()).hexdigest()
    return [spec.fn_name, code, policy, slots]


def _model_fields(node: RuntimeOp) -> list[object]:
    spec = node.data_spec
    inf = {k: v for k, v in node.inference_spec.items() if k != "seed"}
    flat = isinstance(spec, ds.DataFrame)
    multi = (inf.get("n") or 1) > 1
    shape = ("rowwise_samples" if multi else "rowwise") if flat else "completion"
    slots: dict[str, int] = {}
    bindings = []
    for col in (spec.columns if isinstance(spec, ds.DataFrame) else []):
        slot = None if col.node is None else slots.setdefault(col.node, len(slots))
        bindings.append([col.label, slot, col.path])
    msgs = spec.messages if isinstance(spec, ds.DataFrame) else None
    template = [m.model_dump(mode="json") for m in msgs] if msgs else None
    return [node.model_spec, inf, template, bindings, shape, node.output_enforcement]


def python_fingerprint(node: RuntimeOp, v: str, image: str) -> MemoFingerprint:
    spec = node.data_spec
    if not isinstance(spec, ds.PythonData):
        raise ValueError("python fingerprint needs PythonData")
    semantic = semantic_digest(_py_fields(spec))
    return MemoFingerprint(
        kind=MemoKind.PYTHON, runtime_version=v, image_digest=image, semantic=semantic
    )


def model_fingerprint(node: RuntimeOp, v: str, image: str) -> MemoFingerprint:
    semantic = semantic_digest(_model_fields(node))
    return MemoFingerprint(
        kind=MemoKind.MODEL, runtime_version=v, image_digest=image, semantic=semantic
    )


_SEEDS = frozenset({keyed_seed.SEED_FN_NAME, keyed_seed.SAMPLE_FN_NAME})
_BLOCKED = {"api": R.API, ds.RETRIEVAL_TASK_TYPE: R.RETRIEVAL, "embedding": R.EMBEDDING}


def _flat(items: object) -> bool:
    return isinstance(items, list) and not any(
        isinstance(x, (list, dict)) for x in items
    )


def _col(col: Any, deps: tuple[str, ...], proof: set) -> bool:
    data = col.data
    if data is None:
        return col.node in deps and (col.node, col.path) in proof
    flat = isinstance(data, ds.ListData) and not (data.grouped or data.node)
    return flat and _flat(data.items)


def eligibility(
    node: RuntimeOp,
    reuse: bool,
    ver: str | None,
    image: str | None,
    proven: tuple[tuple[str | None, str | None], ...] = (),
) -> R | None:
    """Why ``node`` is not memoized, or ``None`` when it may be."""
    if not reuse:
        return R.DISABLED
    if not (ver and ver != "unknown" and image):
        return R.UNAVAILABLE_VERSION
    if re.fullmatch(IMAGE_DIGEST, image) is None:
        return R.UNAVAILABLE_VERSION
    if node.task_type in _BLOCKED:
        return _BLOCKED[node.task_type]
    spec, proof = node.data_spec, set(proven)
    if node.task_type == ds.PYTHON_TASK_TYPE:
        if not isinstance(spec, ds.PythonData):
            return R.UNSUPPORTED
        return R.KEYED_SEED if spec.fn_name in _SEEDS else None
    if node.task_type != "inference":
        return R.UNSUPPORTED
    if node.backend == "api":
        return R.API
    if isinstance(spec, ds.GraphTemplateData):
        return R.AGGREGATE
    src = node.model_spec.get("source", {})
    if re.fullmatch(COMMIT, str(src.get("revision", ""))) is None:
        return R.UNPINNED
    if isinstance(spec, ds.DataFrame):
        cols = spec.columns
        ok = bool(cols) and all(_col(c, node.dependencies, proof) for c in cols)
    elif isinstance(spec, ds.ListData) and not spec.grouped:
        ok = _flat(spec.items) if spec.node is None else (spec.node, spec.path) in proof
    else:
        ok = False
    if not ok:
        return R.UNSUPPORTED_INPUT
    seeds = spec.seeds if isinstance(spec, ds.DataFrame) else None
    seed = node.inference_spec.get("seed")
    seeded = isinstance(seed, int) and not isinstance(seed, bool)
    seeded = seeded or isinstance(seeds, ds.NodeRead)
    seeded = seeded or (isinstance(seeds, list) and any(s is not None for s in seeds))
    beams = node.inference_spec.get("num_beams")
    temp = node.inference_spec.get("temperature")
    if (beams is None or beams <= 1) and temp != 0 and not seeded:
        return R.UNSEEDED
    return None
