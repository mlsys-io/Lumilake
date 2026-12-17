"""Record-reuse identity, projections, admission and job report."""

from __future__ import annotations

import hashlib
import json
import re
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from lumilake_server import data_specs as ds
from lumilake_server.parser import keyed_seed
from lumilake_server.runtime.lambda_task_helpers import FAIL_KEY
from lumilake_server.runtime.sensitive import redact_sensitive

if TYPE_CHECKING:
    from lumilake_server.runtime.runtime_graph import RuntimeGraph
    from lumilake_server.runtime.runtime_ops import RuntimeOp

MEMO_MOUNT_ENV = "LUMILAKE_MEMO_MOUNT"
IMAGE_DIGEST = r"^(?:@)?sha256:[0-9a-f]{64}$"
COMMIT = r"^[0-9a-f]{40}$"
RUNTIME_VERSION = r"^[0-9][0-9A-Za-z._+-]*$"
VIEW_MAX_BYTES = 32 << 20
HELPERS = ("__memo", "__infer")
_J: Any = {"ensure_ascii": False, "separators": (",", ":"), "allow_nan": False}
_SEEDS = frozenset({keyed_seed.SEED_FN_NAME, keyed_seed.SAMPLE_FN_NAME})


class MemoKind(StrEnum):
    PYTHON = "python_step"
    MODEL = "model_op"


class ReuseDisposition(StrEnum):
    SERVED = "served"
    COMPUTED = "computed"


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
    MODEL_SHAPE = "unsupported_model_shape"
    UNAVAILABLE_VERSION = "unavailable_version"


_BLOCKED = {
    "api": ReuseIneligible.API,
    ds.RETRIEVAL_TASK_TYPE: ReuseIneligible.RETRIEVAL,
    "embedding": ReuseIneligible.EMBEDDING,
}


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MemoFingerprint(_M):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: MemoKind
    runtime_version: str = Field(pattern=RUNTIME_VERSION)
    image_digest: str = Field(pattern=IMAGE_DIGEST)
    semantic: str


class UnitReceipt(_M):
    key: str
    disposition: ReuseDisposition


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
    served: dict[str, Origin] = {}
    reuse_unavailable: str | None = None


class JobReuse(_M):
    ops: list[OpReuse] = []
    warning: str | None = None


def encode(value: object) -> str:
    return json.dumps(value, **_J)


def semantic_digest(fields: object) -> str:
    text = json.dumps(fields, sort_keys=True, **_J)
    return hashlib.sha256(text.encode()).hexdigest()


def unit_key(fp: MemoFingerprint, unit_input: object) -> str:
    body = semantic_digest(fp.model_dump(mode="json")) + encode(unit_input)
    return hashlib.sha256(body.encode()).hexdigest()


def _flat_input(spec: object, deps: tuple[str, ...], proof: set) -> bool:
    def flat(items: list[Any]) -> bool:
        return not any(isinstance(x, (list, dict)) for x in items)

    if isinstance(spec, ds.DataFrame):
        ok = bool(spec.columns)
        for col in spec.columns:
            data = col.data
            if data is None:
                ok = ok and col.node in deps and (col.node, col.path) in proof
            elif isinstance(data, ds.ListData) and not (data.grouped or data.node):
                items = data.items
                ok = ok and isinstance(items, list) and flat(items)
            else:
                ok = False
        return ok
    if isinstance(spec, ds.ListData) and not spec.grouped:
        if spec.node is not None:
            return (spec.node, spec.path) in proof
        return isinstance(spec.items, list) and flat(spec.items)
    return False


def eligibility(
    node: RuntimeOp,
    reuse: bool,
    ver: str | None,
    image: str | None,
    proven: tuple[tuple[str | None, str | None], ...] = (),
) -> ReuseIneligible | None:
    """Why ``node`` is not memoized, or ``None`` when it may be."""
    if not reuse:
        return ReuseIneligible.DISABLED
    if not (ver and image and re.fullmatch(RUNTIME_VERSION, ver)):
        return ReuseIneligible.UNAVAILABLE_VERSION
    if re.fullmatch(IMAGE_DIGEST, image) is None:
        return ReuseIneligible.UNAVAILABLE_VERSION
    if node.task_type in _BLOCKED:
        return _BLOCKED[node.task_type]
    spec, proof = node.data_spec, set(proven)
    if node.task_type == ds.PYTHON_TASK_TYPE:
        if not isinstance(spec, ds.PythonData):
            return ReuseIneligible.UNSUPPORTED
        return ReuseIneligible.KEYED_SEED if spec.fn_name in _SEEDS else None
    if node.task_type != "inference":
        return ReuseIneligible.UNSUPPORTED
    if node.backend == "api":
        return ReuseIneligible.API
    if isinstance(spec, ds.GraphTemplateData):
        return ReuseIneligible.AGGREGATE
    src = node.model_spec.get("source", {})
    if re.fullmatch(COMMIT, str(src.get("revision", ""))) is None:
        return ReuseIneligible.UNPINNED
    if not _flat_input(spec, node.dependencies, proof):
        return ReuseIneligible.UNSUPPORTED_INPUT
    beams = node.inference_spec.get("num_beams")
    temp = node.inference_spec.get("temperature")
    draws = (beams is None or beams <= 1) and temp != 0
    seeds = spec.seeds if isinstance(spec, ds.DataFrame) else None
    seed = node.inference_spec.get("seed")
    seeded = isinstance(seed, int) and not isinstance(seed, bool)
    seeded = seeded or isinstance(seeds, ds.NodeRead)
    seeded = seeded or (isinstance(seeds, list) and any(s is not None for s in seeds))
    return ReuseIneligible.UNSEEDED if draws and not seeded else None


def fingerprint(
    node: RuntimeOp,
    ver: str | None,
    image: str | None,
    proven: tuple[tuple[str | None, str | None], ...] = (),
) -> MemoFingerprint | ReuseIneligible:
    """The admitted fingerprint of ``node``, or why it is not memoized."""
    reason = eligibility(node, True, ver, image, proven)
    if reason is not None:
        return reason
    if ver is None or image is None:
        raise ValueError("admitted fingerprint needs a version and image")
    spec = node.data_spec
    if isinstance(spec, ds.PythonData):
        kind = MemoKind.PYTHON
        inc = {"mode", "by", "on_fail", "on_empty", "parse", "template", "join"}
        policy = spec.model_dump(mode="json", include=inc)
        policy["mode"] = (spec.mode or ds.PythonMode.ROW).value
        if spec.join is not None:
            policy["join"] = spec.join.model_dump(mode="json", exclude={"node"})
        slot = {"kind", "path", "role", "flatten", "grouped", "whole"}
        slots = [e.model_dump(mode="json", include=slot) for e in spec.plan]
        code = hashlib.sha256((spec.code or "").encode()).hexdigest()
        fields: list[Any] = [spec.fn_name, code, policy, slots]
    elif isinstance(spec, (ds.DataFrame, ds.ListData)):
        kind = MemoKind.MODEL
        inf = {k: val for k, val in node.inference_spec.items() if k != "seed"}
        if isinstance(spec, ds.DataFrame):
            shape = "rowwise_samples" if (inf.get("n") or 1) > 1 else "rowwise"
            slots_map: dict[str, int] = {}
            bindings = []
            for col in spec.columns:
                col_slot = (
                    None
                    if col.node is None
                    else slots_map.setdefault(col.node, len(slots_map))
                )
                bindings.append([col.label, col_slot, col.path])
            msgs = spec.messages
            template = [m.model_dump(mode="json") for m in msgs] if msgs else None
        else:
            shape, bindings, template = "completion", [], None
        fields = [
            node.model_spec,
            inf,
            template,
            bindings,
            shape,
            node.output_enforcement,
        ]
    else:
        raise ValueError("admitted op carries an unsupported data_spec")
    return MemoFingerprint(
        kind=kind,
        runtime_version=ver,
        image_digest=image,
        semantic=semantic_digest(fields),
    )


Scope = tuple[str, str]
Rows = dict[str, dict[str, tuple[bytes | None, str | None]]]


def fingerprint_id(fp: MemoFingerprint) -> str:
    return semantic_digest(fp.model_dump(mode="json"))


def logical_ops(graph: RuntimeGraph, node_id: str) -> list[str]:
    base = node_id.removesuffix(HELPERS[0]).removesuffix(HELPERS[1])
    return [op for op, ids in graph.dsl_to_runtime.items() if base in ids]


class ReuseState:
    def __init__(self, job_id: str, scope: Scope) -> None:
        self.job_id, self.scope = job_id, scope
        self.view: Rows = {}
        self.new: dict[tuple[str, str], tuple[bytes, Origin]] = {}
        self.blocked: set[tuple[str, str]] = set()
        self.ops: dict[str, OpReuse] = {}
        self.warning: str | None = None

    def op(self, name: str) -> OpReuse:
        return self.ops.setdefault(name, OpReuse(op=name))

    def off(self, graph: RuntimeGraph, node_id: str, why: str) -> None:
        for name in logical_ops(graph, node_id):
            self.op(name).reuse_unavailable = why

    def note(self, graph: RuntimeGraph) -> None:
        for name, ids in graph.dsl_to_runtime.items():
            why = {
                m for i in ids if isinstance(m := graph.nodes[i].memo, ReuseIneligible)
            }
            if why and not name.endswith(HELPERS):
                self.op(name).ineligible = sorted(why)

    def mount(self, fp: MemoFingerprint) -> bytes:
        fid = fingerprint_id(fp)
        live = {
            unit: json.loads(raw)
            for unit, (raw, _) in self.view.get(fid, {}).items()
            if raw is not None and (fid, unit) not in self.blocked
        }
        doc = {"fingerprint": fp.model_dump(mode="json"), "entries": live}
        return encode(doc).encode()

    def views(
        self, store: Any, readers: dict[str, MemoFingerprint]
    ) -> dict[str, bytes]:
        """Read the readers' rows into the frozen view, then mount one per reader."""
        ids = sorted({fingerprint_id(fp) for fp in readers.values()})
        for fid, rows in store.reuse_read(self.scope, ids, VIEW_MAX_BYTES).items():
            self.view.setdefault(fid, {}).update(rows)
        return {name: self.mount(fp) for name, fp in readers.items()}

    def collect(
        self,
        graph: RuntimeGraph,
        node_id: str,
        task_id: str,
        workflow_id: str,
        result: dict[str, Any],
    ) -> None:
        node = graph.nodes.get(node_id)
        body = result["value"] if isinstance(result.get("value"), dict) else result
        items, receipts = body.get("items"), body.get("receipts")
        if node is None or items is None:
            return
        ops = [self.op(name) for name in logical_ops(graph, node_id)]
        for op in ops:
            op.engine_calls += len(items) * node_id.endswith(HELPERS[1])
        spec, fp = node.data_spec, node.memo
        if receipts is None or not (
            isinstance(fp, MemoFingerprint) and isinstance(spec, ds.PythonData)
        ):
            return
        whole = (
            spec.memo.whole if spec.memo else spec.mode not in (None, ds.PythonMode.ROW)
        )
        every = list(range(len(items)))
        units = [every] if whole else [[i] for i in every]
        try:
            if len(receipts) != len(units):
                raise ValueError("receipt count")
            parsed = [UnitReceipt.model_validate(r) if r else None for r in receipts]
        except ValueError:
            return self.off(graph, node_id, "invalid receipts")
        fid, held = fingerprint_id(fp), self.view.get(fingerprint_id(fp), {})
        base = {"job_id": self.job_id, "workflow_id": workflow_id, "task_id": task_id}
        for at, receipt in zip(units, parsed):
            value = (
                items if whole else (row := items[at[0]]).get("value", row["output"])
            )
            key, raw = receipt.key if receipt else "", encode(value).encode()
            have, origin = held.get(key, (None, None))
            slot = (fid, key)
            known = self.new[slot][0] if slot in self.new else have
            clash = receipt is not None and known not in (None, raw)
            served = receipt and receipt.disposition is ReuseDisposition.SERVED
            hit = Origin.model_validate_json(origin) if served and origin else None
            ok = redact_sensitive(value) == value and FAIL_KEY not in raw.decode()
            fresh = bool(receipt and ok and not (served or clash or slot in self.new))
            if clash:
                self.blocked.add(slot)
            if fresh:
                self.new[slot] = (raw, Origin(**base, unit_index=min(at, default=0)))
            for op in ops:
                op.clashes += [key] * clash
                op.unique_keys_computed += fresh
                if hit and not clash:
                    op.served |= {f"{node_id}:{n}": hit for n in at}
                    op.positions_served += len(at)
                else:
                    op.positions_computed += len(at)

    def delta(self) -> list[tuple[str, str, bytes | None, str | None]]:
        rows = [
            (*slot, raw, where.model_dump_json())
            for slot, (raw, where) in self.new.items()
            if slot not in self.blocked
        ]
        return rows + [(*slot, None, None) for slot in self.blocked]

    def report(self) -> JobReuse:
        return JobReuse(ops=list(self.ops.values()), warning=self.warning)
