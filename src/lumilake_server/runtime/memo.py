"""Record-reuse identity, projections, admission and job report."""

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Annotated, Any, NamedTuple

from pydantic import Field, JsonValue, TypeAdapter, ValidationError

from lumilake_server import data_specs as ds
from lumilake_server.parser import keyed_seed
from lumilake_server.runtime.lambda_task_helpers import _result_body, is_credential
from lumilake_server.runtime.memo_types import (
    IMAGE_DIGEST,
    RUNTIME_VERSION,
    JobReuse,
    MemoFingerprint,
    MemoKind,
    NodePathRead,
    OpReuse,
    Origin,
    ReuseDisposition,
    ReuseIneligible,
    Rows,
    Scope,
    StoredRow,
    StoredValue,
    UnitReceipt,
)
from lumilake_server.runtime.runtime_graph.graph import RuntimeGraph
from lumilake_server.runtime.runtime_ops import RuntimeOp
from lumilake_server.runtime.sensitive import has_structural_secret
from lumilake_server.utils.job_storage import JobStorage

COMMIT = r"^[0-9a-f]{40}$"
VIEW_MAX_BYTES = 32 << 20
HELPERS = ("__memo", "__infer")
_JSON_SEPARATORS = (",", ":")
_PINNED_REVISION: TypeAdapter[str] = TypeAdapter(Annotated[str, Field(pattern=COMMIT)])
_SEEDS = frozenset({keyed_seed.SEED_FN_NAME, keyed_seed.SAMPLE_FN_NAME})


_BLOCKED = {
    "api": ReuseIneligible.API,
    ds.RETRIEVAL_TASK_TYPE: ReuseIneligible.RETRIEVAL,
    "embedding": ReuseIneligible.EMBEDDING,
}


class UnitSlot(NamedTuple):
    fingerprint: str
    key: str


def encode(value: JsonValue) -> str:
    return json.dumps(
        value, ensure_ascii=False, separators=_JSON_SEPARATORS, allow_nan=False
    )


def semantic_digest(fields: JsonValue) -> str:
    text = json.dumps(
        fields,
        sort_keys=True,
        ensure_ascii=False,
        separators=_JSON_SEPARATORS,
        allow_nan=False,
    )
    return hashlib.sha256(text.encode()).hexdigest()


def _scalar_items(items: list[Any]) -> bool:
    return not any(isinstance(item, (list, dict)) for item in items)


def _flat_input(
    spec: ds.DataSpecModel, dependencies: tuple[str, ...], proof: set[NodePathRead]
) -> bool:
    if isinstance(spec, ds.DataFrame):
        admitted = bool(spec.columns)
        for column in spec.columns:
            data = column.data
            if data is None:
                reads_proven = NodePathRead(column.node, column.path) in proof
                admitted = admitted and column.node in dependencies and reads_proven
            elif isinstance(data, ds.ListData) and not (data.grouped or data.node):
                literal = isinstance(data.items, list) and _scalar_items(data.items)
                admitted = admitted and literal
            else:
                admitted = False
        return admitted
    if isinstance(spec, ds.ListData) and not spec.grouped:
        if spec.node is not None:
            return NodePathRead(spec.node, spec.path) in proof
        return isinstance(spec.items, list) and _scalar_items(spec.items)
    return False


def eligibility(
    node: RuntimeOp,
    runtime_version: str | None,
    image: str | None,
    proven: Sequence[NodePathRead] = (),
) -> ReuseIneligible | None:
    """Why ``node`` is not memoized, or ``None`` when it may be."""
    if not (
        runtime_version and image and re.fullmatch(RUNTIME_VERSION, runtime_version)
    ):
        return ReuseIneligible.UNAVAILABLE_VERSION
    if re.fullmatch(IMAGE_DIGEST, image) is None:
        return ReuseIneligible.UNAVAILABLE_VERSION
    if node.task_type in _BLOCKED:
        return _BLOCKED[node.task_type]
    spec = node.data_spec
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
    source = node.model_spec.get("source", {})
    try:
        _PINNED_REVISION.validate_python(source.get("revision"))
    except ValidationError:
        return ReuseIneligible.UNPINNED
    if not _flat_input(spec, node.dependencies, set(proven)):
        return ReuseIneligible.UNSUPPORTED_INPUT
    beams = node.inference_spec.get("num_beams")
    temperature = node.inference_spec.get("temperature")
    draws = (beams is None or beams <= 1) and temperature != 0
    row_seeds = spec.seeds if isinstance(spec, ds.DataFrame) else None
    op_seed = node.inference_spec.get("seed")
    seeded = isinstance(op_seed, int) and not isinstance(op_seed, bool)
    if isinstance(row_seeds, ds.NodeRead):
        seeded = True
    if isinstance(row_seeds, list) and any(seed is not None for seed in row_seeds):
        seeded = True
    return ReuseIneligible.UNSEEDED if draws and not seeded else None


def fingerprint(
    node: RuntimeOp,
    runtime_version: str | None,
    image: str | None,
    proven: Sequence[NodePathRead] = (),
) -> MemoFingerprint | ReuseIneligible:
    """The admitted fingerprint of ``node``, or why it is not memoized."""
    reason = eligibility(node, runtime_version, image, proven)
    if reason is not None or runtime_version is None or image is None:
        return reason or ReuseIneligible.UNAVAILABLE_VERSION
    spec = node.data_spec
    if isinstance(spec, ds.PythonData):
        kind = MemoKind.PYTHON
        policy_fields = {
            "mode",
            "by",
            "on_fail",
            "on_empty",
            "parse",
            "template",
            "join",
        }
        policy = spec.model_dump(mode="json", include=policy_fields)
        policy["mode"] = (spec.mode or ds.PythonMode.ROW).value
        if spec.join is not None:
            policy["join"] = spec.join.model_dump(mode="json", exclude={"node"})
        slot_fields = {"kind", "path", "role", "flatten", "grouped", "whole"}
        slots = [
            entry.model_dump(mode="json", include=slot_fields) for entry in spec.plan
        ]
        code = hashlib.sha256((spec.code or "").encode()).hexdigest()
        fields: list[Any] = [spec.fn_name, code, policy, slots]
    elif isinstance(spec, (ds.DataFrame, ds.ListData)):
        kind = MemoKind.MODEL
        inference = {
            key: value for key, value in node.inference_spec.items() if key != "seed"
        }
        template: list[dict[str, Any]] | None = None
        bindings: list[list[str | int | None]] = []
        if isinstance(spec, ds.DataFrame):
            samples = (inference.get("n") or 1) > 1
            shape = "rowwise_samples" if samples else "rowwise"
            upstream_slots: dict[str, int] = {}
            for column in spec.columns:
                column_slot = None
                if column.node is not None:
                    column_slot = upstream_slots.setdefault(
                        column.node, len(upstream_slots)
                    )
                bindings.append([column.label, column_slot, column.path])
            if spec.messages:
                template = [
                    message.model_dump(mode="json") for message in spec.messages
                ]
        else:
            shape = "completion"
        fields = [
            node.model_spec,
            inference,
            template,
            bindings,
            shape,
            node.output_enforcement,
        ]
    else:
        raise ValueError("admitted op carries an unsupported data_spec")
    return MemoFingerprint(
        kind=kind,
        runtime_version=runtime_version,
        image_digest=image,
        semantic=semantic_digest(fields),
    )


def fingerprint_id(memo_fingerprint: MemoFingerprint) -> str:
    return semantic_digest(memo_fingerprint.model_dump(mode="json"))


def logical_ops(graph: RuntimeGraph, node_id: str) -> list[str]:
    lookup_suffix, infer_suffix = HELPERS
    base = node_id.removesuffix(lookup_suffix).removesuffix(infer_suffix)
    return [op for op, ids in graph.dsl_to_runtime.items() if base in ids]


class ReuseState:
    """What one job read from and wants to add to the reuse store."""

    def __init__(self, job_id: str, scope: Scope) -> None:
        self.job_id = job_id
        self.scope = scope
        self.view: Rows = {}
        self.new: dict[UnitSlot, tuple[bytes, Origin]] = {}
        self.blocked: set[UnitSlot] = set()
        self.ops: dict[str, OpReuse] = {}
        self.warning: str | None = None

    def op(self, name: str) -> OpReuse:
        return self.ops.setdefault(name, OpReuse(op=name))

    def off(self, graph: RuntimeGraph, node_id: str, why: str) -> None:
        for name in logical_ops(graph, node_id):
            self.op(name).reuse_unavailable = why

    def partial(self, graph: RuntimeGraph, node_id: str, why: str) -> None:
        for name in logical_ops(graph, node_id):
            self.op(name).reuse_partial = why

    def note(self, graph: RuntimeGraph) -> None:
        for name, node_ids in graph.dsl_to_runtime.items():
            reasons: set[ReuseIneligible] = set()
            for node_id in node_ids:
                reason = graph.nodes[node_id].memo
                if isinstance(reason, ReuseIneligible):
                    reasons.add(reason)
            if reasons and not name.endswith(HELPERS):
                self.op(name).ineligible = sorted(reasons)

    def mount(self, memo_fingerprint: MemoFingerprint) -> bytes:
        digest = fingerprint_id(memo_fingerprint)
        live = {}
        for unit, stored in self.view.get(digest, {}).items():
            if stored.value is not None and UnitSlot(digest, unit) not in self.blocked:
                live[unit] = json.loads(stored.value)
        document: JsonValue = {
            "fingerprint": memo_fingerprint.model_dump(mode="json"),
            "entries": live,
        }
        return encode(document).encode()

    def views(
        self,
        store: JobStorage,
        readers: dict[str, MemoFingerprint],
        graph: RuntimeGraph | None = None,
    ) -> dict[str, bytes]:
        """Read each reader's rows into its own view, then mount one per reader.

        A reader whose rows exceed the byte cap still gets the rows that fit,
        newest first; its logical ops carry ``reuse_partial`` (or
        ``reuse_unavailable`` when nothing fit). The other readers keep all
        their rows.
        """
        digests = sorted({fingerprint_id(reader) for reader in readers.values()})
        stored, omitted = store.reuse_read_each(self.scope, digests, VIEW_MAX_BYTES)
        for digest, rows in stored.items():
            self.view.setdefault(digest, {}).update(rows)
        if graph is not None:
            for name, reader in readers.items():
                digest = fingerprint_id(reader)
                if digest not in omitted:
                    continue
                if stored.get(digest):
                    self.partial(graph, name, f"views partial: {omitted[digest]}")
                else:
                    self.off(graph, name, f"views unavailable: {omitted[digest]}")
        return {name: self.mount(reader) for name, reader in readers.items()}

    def collect(
        self,
        graph: RuntimeGraph,
        node_id: str,
        task_id: str,
        workflow_id: str,
        result: dict[str, Any],
    ) -> None:
        node = graph.nodes.get(node_id)
        body = _result_body(result)
        items, receipts = body.get("items"), body.get("receipts")
        if node is None or items is None:
            return
        ops = [self.op(name) for name in logical_ops(graph, node_id)]
        if node_id.endswith(HELPERS[1]):
            row_mode = isinstance(node.data_spec, ds.DataFrame)
            prompts = sum(len(item["output"]) if row_mode else 1 for item in items)
            for op in ops:
                op.engine_calls += prompts
        spec, memo_fingerprint = node.data_spec, node.memo
        if receipts is None or not isinstance(memo_fingerprint, MemoFingerprint):
            return
        if not isinstance(spec, ds.PythonData):
            return
        if spec.memo:
            whole = spec.memo.whole
        else:
            whole = spec.mode not in (None, ds.PythonMode.ROW)
        positions = list(range(len(items)))
        units = [positions] if whole else [[position] for position in positions]
        try:
            if len(receipts) != len(units):
                raise ValueError("receipt count")
            unit_receipts = [
                UnitReceipt.model_validate(raw_receipt) if raw_receipt else None
                for raw_receipt in receipts
            ]
        except ValueError:
            self.off(graph, node_id, "invalid receipts")
            return
        digest = fingerprint_id(memo_fingerprint)
        held = self.view.get(digest, {})
        for unit_positions, receipt in zip(units, unit_receipts):
            if whole:
                value = items
            else:
                item = items[unit_positions[0]]
                value = item.get("value", item["output"])
            key = receipt.key if receipt else ""
            raw = encode(value).encode()
            stored = held.get(key, StoredValue(None, None))
            slot = UnitSlot(digest, key)
            known = self.new[slot][0] if slot in self.new else stored.value
            clash = receipt is not None and known not in (None, raw)
            served = (
                receipt is not None and receipt.disposition == ReuseDisposition.SERVED
            )
            origin = None
            if served and stored.origin:
                origin = Origin.model_validate_json(stored.origin)
            storable = not has_structural_secret(value)
            storable = storable and not is_credential(raw.decode())
            fresh = (
                receipt is not None
                and storable
                and not (served or clash or slot in self.new)
            )
            if clash:
                self.blocked.add(slot)
            if fresh:
                self.new[slot] = (
                    raw,
                    Origin(
                        job_id=self.job_id,
                        workflow_id=workflow_id,
                        task_id=task_id,
                        unit_index=min(unit_positions, default=0),
                    ),
                )
            for op in ops:
                if clash:
                    op.clashes.append(key)
                if fresh:
                    op.unique_keys_computed += 1
                if origin and not clash:
                    for position in unit_positions:
                        op.served[f"{node_id}:{position}"] = origin
                    op.positions_served += len(unit_positions)
                else:
                    op.positions_computed += len(unit_positions)

    def delta(self) -> list[StoredRow]:
        rows = []
        for slot, (raw, origin) in self.new.items():
            if slot not in self.blocked:
                row = StoredRow(
                    slot.fingerprint, slot.key, raw, origin.model_dump_json()
                )
                rows.append(row)
        for slot in self.blocked:
            rows.append(StoredRow(slot.fingerprint, slot.key, None, None))
        return rows

    def report(self) -> JobReuse:
        return JobReuse(ops=list(self.ops.values()), warning=self.warning)
