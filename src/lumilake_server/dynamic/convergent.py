"""Server-owned convergence for an opt-in convergent ``RepeatOp``."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lumilake_server.ops import entries
from lumilake_server.parser import constructs
from lumilake_server.parser.common import ParsedGraph, make_id
from lumilake_server.parser.lowering import lower_workflow
from lumilake_server.parser.repeat import (
    CopyIdentity,
    Scoped,
    iteration_copies,
)

_BATCH = frozenset({"list", "expand", "reduce"})


def convergent_payload_spec(payload: Any) -> dict[str, Any] | None:
    ops = payload.get("ops") if isinstance(payload, dict) else None
    if not isinstance(ops, list):
        return None
    found = [
        e
        for e in ops
        if isinstance(e, dict) and e.get("op") == "RepeatOp" and e.get("until_settled")
    ]
    if len(found) > 1:
        raise ValueError("a convergent workflow takes one RepeatOp with until_settled")
    return found[0] if found else None


@dataclass(frozen=True)
class ConvergentPlan:
    repeat: constructs.RepeatOp
    prefix: tuple[constructs.DocumentOp, ...]
    tail: tuple[constructs.DocumentOp, ...]
    outputs: tuple[Any, ...]
    inputs: dict[str, list[str]]
    prefix_exports: tuple[str, ...]
    seed: int = 0

    @property
    def until(self) -> constructs.UntilSettled:
        assert self.repeat.until_settled is not None
        return self.repeat.until_settled


class _Stage:
    def __init__(
        self,
        names: dict[str, str],
        forbid: Mapping[str, str],
        used: set[str] | None = None,
    ) -> None:
        self.names = names
        self.forbid = forbid
        self.used = set() if used is None else used

    def lower(
        self,
        ops: Sequence[Any],
        inputs: dict[str, list[str]],
        outputs: Sequence[Any],
        scope: str,
        job_seed: int = 0,
        copies: dict[str, CopyIdentity] | None = None,
    ) -> ParsedGraph:
        stage = self

        class Refs(Scoped):
            def target(self, ref: Any) -> Any:
                if isinstance(ref, str):
                    if ref in stage.forbid:
                        bad = stage.forbid[ref]
                        raise ValueError(f"{self._where} reads '{ref}' of {bad}")
                    if ref in stage.names:
                        stage.used.add(ref)
                        return stage.names[ref]
                return super().target(ref)

        def bind(ids: Mapping[str, str], where: str, referrer: str) -> Scoped:
            return Refs(ids, where, {}, stage.names, None)

        return lower_workflow(
            ops, inputs, outputs, scope, job_seed=job_seed, copies=copies, bind=bind
        )


def validate_convergent(
    ops: Sequence[constructs.DocumentOp],
    inputs: dict[str, list[str]],
    outputs: Sequence[Any],
    seed: int = 0,
) -> ConvergentPlan | None:
    repeats = [e for e in ops if isinstance(e, constructs.RepeatOp)]
    if not any(e.until_settled for e in repeats):
        return None
    if len(repeats) != 1:
        raise ValueError("a convergent workflow takes one top-level RepeatOp")
    rep = repeats[0]
    rid = rep.id
    at = list(ops).index(rep)
    prefix, tail = tuple(ops[:at]), tuple(ops[at + 1 :])
    body = {e.id for e in rep.body}
    pre, post = {e.id for e in prefix}, {e.id for e in tail}
    if rep.output not in body:
        raise ValueError(f"RepeatOp '{rid}' output '{rep.output}' is not body")
    if rep.input not in pre | set(inputs):
        raise ValueError(f"RepeatOp '{rid}' input '{rep.input}' is unknown")
    if body & (pre | post):
        raise ValueError(f"RepeatOp '{rid}' body id collides with an outer id")
    if any(n not in body for n in rep.exports):
        raise ValueError(f"RepeatOp '{rid}' exports a non-body id")
    ins = {i: i for i in inputs}
    outside = {**ins, **{p: p for p in pre}, **{t: t for t in post}}
    reads: set[str] = set()
    ph = {**{i: ["x"] for i in inputs}, rep.input: ["x"]}
    _Stage(
        {**ins, **{p: p for p in pre}},
        {**{b: "repeat body" for b in body}, rid: "repeat"},
        reads,
    ).lower(prefix, inputs, [], "preflight", seed)
    body_copies, _ = iteration_copies(rep, 1, rep.input)
    _Stage(
        {**ins, constructs.INPUT_REF: rep.input, **{b: f"{rid}.1.{b}" for b in body}},
        {
            **{p: "prefix" for p in pre if p != rep.input},
            **{t: "tail" for t in post},
            rid: "repeat",
        },
        reads,
    ).lower(
        body_copies,
        ph,
        [],
        "preflight",
        seed,
        {f"{rid}.1.{b}": CopyIdentity(rid, 1, b) for b in body},
    )
    _Stage({**outside, rid: rid}, {b: "repeat body" for b in body}, reads).lower(
        tail, {**ph, **{p: ["x"] for p in pre}, rid: ["{}"]}, outputs, rid, seed
    )
    exports = tuple(e.id for e in prefix if e.id in reads or e.id == rep.input)
    return ConvergentPlan(rep, prefix, tail, tuple(outputs), inputs, exports, seed)


def _decode(values: Sequence[Any]) -> list[Any]:
    rows: list[Any] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError("archived value must be a string")
        try:
            decoded = json.loads(value)
        except ValueError:
            decoded = value
        rows.extend(decoded if isinstance(decoded, list) else [decoded])
    return rows


def _rows(values: Sequence[Any]) -> list[str]:
    return [v if isinstance(v, str) else json.dumps(v) for v in values]


def _carried(
    plan: ConvergentPlan,
    inputs: dict[str, list[str]],
    carried: Mapping[str, list[str]],
    where: str,
) -> dict[str, list[str]]:
    bound = {k: list(v) for k, v in inputs.items()}
    for entry in plan.prefix:
        if entry.id not in plan.prefix_exports:
            continue
        if entry.id not in carried:
            raise ValueError(f"{where} missing carried prefix '{entry.id}'")
        archived = carried[entry.id]
        if isinstance(entry, entries.LambdaOpEntry) and entry.mode in _BATCH:
            bound[entry.id] = _rows(_decode(archived))
        else:
            bound[entry.id] = list(archived)
    return bound


def _export(
    graph: ParsedGraph,
    name: str,
    exported: Sequence[tuple[str, str, str]],
) -> tuple[ParsedGraph, dict[str, str]]:
    ops, outputs = dict(graph.ops), {}
    for public_id, user_id, op_type in exported:
        internal = make_id(name, entries.op_id_prefix(op_type), user_id)
        if internal not in ops:
            raise ValueError(f"exported node '{public_id}' is not in graph '{name}'")
        out = f"export_{public_id}"
        out_id = make_id(name, "output", out)
        ops[out_id] = entries.OutputOpEntry(
            id=out_id, op=entries.OpType.OUTPUT, inputs=[internal], name=out, path=None
        )
        outputs[public_id] = out
    return ParsedGraph(ops=ops, inputs=graph.inputs, seed=graph.seed), outputs


def build_convergent_graph(
    plan: ConvergentPlan,
    *,
    iteration: int,
    graph_name: str,
    carried_prefix: Mapping[str, list[str]] | None,
    carry_rows: Sequence[Mapping[str, Any]] | None,
    inputs: dict[str, list[str]],
    job_seed: int = 0,
) -> tuple[ParsedGraph, dict[str, str]]:
    rep = plan.repeat
    rid = rep.id
    copies, rename = iteration_copies(
        rep, iteration, rep.input if iteration == 1 else rid
    )
    prefix_ids = {e.id for e in plan.prefix}
    if iteration == 1:
        bound = {k: list(v) for k, v in inputs.items()}
    elif carry_rows is None or carried_prefix is None:
        raise ValueError(f"round {iteration} needs the latest carry and prefix")
    else:
        bound = _carried(plan, inputs, carried_prefix, f"round {iteration}")
        bound[rid] = _rows(carry_rows)
    names = {**{i: i for i in bound}, **{p: p for p in prefix_ids}, **rename}
    forbid = {
        **{p: "prefix" for p in prefix_ids if p not in bound},
        **{t.id: "tail" for t in plan.tail},
        rid: "repeat",
    }
    forbid.pop(rep.input, None)
    graph = _Stage(names, forbid).lower(
        ([*plan.prefix] if iteration == 1 else []) + copies,
        bound,
        [],
        graph_name,
        job_seed,
        {rename[e.id]: CopyIdentity(rid, iteration, e.id) for e in rep.body},
    )
    types = {e.id: e.op for e in rep.body}
    exported = [
        (e.id, e.id, e.op)
        for e in plan.prefix
        if iteration == 1 and e.id in plan.prefix_exports
    ]
    exported.append((rid, rename[rep.output], types[rep.output]))
    return _export(graph, graph_name, exported)


def build_convergent_tail_graph(
    plan: ConvergentPlan,
    *,
    graph_name: str,
    carried_prefix: Mapping[str, list[str]],
    carry_rows: Sequence[Mapping[str, Any]],
    inputs: dict[str, list[str]],
    outputs: Sequence[Any],
    job_seed: int = 0,
) -> tuple[ParsedGraph, dict[str, list[str]]]:
    rid = plan.repeat.id
    bound = _carried(plan, inputs, carried_prefix, "tail")
    bound[rid] = _rows(carry_rows)
    names = {
        **{i: i for i in bound},
        **{e.id: e.id for e in plan.prefix},
        **{t.id: t.id for t in plan.tail},
    }
    stage = _Stage(names, {e.id: "repeat body" for e in plan.repeat.body})
    return stage.lower(plan.tail, bound, outputs, graph_name, job_seed), bound


def read_carry(
    archived: Sequence[str],
    until: constructs.UntilSettled,
    *,
    where: str,
    expected_keys: set[Any] | None = None,
    expected_active: Mapping[Any, bool | None] | None = None,
) -> tuple[list[dict[str, Any]], set[Any]]:
    rows, keys = _decode(archived), set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{where}: carry row {index} must be an object")
        if until.row_key not in row:
            raise ValueError(f"{where}: carry row {index} has no '{until.row_key}'")
        key = row[until.row_key]
        if isinstance(key, bool) or not isinstance(key, (str, int)):
            raise ValueError(f"{where}: carry key must be a string or integer: {key!r}")
        if key in keys:
            raise ValueError(f"{where}: duplicate carry key {key!r}")
        keys.add(key)
        for flag in (until.active, until.settled):
            if flag in row and not isinstance(row[flag], bool):
                raise ValueError(f"{where}: key {key!r} '{flag}' must be a boolean")
        if expected_active is not None and row.get(until.active) != expected_active.get(
            key
        ):
            raise ValueError(f"{where}: carry key {key!r} changed active flag")
    if expected_keys is not None and keys != expected_keys:
        raise ValueError(f"{where}: carry keys changed")
    return rows, keys


def pending_keys(
    rows: Sequence[Mapping[str, Any]], until: constructs.UntilSettled
) -> list[Any]:
    return [
        r[until.row_key]
        for r in rows
        if r.get(until.active) is not False and r.get(until.settled) is not True
    ]
