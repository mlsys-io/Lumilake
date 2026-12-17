"""Server-owned convergence for an opt-in convergent ``RepeatOp``."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, overload

from lumilake_server.ops import entries
from lumilake_server.parser import constructs
from lumilake_server.parser.common import ParsedGraph, make_id
from lumilake_server.parser.lowering import lower_workflow
from lumilake_server.parser.repeat import CopyIdentity, Scoped, iteration_copies
from lumilake_server.parser.yaml_workflow import YamlOutput


def convergent_payload_spec(payload: Any) -> dict[str, Any] | None:
    ops = payload.get("ops") if isinstance(payload, dict) else None
    found = [
        e
        for e in (ops if isinstance(ops, list) else [])
        if isinstance(e, dict) and e.get("op") == "RepeatOp" and e.get("until_settled")
    ]
    if len(found) > 1:
        raise ValueError("one RepeatOp with until_settled is allowed")
    return found[0] if found else None


@dataclass(frozen=True)
class ConvergentPlan:
    repeat: constructs.RepeatOp
    prefix: tuple[constructs.DocumentOp, ...]
    tail: tuple[constructs.DocumentOp, ...]
    outputs: tuple[Any, ...]
    prefix_exports: tuple[str, ...]
    seed: int = 0

    @property
    def until(self) -> constructs.UntilSettled:
        assert self.repeat.until_settled is not None
        return self.repeat.until_settled


class _Refs(Scoped):
    def __init__(
        self,
        ids: Mapping[str, str],
        where: str,
        names: Mapping[str, str],
        forbid: Mapping[str, str],
        used: set[str],
    ) -> None:
        super().__init__(ids, where, {}, dict(names), None)
        self._forbid, self._used = forbid, used

    def target(self, ref: Any) -> Any:
        if isinstance(ref, str) and ref in self._forbid:
            raise ValueError(f"{self._where} reads '{ref}' of {self._forbid[ref]}")
        if isinstance(ref, str) and ref in self._names:
            self._used.add(ref)
            return self._names[ref]
        return super().target(ref)


def _lower(
    ops: Sequence[constructs.DocumentOp],
    ins: dict[str, list[str]],
    outs: Sequence[YamlOutput],
    scope: str,
    names: Mapping[str, str],
    forbid: Mapping[str, str],
    seed: int = 0,
    copies: dict[str, CopyIdentity] | None = None,
    used: set[str] | None = None,
) -> ParsedGraph:
    reads = set() if used is None else used
    return lower_workflow(
        ops,
        ins,
        outs,
        scope,
        job_seed=seed,
        copies=copies,
        bind=lambda ids, where, _: _Refs(ids, where, names, forbid, reads),
    )


def validate_convergent(
    ops: Sequence[constructs.DocumentOp],
    inputs: dict[str, list[str]],
    outputs: Sequence[YamlOutput],
    seed: int = 0,
) -> ConvergentPlan | None:
    reps = [e for e in ops if isinstance(e, constructs.RepeatOp)]
    if not any(e.until_settled for e in reps):
        return None
    if len(reps) != 1:
        raise ValueError("a convergent workflow takes one top-level RepeatOp")
    rep = reps[0]
    rid, at = rep.id, list(ops).index(rep)
    pre, tail = tuple(ops[:at]), tuple(ops[at + 1 :])
    body, post = {e.id for e in rep.body}, {e.id for e in tail}
    pre_ids, keys = {e.id for e in pre}, set(inputs)
    if (
        rep.output not in body
        or rep.input not in pre_ids | keys
        or body & (pre_ids | post)
        or any(n not in body for n in rep.exports)
    ):
        raise ValueError(f"RepeatOp '{rid}' has an unsupported shape")
    ins, reads = {i: i for i in keys}, set[str]()
    owned = {b: "repeat body" for b in body}
    out = {**ins, **{p: p for p in pre_ids}, **{t: t for t in post}}
    ph = {**{i: ["x"] for i in keys}, rep.input: ["x"]}
    copies, _ = iteration_copies(rep, 1, rep.input)
    _lower(
        pre,
        inputs,
        [],
        "preflight",
        {**ins, **{p: p for p in pre_ids}},
        {**owned, rid: "repeat"},
        seed,
        None,
        reads,
    )
    _lower(
        copies,
        ph,
        [],
        "preflight",
        {**ins, constructs.INPUT_REF: rep.input, **{b: f"{rid}.1.{b}" for b in body}},
        {
            **{p: "prefix" for p in pre_ids if p != rep.input},
            **{t: "tail" for t in post},
            rid: "repeat",
        },
        seed,
        {f"{rid}.1.{b}": CopyIdentity(rid, 1, b) for b in body},
        reads,
    )
    _lower(
        tail,
        {**ph, **{p: ["x"] for p in pre_ids}, rid: ["{}"]},
        outputs,
        "preflight",
        {**out, rid: rid},
        owned,
        seed,
        None,
        reads,
    )
    exports = tuple(e.id for e in pre if e.id in reads or e.id == rep.input)
    return ConvergentPlan(rep, pre, tail, tuple(outputs), exports, seed)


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


def _bound(
    plan: ConvergentPlan,
    inputs: dict[str, list[str]],
    carried: Mapping[str, list[str]],
    where: str,
) -> dict[str, list[str]]:
    bound = {k: list(v) for k, v in inputs.items()}
    for e in plan.prefix:
        if e.id not in plan.prefix_exports:
            continue
        if e.id not in carried:
            raise ValueError(f"{where} missing carried prefix '{e.id}'")
        raw = carried[e.id]
        batch = isinstance(e, entries.LambdaOpEntry) and e.mode in {
            "list",
            "expand",
            "reduce",
        }
        bound[e.id] = _rows(_decode(raw)) if batch else list(raw)
    return bound


def _export(
    graph: ParsedGraph, name: str, exported: Sequence[tuple[str, str, str]]
) -> tuple[ParsedGraph, dict[str, str]]:
    ops, outputs = dict(graph.ops), {}
    for public, user, op in exported:
        internal = make_id(name, entries.op_id_prefix(op), user)
        if internal not in ops:
            raise ValueError(f"exported node '{public}' is not in graph '{name}'")
        out = f"export_{public}"
        out_id = make_id(name, "output", out)
        ops[out_id] = entries.OutputOpEntry(
            id=out_id, op=entries.OpType.OUTPUT, inputs=[internal], name=out, path=None
        )
        outputs[public] = out
    return ParsedGraph(ops=ops, inputs=graph.inputs, seed=graph.seed), outputs


@overload
def build_convergent_graph(
    plan: ConvergentPlan,
    *,
    iteration: None,
    graph_name: str,
    inputs: dict[str, list[str]],
    carried_prefix: Mapping[str, list[str]] | None = None,
    carry_rows: Sequence[Any] | None = None,
) -> tuple[ParsedGraph, dict[str, list[str]]]: ...


@overload
def build_convergent_graph(
    plan: ConvergentPlan,
    *,
    iteration: int,
    graph_name: str,
    inputs: dict[str, list[str]],
    carried_prefix: Mapping[str, list[str]] | None = None,
    carry_rows: Sequence[Any] | None = None,
) -> tuple[ParsedGraph, dict[str, str]]: ...


def build_convergent_graph(
    plan: ConvergentPlan,
    *,
    iteration: int | None,
    graph_name: str,
    inputs: dict[str, list[str]],
    carried_prefix: Mapping[str, list[str]] | None = None,
    carry_rows: Sequence[Any] | None = None,
) -> tuple[ParsedGraph, dict[str, str] | dict[str, list[str]]]:
    """One round's graph and export map; ``iteration`` None builds the tail."""
    rep, rid = plan.repeat, plan.repeat.id
    pre_ids = {e.id for e in plan.prefix}
    if iteration is None:
        bound = _bound(plan, inputs, carried_prefix or {}, "tail")
        bound[rid] = _rows(carry_rows or [])
        names = {
            **{k: k for k in bound},
            **{e.id: e.id for e in plan.prefix},
            **{t.id: t.id for t in plan.tail},
        }
        graph = _lower(
            plan.tail,
            bound,
            plan.outputs,
            graph_name,
            names,
            {e.id: "repeat body" for e in rep.body},
            plan.seed,
        )
        return graph, bound
    copies, rename = iteration_copies(
        rep, iteration, rep.input if iteration == 1 else rid
    )
    if iteration == 1:
        bound = {k: list(v) for k, v in inputs.items()}
    elif carry_rows is None or carried_prefix is None:
        raise ValueError(f"round {iteration} needs the latest carry and prefix")
    else:
        bound = _bound(plan, inputs, carried_prefix, f"round {iteration}")
        bound[rid] = _rows(carry_rows)
    names = {**{i: i for i in bound}, **{p: p for p in pre_ids}, **rename}
    forbid = {
        **{p: "prefix" for p in pre_ids if p not in bound},
        **{t.id: "tail" for t in plan.tail},
        rid: "repeat",
    }
    forbid.pop(rep.input, None)
    graph = _lower(
        ([*plan.prefix] if iteration == 1 else []) + copies,
        bound,
        [],
        graph_name,
        names,
        forbid,
        plan.seed,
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


def read_carry(
    archived: Sequence[str],
    until: constructs.UntilSettled,
    *,
    where: str,
    expected_keys: set[str | int] | None = None,
    expected_active: Mapping[str | int, bool | None] | None = None,
) -> tuple[list[dict[str, Any]], set[str | int]]:
    rows, keys = _decode(archived), set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or until.row_key not in row:
            raise ValueError(f"{where}: carry row {i} needs '{until.row_key}'")
        key = row[until.row_key]
        if isinstance(key, bool) or not isinstance(key, (str, int)):
            raise ValueError(f"{where}: carry key must be string or integer: {key!r}")
        if key in keys:
            raise ValueError(f"{where}: duplicate carry key {key!r}")
        keys.add(key)
        for flag in (until.active, until.settled):
            if flag in row and not isinstance(row[flag], bool):
                raise ValueError(f"{where}: key {key!r} '{flag}' must be a boolean")
    if expected_keys is not None and keys != expected_keys:
        raise ValueError(f"{where}: carry keys changed")
    for row in rows:
        key = row[until.row_key]
        if expected_active is not None and row.get(until.active) != expected_active.get(
            key
        ):
            raise ValueError(f"{where}: carry key {key!r} changed active flag")
    return rows, keys


def pending_keys(
    rows: Sequence[Mapping[str, Any]], until: constructs.UntilSettled
) -> list[str | int]:
    return [
        r[until.row_key]
        for r in rows
        if r.get(until.active) is not False and r.get(until.settled) is not True
    ]
