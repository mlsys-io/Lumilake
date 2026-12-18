"""Plan cross-question python batches for one scheduled dispatch.

Pure planning over the post-dedupe dispatch graph, its structural groups and
the fitted ordinary chains. Rendering and projection consume the result.
"""

import copy
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from lumilake_server.data_specs import (
    PYTHON_TASK_TYPE,
    ListData,
    PlanKind,
    PythonData,
)
from lumilake_server.paths import VALUE_WHOLE_OUTPUT
from lumilake_server.runtime import python_step
from lumilake_server.runtime.runtime_graph.base import iter_runtime_refs
from lumilake_server.runtime.runtime_graph.graph import RuntimeGraph
from lumilake_server.runtime.runtime_ops import RuntimeOp

MAX_UNITS_BY_MEMBERS = {1: 4, 2: 2, 3: 2}
"""Copies per task: four singletons, two short-chain copies, one otherwise."""

Unit = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PythonBatch:
    """Independent fitted units run sequentially in one physical python task."""

    units: tuple[Unit, ...]

    @property
    def representative(self) -> str:
        return self.units[0][-1]


@dataclass(slots=True)
class BatchPlan:
    batches: tuple[PythonBatch, ...] = ()
    declined: dict[str, str] = field(default_factory=dict)
    """Declined group head -> reason the group stayed individual."""


class BatchLane(BaseModel):
    """One batched member's physical task, lane key and owning questions."""

    representative: str
    lane: str
    questions: list[str] = []


def eligible_python(op: RuntimeOp) -> bool:
    """Whether one python node may share a task with another question's copy."""
    spec = op.data_spec
    return (
        op.task_type == PYTHON_TASK_TYPE
        and type(spec) is PythonData
        and not spec.model_extra
        and op.condition is None
        and not op.skip_when_all_inputs_empty
        and spec.timeout_omitted
        and not spec.cache
        and spec.gpu is None
    )


def _python_reader_supports(reader: RuntimeOp, producer: str) -> bool:
    spec = reader.data_spec
    if (
        reader.task_type != PYTHON_TASK_TYPE
        or type(spec) is not PythonData
        or spec.model_extra
        or reader.condition is not None
        or reader.skip_when_all_inputs_empty
        or (spec.join is not None and spec.join.node == producer)
    ):
        return False
    stages = {e.node for e in spec.plan if e.kind is PlanKind.STAGE and e.node}
    return (
        set(reader.dependencies) <= stages
        and set(iter_runtime_refs(reader)) <= stages
        and not any(
            e.kind is PlanKind.STAGE and e.node == producer and e.whole
            for e in spec.plan
        )
        and producer in stages
    )


def _reader_supports(reader: RuntimeOp, producer: str) -> bool:
    """Whether a reader's read of ``producer`` can project to its own lane."""
    spec = reader.data_spec
    return (
        reader.task_type == "inference"
        and type(spec) is ListData
        and not spec.model_extra
        and spec.node == producer
        and spec.path == VALUE_WHOLE_OUTPUT.as_dotted()
        and spec.items is None
        and not spec.grouped
        and spec.lumid_cfg is None
        and reader.condition is None
        and reader.skip_when_all_inputs_empty
        and set(iter_runtime_refs(reader)) == {producer}
    ) or _python_reader_supports(reader, producer)


def _spec(graph: RuntimeGraph, member: str) -> PythonData:
    spec = graph.nodes[member].data_spec
    if not isinstance(spec, PythonData):
        raise ValueError(f"python batch member {member!r} is not a python step")
    return spec


def default_fits(
    units: Sequence[Unit],
    graph: RuntimeGraph,
    tails: Mapping[str, tuple[str, str]],
) -> bool:
    """Summed default timeouts, rendered bytes and mounts of a provisional batch."""
    members = [m for u in units for m in u]
    if (
        sum(_spec(graph, m).timeout_s for m in members)
        > python_step.MAX_CHAIN_TIMEOUT_SECONDS
    ):
        return False
    published = {python_step.runtime_blob().key: python_step.runtime_blob()}
    for m in members:
        published.update(python_step.literal_blobs(_spec(graph, m).plan))
    if len(published) > python_step.MAX_BLOBS_PER_TASK:
        return False
    lanes = []
    for unit in units:
        ids = set(unit)
        codes: list[tuple[str, str]] = []
        for member in unit:
            spec = _spec(graph, member)
            plan, _ = python_step.resolve_plan(spec.plan, published)
            plan, _ = python_step.bind_plan(member, plan, ids, tails)
            codes.append((member, python_step.step_code(member, spec, plan)))
        lanes.append(codes)
    return (
        len(python_step.batch_source(lanes).encode("utf-8"))
        <= python_step.MAX_CHAIN_CODE_BYTES
    )


def _split_to_fit(
    units: Sequence[Unit], graph: RuntimeGraph, fits: Callable[[Sequence[Unit]], bool]
) -> list[tuple[Unit, ...]]:
    """Greedy chunks within width and fit limits; an oversized chunk falls back
    to its units individually, never splitting a fitted chain."""
    width = MAX_UNITS_BY_MEMBERS.get(len(units[0]), 1)
    chunks: list[list[Unit]] = []
    for unit in units:
        if chunks and len(chunks[-1]) < width and fits([*chunks[-1], unit]):
            chunks[-1].append(unit)
        else:
            chunks.append([unit])
    result: list[tuple[Unit, ...]] = []
    for chunk in chunks:
        if len(chunk) == 1 or fits(chunk):
            result.append(tuple(chunk))
        else:
            result.extend((u,) for u in chunk)
    return result


def _ancestors(node_id: str, reads: Mapping[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    stack = list(reads.get(node_id, ()))
    while stack:
        current = stack.pop()
        if current not in seen:
            seen.add(current)
            stack.extend(reads.get(current, ()))
    return seen


def _closure_problem(
    graph: RuntimeGraph,
    units: Sequence[Unit],
    reads: Mapping[str, set[str]],
    consumers: Mapping[str, Sequence[str]],
    protected: set[str],
) -> str | None:
    members = {m for u in units for m in u}
    if any(m in graph.output_node_map or m in protected for m in members):
        return "public or condition"
    if len(members) != sum(len(u) for u in units):
        return "shared member"
    if len({len(u) for u in units}) != 1:
        return "mixed unit length"
    profiles = {(_spec(graph, m).image, _spec(graph, m).memory_mb) for m in members}
    if len(profiles) != 1:
        return "profile mismatch"
    for unit in units:
        if any(not eligible_python(graph.nodes[m]) for m in unit):
            return "ineligible python"
        if any(c not in members for m in unit[:-1] for c in consumers.get(m, ())):
            return "interior consumer"
    tails = {u[-1] for u in units}
    if any(
        not _reader_supports(graph.nodes[c], tail)
        or (graph.nodes[c].task_type != PYTHON_TASK_TYPE and reads[c] & tails - {tail})
        for tail in tails
        for c in consumers.get(tail, ())
        if c not in members
    ):
        return "unsupported reader"
    owner = {m: u for u in units for m in u}
    if any(
        owner.get(a) not in (None, unit)
        for unit in units
        for m in unit
        for a in _ancestors(m, reads)
    ):
        return "cross-unit dependency"
    return None


def _acyclic(graph: RuntimeGraph, batches: Sequence[PythonBatch]) -> bool:
    """Whether contracting each batch to its representative leaves a DAG."""
    owner = {m: b.representative for b in batches for u in b.units for m in u}
    edges: dict[str, set[str]] = defaultdict(set)
    indegree = {owner.get(n, n): 0 for n in graph.nodes}
    for node_id, op in graph.nodes.items():
        source = owner.get(node_id, node_id)
        for ref in {*op.dependencies, *iter_runtime_refs(op)} & graph.nodes.keys():
            target = owner.get(ref, ref)
            if target != source and source not in edges[target]:
                edges[target].add(source)
                indegree[source] += 1
    queue = [n for n, degree in indegree.items() if degree == 0]
    visited = 0
    while queue:
        node = queue.pop()
        visited += 1
        for child in edges[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    return visited == len(indegree)


def plan_python_batches(
    graph: RuntimeGraph,
    groups: Sequence[Sequence[str]],
    fitted_chains: Mapping[str, Unit],
    *,
    worker_candidates: Mapping[str, Sequence[str]],
    gpu_worker_ids: set[str],
    fits: Callable[[Sequence[Unit]], bool] | None = None,
) -> BatchPlan:
    """Plan one dispatch's cross-question batches; inputs are never modified.

    ``groups`` are structural correspondence groups and ``fitted_chains`` maps
    a fitted chain tail to its member tuple. Shard intent or ambiguous
    placement declines every group under ``"*"``; otherwise each declined
    group head maps to its reason.
    """
    plan = BatchPlan()
    if any(len(w) != 1 for w in worker_candidates.values()):
        plan.declined["*"] = "shard intent or ambiguous placement"
        return plan

    def check_fit(units: Sequence[Unit], pending: Sequence[PythonBatch]) -> bool:
        if fits is not None:
            return fits(units)
        tails = tail_map(BatchPlan(batches=(*pending, PythonBatch(units=tuple(units)))))
        return default_fits(units, graph, tails)

    reads = {
        n: (set(op.dependencies) | set(iter_runtime_refs(op))) & graph.nodes.keys()
        for n, op in graph.nodes.items()
    }
    consumers: dict[str, list[str]] = defaultdict(list)
    for consumer, refs in reads.items():
        for ref in refs:
            consumers[ref].append(consumer)
    protected = {
        op.condition["node"]
        for op in graph.nodes.values()
        if op.condition is not None and isinstance(op.condition.get("node"), str)
    }
    member_tail = {m: tail for tail, run in fitted_chains.items() for m in run}
    seen: set[frozenset[str]] = set()
    for group in groups:
        head = group[0]
        units = list(
            dict.fromkeys(fitted_chains.get(member_tail.get(n, n), (n,)) for n in group)
        )
        if len(units) < 2:
            plan.declined[head] = "fewer than two units"
            continue
        key = frozenset(u[-1] for u in units)
        if key in seen:
            continue
        seen.add(key)
        problem = _closure_problem(graph, units, reads, consumers, protected)
        if problem is None and MAX_UNITS_BY_MEMBERS.get(len(units[0]), 1) < 2:
            problem = "width 1 position"
        if problem is None and any(
            m not in worker_candidates for u in units for m in u
        ):
            problem = "unknown placement"
        if problem is None and any(
            worker_candidates[m][0] in gpu_worker_ids for u in units for m in u
        ):
            problem = "gpu worker python"
        if problem is not None:
            plan.declined[head] = problem
            continue

        def check_group(chunk: Sequence[Unit]) -> bool:
            return check_fit(chunk, plan.batches)

        for chunk in _split_to_fit(units, graph, check_group):
            candidate = (*plan.batches, PythonBatch(units=chunk))
            if len(chunk) > 1 and _acyclic(graph, candidate):
                plan.batches = candidate
            else:
                plan.declined[chunk[0][-1]] = "does not fit or cycles"
    return _final_fit(graph, fitted_chains, plan)


def _final_fit(
    graph: RuntimeGraph, chains: Mapping[str, Unit], plan: BatchPlan
) -> BatchPlan:
    tails = tail_map(plan)
    members = {m for b in plan.batches for u in b.units for m in u}
    cuts = {m for run in chains.values() for m in run[:-1]}
    over = not all(default_fits(b.units, graph, tails) for b in plan.batches)
    for node in () if over else graph.node_order:
        if node in members or node in cuts:
            continue
        run = chains.get(node, (node,))
        steps = [
            (m, s) for m in run if isinstance(s := graph.nodes[m].data_spec, PythonData)
        ]
        blobs = {python_step.runtime_blob().key: python_step.runtime_blob()}
        for _, s in steps:
            blobs.update(python_step.literal_blobs(s.plan))
        lanes = []
        for m, s in steps:
            p, _ = python_step.resolve_plan(s.plan, blobs)
            p, _ = python_step.bind_plan(m, p, set(run), tails)
            lanes.append((m, python_step.step_code(m, s, p)))
        if not lanes:
            continue
        code = python_step.chain_source(lanes) if len(lanes) > 1 else lanes[0][1]
        if (
            len(code.encode()) > python_step.MAX_CHAIN_CODE_BYTES
            or len(blobs) > python_step.MAX_BLOBS_PER_TASK
        ):
            over = True
            break
    if not over:
        return plan
    return BatchPlan(
        declined={
            **plan.declined,
            **{b.representative: "does not fit or cycles" for b in plan.batches},
        }
    )


def batch_units(
    graph: RuntimeGraph, batch: PythonBatch
) -> list[list[tuple[str, PythonData]]]:
    """A batch's lanes as ``(member_id, step)`` pairs, head first."""
    return [[(m, _spec(graph, m)) for m in unit] for unit in batch.units]


def batch_map(plan: BatchPlan) -> dict[str, tuple[str, str]]:
    """Every batched member -> its batch representative and lane key."""
    return {
        m: (b.representative, f"q{i}")
        for b in plan.batches
        for i, u in enumerate(b.units)
        for m in u
    }


def tail_map(plan: BatchPlan) -> Mapping[str, tuple[str, str]]:
    """Every batched logical tail -> (physical representative, lane key)."""
    return {
        u[-1]: (b.representative, f"q{i}")
        for b in plan.batches
        for i, u in enumerate(b.units)
    }


def project(
    nodes: list[dict[str, Any]],
    plan: BatchPlan,
    worker_assignment: Mapping[str, Sequence[str]],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Rewrite physical nodes and placement for a batch plan: one
    representative per batch, merged dependencies, every reader on its lane."""
    lanes = tail_map(plan)
    batches = {b.representative: b for b in plan.batches}
    rep_of = {m: rep for m, (rep, _) in batch_map(plan).items()}
    removed = set(rep_of) - set(batches)
    by_name = {n["name"]: n for n in nodes}
    out: list[dict[str, Any]] = []
    for raw in nodes:
        name = raw["name"]
        if name in removed:
            continue
        node = copy.deepcopy(raw)
        deps = node.get("dependsOn", [])
        if name in batches:
            deps = [
                d
                for u in batches[name].units
                for d in by_name[u[-1]].get("dependsOn", [])
            ]
        merged = [d for d in dict.fromkeys(rep_of.get(d, d) for d in deps) if d != name]
        if merged:
            node["dependsOn"] = merged
        else:
            node.pop("dependsOn", None)
        spec = node["spec"]
        data = spec.get("data")
        if not isinstance(data, dict):
            out.append(node)
            continue
        if spec["taskType"] == "inference" and data.get("node") in lanes:
            rep, lane = lanes[data["node"]]
            data.update(node=rep, path=f"value.lanes.{lane}.items.output")
        out.append(node)
    assignment = {
        w: [n for n in ids if n not in removed] for w, ids in worker_assignment.items()
    }
    return out, assignment
