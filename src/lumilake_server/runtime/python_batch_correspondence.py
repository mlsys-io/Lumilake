"""Cross-question correspondence of canonical python tasks in one dispatch."""

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lumilake_server.data_specs import (
    PYTHON_TASK_TYPE,
    PlanKind,
    PythonData,
)
from lumilake_server.runtime.optimizer.base import normalize_label_tokens
from lumilake_server.runtime.runtime_graph.base import iter_runtime_refs
from lumilake_server.runtime.runtime_graph.graph import RuntimeGraph


@dataclass(frozen=True, slots=True)
class PartOwner:
    """The request partition of one compiled workflow in a dispatch."""

    request_id: str
    template_hash: str


def _python_shape(spec: PythonData, parents: Mapping[str, int]) -> tuple[Any, ...]:
    plan: list[Any] = []
    for entry in spec.plan:
        if entry.kind is PlanKind.STAGE and entry.node is not None:
            read: Any = ("stage", parents.get(entry.node, -1))
        else:
            read = ("literal", entry.file is not None, entry.values is not None)
        plan.append(
            (
                read,
                entry.path,
                entry.role,
                entry.flatten,
                entry.grouped,
                entry.whole,
                entry.label,
            )
        )
    dump = spec.model_dump(
        exclude_none=True, exclude={"plan", "join", "code", "row_count"}
    )
    join: Any = None
    if spec.join is not None:
        raw = spec.join.model_dump(exclude_none=True)
        raw["node"] = parents.get(raw["node"], -1)
        join = normalize_label_tokens(raw)
    return (normalize_label_tokens(dump), spec.code, normalize_label_tokens(plan), join)


def build_structural_groups(
    graph: RuntimeGraph,
    owners: Mapping[str, PartOwner],
    node_owners: Mapping[str, Sequence[tuple[str, str]]],
) -> list[tuple[str, ...]]:
    """Group python nodes by DSL position, structure and request partition.

    ``owners`` maps each pre-dedup workflow-slice key to its request partition;
    ``node_owners`` maps each canonical node id to its ``(slice key, DSL op id)``
    producers. Only groups of two or more are returned, ordered by first member.
    Mixed partitions, differing DSL op ids and groups sharing one slice are left out.
    """
    position = {node_id: index for index, node_id in enumerate(graph.node_order)}
    reads = {
        node_id: tuple(
            sorted(
                (
                    set(graph.nodes[node_id].dependencies)
                    | set(iter_runtime_refs(graph.nodes[node_id]))
                )
                & position.keys(),
                key=position.__getitem__,
            )
        )
        for node_id in graph.node_order
    }
    signatures: dict[str, str] = {}
    for node_id in graph.topological_order():
        op = graph.nodes[node_id]
        parents = reads[node_id]
        if isinstance(op.data_spec, PythonData):
            identity: Any = (
                op.task_type,
                op.backend,
                op.model,
                normalize_label_tokens(op.model_spec),
                normalize_label_tokens(op.inference_spec),
                normalize_label_tokens(op.api_spec),
                op.condition is not None,
                normalize_label_tokens(op.output_enforcement),
                op.skip_when_all_inputs_empty,
                op.samples,
                *_python_shape(op.data_spec, {p: i for i, p in enumerate(parents)}),
            )
        else:
            identity = tuple(sorted({dsl for _, dsl in node_owners.get(node_id, ())}))
        signatures[node_id] = hashlib.sha256(
            repr((identity, tuple(signatures[p] for p in parents))).encode("utf-8")
        ).hexdigest()

    per_key: dict[tuple[PartOwner, str, str], list[str]] = defaultdict(list)
    slices_of: dict[str, set[str]] = defaultdict(set)
    for node_id in graph.node_order:
        op = graph.nodes[node_id]
        if op.task_type != PYTHON_TASK_TYPE or type(op.data_spec) is not PythonData:
            continue
        if op.data_spec.model_extra:
            continue
        owned = tuple(node_owners.get(node_id, ()))
        if not owned or any(k not in owners for k, _ in owned):
            continue
        parts = {owners[k] for k, _ in owned}
        dsl_ids = {dsl for _, dsl in owned}
        if len(parts) != 1 or len(dsl_ids) != 1:
            continue
        per_key[(next(iter(parts)), next(iter(dsl_ids)), signatures[node_id])].append(
            node_id
        )
        slices_of[node_id].update(k for k, _ in owned)

    groups: list[tuple[int, tuple[str, ...]]] = []
    for members in per_key.values():
        if len(members) < 2:
            continue
        slices: set[str] = set()
        for member in members:
            if slices & slices_of[member]:
                break
            slices |= slices_of[member]
        else:
            groups.append((position[members[0]], tuple(members)))
    return [members for _, members in sorted(groups)]
