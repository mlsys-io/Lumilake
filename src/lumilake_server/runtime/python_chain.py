"""Chain detection for python steps in the physical plan of one dispatch."""

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass

from lumilake_server.data_specs import (
    DataFrame,
    DataSpecModel,
    GraphTemplateData,
    ListData,
    PythonChainMember,
    PythonData,
    RetrievalData,
    S3ProfileData,
    SqlProfileData,
)
from lumilake_server.runtime.runtime_graph.base import _iter_data_spec_refs
from lumilake_server.runtime.runtime_graph.graph import RuntimeGraph
from lumilake_server.runtime.runtime_ops import RuntimeOp

PYTHON_TASK_TYPE = "python"
_KNOWN_DATA_SPEC_TYPES = (
    PythonData,
    ListData,
    DataFrame,
    GraphTemplateData,
    RetrievalData,
    SqlProfileData,
    S3ProfileData,
    DataSpecModel,
)


@dataclass(frozen=True)
class PythonChainPlan:
    """One chain of logical python nodes, head first, tail last."""

    members: tuple[str, ...]

    @property
    def tail(self) -> str:
        return self.members[-1]

    @property
    def interior(self) -> tuple[str, ...]:
        return self.members[:-1]


def _is_python_step(op: RuntimeOp) -> bool:
    return op.task_type == PYTHON_TASK_TYPE and isinstance(op.data_spec, PythonData)


def _reads(graph: RuntimeGraph, node_id: str) -> set[str]:
    """Every node ``node_id`` reads: declared dependencies and typed references."""
    op = graph.nodes[node_id]
    reads = set(op.dependencies)
    reads.update(_iter_data_spec_refs(op.data_spec))
    if op.condition is not None:
        cond_node = op.condition.get("node")
        if isinstance(cond_node, str):
            reads.add(cond_node)
    return {ref for ref in reads if ref in graph.nodes}


def _known_refs(op: RuntimeOp) -> bool:
    """Whether every reference on ``op`` is one the typed scanner understands."""
    return not op.data_spec.model_extra and type(op.data_spec) in _KNOWN_DATA_SPEC_TYPES


def _common_worker(node_id: str, candidates: Mapping[str, Sequence[str]]) -> str | None:
    workers = candidates.get(node_id, ())
    if len(workers) != 1:
        return None
    return workers[0]


def _same_physical_profile(head: PythonData, tail: PythonData) -> bool:
    return (
        head.image == tail.image
        and head.memory_mb == tail.memory_mb
        and head.gpu == tail.gpu
        and head.cache == tail.cache
    )


def _ancestors(node_id: str, reads: Mapping[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    stack = list(reads.get(node_id, ()))
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        stack.extend(reads.get(current, ()))
    return seen


def detect_python_chains(
    graph: RuntimeGraph,
    worker_candidates: Mapping[str, Sequence[str]] | None,
    cpu_worker_ids: Set[str] = frozenset(),
) -> list[PythonChainPlan]:
    """The maximal eligible python chains of ``graph``, in node order.

    ``worker_candidates`` maps each logical node id to its assigned workers; a
    member needs exactly one common worker. A node with more than one worker is
    an explicit shard, and any shard intent skips fusion for the whole dispatch.
    Two CPU workers of the batch may differ between a pair: both assignments in
    ``cpu_worker_ids`` and neither step requesting a GPU.
    """
    if worker_candidates is None:
        return []
    if any(len(workers) > 1 for workers in worker_candidates.values()):
        return []

    reads = {node_id: _reads(graph, node_id) for node_id in graph.node_order}
    consumers: dict[str, set[str]] = {node_id: set() for node_id in graph.node_order}
    for consumer, refs in reads.items():
        for ref in refs:
            consumers[ref].add(consumer)

    output_nodes = set(graph.output_node_map)
    condition_nodes = {
        op.condition["node"]
        for op in graph.nodes.values()
        if op.condition is not None and isinstance(op.condition.get("node"), str)
    }

    def is_member(node_id: str) -> bool:
        op = graph.nodes[node_id]
        return (
            _is_python_step(op)
            and _known_refs(op)
            and op.condition is None
            and not op.skip_when_all_inputs_empty
            and _common_worker(node_id, worker_candidates) is not None
        )

    members = {node_id for node_id in graph.node_order if is_member(node_id)}

    def eligible_pair(parent: str, child: str) -> bool:
        if parent not in members or child not in members:
            return False
        if parent in output_nodes or parent in condition_nodes:
            return False
        if consumers[parent] != {child}:
            return False
        parent_spec = graph.nodes[parent].data_spec
        child_spec = graph.nodes[child].data_spec
        assert isinstance(parent_spec, PythonData)
        assert isinstance(child_spec, PythonData)
        parent_worker = _common_worker(parent, worker_candidates)
        child_worker = _common_worker(child, worker_candidates)
        if parent_worker is None or child_worker is None:
            return False
        if parent_worker != child_worker and not (
            {parent_worker, child_worker} <= cpu_worker_ids
            and parent_spec.gpu is None
            and child_spec.gpu is None
        ):
            return False
        if not _same_physical_profile(parent_spec, child_spec):
            return False
        if (
            not parent_spec.timeout_omitted
            or not child_spec.timeout_omitted
            or parent_spec.cache
            or child_spec.cache
        ):
            return False
        parent_ancestors = _ancestors(parent, reads)
        return all(dep == parent or dep in parent_ancestors for dep in reads[child])

    depth: dict[str, int] = {}
    for node_id in graph.topological_order():
        deps = [dep for dep in reads[node_id] if dep in depth]
        depth[node_id] = 1 + max((depth[dep] for dep in deps), default=-1)

    order_index = {node_id: idx for idx, node_id in enumerate(graph.node_order)}
    chosen_parent: dict[str, str] = {}
    for child in graph.node_order:
        parents = [p for p in reads[child] if eligible_pair(p, child)]
        if parents:
            chosen_parent[child] = max(
                parents, key=lambda p: (depth[p], -order_index[p])
            )
    successor = {parent: child for child, parent in chosen_parent.items()}

    chains: list[PythonChainPlan] = []
    for node_id in graph.node_order:
        if node_id in chosen_parent or node_id not in successor:
            continue
        path = [node_id]
        while path[-1] in successor:
            path.append(successor[path[-1]])
        chains.append(PythonChainPlan(members=tuple(path)))
    return chains


def chain_member_data(
    graph: RuntimeGraph, plan: PythonChainPlan
) -> list[PythonChainMember]:
    """The typed member records of ``plan``, head first."""
    result: list[PythonChainMember] = []
    for node_id in plan.members:
        spec = graph.nodes[node_id].data_spec
        assert isinstance(spec, PythonData)
        result.append(PythonChainMember(node_id=node_id, step=spec))
    return result
