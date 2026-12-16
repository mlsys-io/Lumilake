"""Chain detection for python steps in the physical plan of one dispatch."""

from collections.abc import Mapping, Sequence, Set

from lumilake_server.data_specs import PYTHON_TASK_TYPE, PythonData
from lumilake_server.runtime.runtime_graph.base import _RuntimeGraphBuilderBase
from lumilake_server.runtime.runtime_graph.graph import RuntimeGraph
from lumilake_server.runtime.runtime_ops import RuntimeOp


def _reads(graph: RuntimeGraph, node_id: str) -> set[str]:
    op = graph.nodes[node_id]
    reads = set(op.dependencies) | set(_RuntimeGraphBuilderBase._iter_runtime_refs(op))
    return {ref for ref in reads if ref in graph.nodes}


def _worker(node_id: str, candidates: Mapping[str, Sequence[str]]) -> str | None:
    workers = candidates.get(node_id, ())
    return workers[0] if len(workers) == 1 else None


def _ancestors(node_id: str, reads: Mapping[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    stack = list(reads.get(node_id, ()))
    while stack:
        current = stack.pop()
        if current not in seen:
            seen.add(current)
            stack.extend(reads.get(current, ()))
    return seen


def _same_profile(a: PythonData, b: PythonData) -> bool:
    return (a.image, a.memory_mb, a.gpu, a.cache) == (
        b.image,
        b.memory_mb,
        b.gpu,
        b.cache,
    ) and not a.cache


def detect_python_chains(
    graph: RuntimeGraph,
    candidates: Mapping[str, Sequence[str]] | None,
    cpu_ids: Set[str] = frozenset(),
) -> list[tuple[str, ...]]:
    """The maximal eligible python chains of ``graph``, in node order, head first.

    ``candidates`` maps each logical node id to its assigned workers; a member
    needs exactly one common worker. A node with more than one worker is an
    explicit shard, and any shard intent skips fusion for the whole dispatch.
    Two CPU workers of the batch may differ between a pair: both assignments in
    ``cpu_ids`` and neither step requesting a GPU.
    """
    if candidates is None or any(len(w) > 1 for w in candidates.values()):
        return []

    def is_member(node_id: str) -> bool:
        op: RuntimeOp = graph.nodes[node_id]
        spec = op.data_spec
        return (
            op.task_type == PYTHON_TASK_TYPE
            and type(spec) is PythonData
            and not spec.model_extra
            and op.condition is None
            and not op.skip_when_all_inputs_empty
            and spec.timeout_omitted
            and not spec.cache
            and _worker(node_id, candidates) is not None
        )

    members = {n for n in graph.node_order if is_member(n)}
    reads = {node_id: _reads(graph, node_id) for node_id in graph.node_order}
    consumers: dict[str, set[str]] = {node_id: set() for node_id in graph.node_order}
    for consumer in graph.node_order:
        for ref in reads[consumer]:
            consumers[ref].add(consumer)
    protected = set(graph.output_node_map) | {
        op.condition["node"]
        for op in graph.nodes.values()
        if op.condition is not None and isinstance(op.condition.get("node"), str)
    }

    def eligible(parent: str, child: str) -> bool:
        if parent not in members or child not in members:
            return False
        if parent in protected or consumers[parent] != {child}:
            return False
        pa = graph.nodes[parent].data_spec
        cb = graph.nodes[child].data_spec
        assert isinstance(pa, PythonData) and isinstance(cb, PythonData)
        wp, wc = _worker(parent, candidates), _worker(child, candidates)
        if wp != wc and not (
            wp in cpu_ids and wc in cpu_ids and pa.gpu is None and cb.gpu is None
        ):
            return False
        if not _same_profile(pa, cb):
            return False
        ancestors = _ancestors(parent, reads)
        return all(dep == parent or dep in ancestors for dep in reads[child])

    parent_of: dict[str, str] = {}
    for child in members:
        parents = [p for p in reads[child] if p in members and eligible(p, child)]
        if len(parents) == 1:
            parent_of[child] = parents[0]
    child_of = {parent: child for child, parent in parent_of.items()}
    chains: list[tuple[str, ...]] = []
    for node_id in graph.node_order:
        if node_id in parent_of or node_id not in child_of:
            continue
        path = [node_id]
        while path[-1] in child_of:
            path.append(child_of[path[-1]])
        chains.append(tuple(path))
    return chains
