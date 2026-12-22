"""RowExecution: run one row-repeat job as ordered ordinary cuts and gathers.

A job whose runtime graph carries keyed row-repeat plans runs through one
``RowExecution``. The ordinary graph stops at each repeat's input and
invariants and resumes at its gather node. Each gather is surrounded by
ordinary FlowMesh cuts on projected schedules; values that cross a cut
boundary are injected into the cut's plan inputs as literal lists, and only
the controller's committed ordered list is published at the gather node.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from pydantic import JsonValue

from lumilake_server.data_specs import (
    ColumnPlanEntry,
    PlanKind,
    PythonData,
)
from lumilake_server.runtime.optimizer.base import Schedule
from lumilake_server.runtime.request import RequestInfo
from lumilake_server.runtime.row_gather import GatherOutcome
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan
from lumilake_server.runtime.row_steps import StepUsage
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_graph.base import _iter_data_spec_refs
from lumilake_server.runtime.runtime_ops import RuntimeOp


class RowRepeatGuardError(RuntimeError):
    """A row-repeat graph reached an execution entry that cannot run it."""


class RowExecutionError(RuntimeError):
    """A row-repeat job failed before or during its row execution."""


def row_repeat_plans(graph: RuntimeGraph) -> dict[str, RowRepeatPlan]:
    """The keyed row-repeat plans of ``graph``, keyed by plan id."""
    return dict(graph.row_repeats)


def require_row_execution(graph: RuntimeGraph, entry: str) -> None:
    """Refuse a graph with row repeats that does not go through RowExecution."""
    if not graph.row_repeats:
        return
    names = ", ".join(
        f"{plan.authored_id} ({plan.plan_id})"
        for _, plan in sorted(graph.row_repeats.items())
    )
    raise RowRepeatGuardError(
        f"runtime graph has row repeats [{names}] but reached {entry} outside"
        " RowExecution; a keyed RepeatOp runs only through the row execution"
    )


class CutKind(StrEnum):
    """Whether a cut runs up to a gather's boundary or delivers after a gather."""

    ANCESTOR = "ancestor"
    DELIVERY = "delivery"


@dataclass(frozen=True)
class RowCut:
    """One ordinary cut: a subset of runtime nodes run once on its own schedule."""

    index: int
    kind: CutKind
    plan_id: str | None
    nodes: tuple[str, ...]


@dataclass(frozen=True)
class RowGatherStep:
    """One gather: the cut before it and the plan it runs.

    The final delivery cut carries ``plan=None``: it runs ordinary nodes after
    the last gather and runs no gather of its own.
    """

    plan: RowRepeatPlan | None
    before: RowCut


@dataclass
class RowExecutionResult:
    """The flat outputs, histories, task map and chat usage of an execution."""

    flat_outputs: dict[str, Any] = field(default_factory=dict)
    chat_histories: dict[str, Any] = field(default_factory=dict)
    task_node_map: dict[str, str] = field(default_factory=dict)
    chat_usage: StepUsage = field(
        default_factory=lambda: StepUsage(prompt_tokens=0, completion_tokens=0)
    )

    def as_connector_result(self) -> dict[str, Any]:
        return {
            "flat_outputs": self.flat_outputs,
            "chat_histories": self.chat_histories,
            "task_node_map": dict(self.task_node_map),
        }


class RowCutManager(Protocol):
    """The runtime-manager call each ordinary cut makes."""

    async def process_request(
        self,
        request_info: RequestInfo,
        schedule: Schedule,
        worker_ids: list[str],
    ) -> dict[str, Any]: ...


class RowGatherRunner(Protocol):
    """Runs one gather's plan over its bounded input rows and invariants."""

    async def run_gather(
        self,
        plan: RowRepeatPlan,
        rows: Sequence[JsonValue],
        invariants: Mapping[str, list[JsonValue]],
        request_info: RequestInfo,
    ) -> GatherOutcome: ...

    async def before_cut(self, worker_ids: frozenset[str]) -> None:
        """Release any gather resource a competing cut on ``worker_ids`` needs."""
        ...


class _UnconfiguredGather:
    async def run_gather(
        self,
        plan: RowRepeatPlan,
        rows: Sequence[JsonValue],
        invariants: Mapping[str, list[JsonValue]],
        request_info: RequestInfo,
    ) -> GatherOutcome:
        raise RowExecutionError(
            f"row repeat '{plan.authored_id}': no gather runner is configured"
        )

    async def before_cut(self, worker_ids: frozenset[str]) -> None:
        return None


def node_reads(node: RuntimeOp) -> set[str]:
    """Every runtime node id, inside or outside a cut, that ``node`` reads."""
    refs = set(node.dependencies) | set(_iter_data_spec_refs(node.data_spec))
    condition = node.condition
    if condition is not None:
        cond_node = condition.get("node")
        if isinstance(cond_node, str):
            refs.add(cond_node)
    return refs


def gather_nodes(graph: RuntimeGraph) -> set[str]:
    """The gather node ids of every row-repeat plan in ``graph``."""
    return {plan.gather_id for plan in graph.row_repeats.values()}


def ancestor_nodes(graph: RuntimeGraph, targets: Sequence[str]) -> set[str]:
    """Every node in ``graph`` that ``targets`` transitively read."""
    reached: set[str] = set()
    pending = [target for target in targets if target in graph.nodes]
    while pending:
        node_id = pending.pop()
        if node_id in reached:
            continue
        reached.add(node_id)
        for ref in node_reads(graph.nodes[node_id]):
            if ref in graph.nodes and ref not in reached:
                pending.append(ref)
    return reached


def downstream_nodes(graph: RuntimeGraph, starts: Sequence[str]) -> set[str]:
    """Every node in ``graph`` that transitively reads one of ``starts``."""
    children: dict[str, list[str]] = {node_id: [] for node_id in graph.nodes}
    for node_id, node in graph.nodes.items():
        for ref in node_reads(node):
            if ref in children:
                children[ref].append(node_id)
    reached: set[str] = set()
    pending = [start for start in starts if start in graph.nodes]
    while pending:
        node_id = pending.pop()
        if node_id in reached:
            continue
        reached.add(node_id)
        pending.extend(child for child in children[node_id] if child not in reached)
    return reached


def boundary_targets(plan: RowRepeatPlan) -> list[str]:
    """The nodes whose values a gather's plan reads as input and invariants."""
    return [plan.input_id, *(binding.node for binding in plan.invariants)]


def decode_value(value: Any) -> Any:
    """Decode a coerced output value the way a worker list literal decodes it."""
    if not isinstance(value, str):
        return value
    try:
        decoded = json.loads(value)
    except ValueError:
        return value
    if isinstance(decoded, (dict, list)):
        return decoded
    return value


def _refuse_crossing_reader(node_id: str, entry: ColumnPlanEntry) -> None:
    """Refuse a crossing entry whose stage options a literal cannot carry."""
    options = {
        name: value
        for name, value in (
            ("path", entry.path),
            ("flatten", entry.flatten),
            ("grouped", entry.grouped),
            ("file", entry.file),
        )
        if value is not None
    }
    if not options:
        return
    raise RowExecutionError(
        f"row repeat crossing into node '{node_id}' entry '{entry.node}' sets"
        f" {sorted(options)}, which a crossing literal cannot carry"
    )


def _rows_from_flat(value: Any, node_id: str, where: str) -> list[JsonValue]:
    """The row list one boundary node's flat output holds.

    A whole-result list Lambda archives as one coerced JSON text holding the
    whole list; a per-row list holds one value per row.
    """
    if not isinstance(value, list):
        raise RowExecutionError(
            f"row repeat '{where}': node '{node_id}' is not a list output"
        )
    if len(value) == 1 and isinstance(value[0], str):
        try:
            parsed = json.loads(value[0])
        except ValueError:
            parsed = None
        if isinstance(parsed, list):
            return [decode_value(item) for item in parsed]
    return [decode_value(item) for item in value]


def boundary_literals(
    graph: RuntimeGraph, plan: RowRepeatPlan
) -> dict[str, list[JsonValue]]:
    """Literal boundary values the gather node carries for plain input refs.

    A repeat whose input or invariant is a workflow or data input has no
    runtime node for that ref; its gather node's plan carries the literal
    values in boundary order. Every boundary ref missing from ``graph.nodes``
    maps to one such literal entry, in order.
    """
    missing = list(
        dict.fromkeys(
            target for target in boundary_targets(plan) if target not in graph.nodes
        )
    )
    if not missing:
        return {}
    gather = graph.nodes.get(plan.gather_id)
    data_spec = None if gather is None else gather.data_spec
    literals = (
        [entry for entry in data_spec.plan if entry.kind is PlanKind.LITERAL]
        if isinstance(data_spec, PythonData)
        else []
    )
    if len(literals) != len(missing):
        raise RowExecutionError(
            f"row repeat '{plan.authored_id}': gather node '{plan.gather_id}'"
            f" carries {len(literals)} literal input(s) for {len(missing)}"
            f" boundary node(s) missing from the runtime graph: {missing}"
        )
    return {
        target: [decode_value(value) for value in (entry.values or [])]
        for target, entry in zip(missing, literals, strict=True)
    }


class RowExecution:
    """Runs the ordinary cuts and gathers of one row-repeat job."""

    def __init__(
        self,
        manager: RowCutManager,
        gather_runner: RowGatherRunner | None = None,
    ) -> None:
        self._manager = manager
        self._gather = gather_runner or _UnconfiguredGather()

    @staticmethod
    def has_row_repeats(request_info: RequestInfo) -> bool:
        return bool(request_info.runtime_graph.row_repeats)

    def validate(self, request_info: RequestInfo) -> None:
        graph = request_info.runtime_graph
        plans = graph.row_repeats
        if not plans:
            return
        known = set(graph.nodes)
        gathers = gather_nodes(graph)
        for plan in plans.values():
            if plan.gather_id not in known:
                raise RowExecutionError(
                    f"row repeat '{plan.authored_id}': gather node"
                    f" '{plan.gather_id}' is not in the runtime graph"
                )
            boundary_literals(graph, plan)
            if plan.input_id == plan.gather_id:
                raise RowExecutionError(
                    f"row repeat '{plan.authored_id}': input and gather share id"
                    f" '{plan.gather_id}'"
                )
            for binding in plan.invariants:
                if binding.path:
                    raise RowExecutionError(
                        f"row repeat '{plan.authored_id}': invariant"
                        f" '{binding.name}' uses drill path '{binding.path}', which"
                        " a row repeat does not support"
                    )
            if plan.input_id in gathers:
                raise RowExecutionError(
                    f"row repeat '{plan.authored_id}': input node '{plan.input_id}'"
                    " is a gather node of another repeat"
                )

    def ordered_plans(self, graph: RuntimeGraph) -> list[RowRepeatPlan]:
        """The plans in an order where every gather runs after its inputs.

        A plan is ready once every gather its input or invariants transitively
        read has already run, including gathers reached through ordinary nodes.
        """
        gathers = gather_nodes(graph)
        order: list[RowRepeatPlan] = []
        placed: set[str] = set()
        remaining = dict(graph.row_repeats)
        while remaining:
            ready = [
                plan
                for plan in remaining.values()
                if (ancestor_nodes(graph, boundary_targets(plan)) & gathers)
                - {plan.gather_id}
                <= placed
            ]
            if not ready:
                raise RowExecutionError(
                    f"row repeat plans have a cycle: {sorted(remaining)}"
                )
            ready.sort(key=lambda plan: plan.plan_id)
            plan = ready[0]
            order.append(plan)
            placed.add(plan.gather_id)
            del remaining[plan.plan_id]
        return order

    def plan_cuts(self, graph: RuntimeGraph) -> list[RowGatherStep]:
        """The cuts before each gather, in execution order.

        Every ordinary node is placed in exactly one cut: a node before a
        gather if it is an ancestor of that gather's input or invariants and
        has not run yet; every other ordinary node lands in the final delivery
        cut, which runs after the last gather.
        """
        gathers = gather_nodes(graph)
        steps: list[RowGatherStep] = []
        ran: set[str] = set()
        for plan in self.ordered_plans(graph):
            needed = ancestor_nodes(graph, boundary_targets(plan))
            cut_nodes = {
                node_id
                for node_id in needed
                if node_id not in gathers and node_id not in ran
            }
            nodes = tuple(
                node_id for node_id in graph.node_order if node_id in cut_nodes
            )
            steps.append(
                RowGatherStep(
                    plan=plan,
                    before=RowCut(
                        index=len(steps),
                        kind=CutKind.ANCESTOR,
                        plan_id=plan.plan_id,
                        nodes=nodes,
                    ),
                )
            )
            ran |= cut_nodes
        delivery = tuple(
            node_id
            for node_id in graph.node_order
            if node_id not in gathers and node_id not in ran
        )
        if delivery:
            steps.append(
                RowGatherStep(
                    plan=None,
                    before=RowCut(
                        index=len(steps),
                        kind=CutKind.DELIVERY,
                        plan_id=None,
                        nodes=delivery,
                    ),
                )
            )
        return steps

    def _projected_schedule(
        self,
        schedule: Schedule,
        nodes: Sequence[str],
    ) -> Schedule:
        keep = set(nodes)
        assignment: dict[str, list[str]] = {}
        for worker, worker_nodes in schedule.worker_assignment.items():
            kept = [node_id for node_id in worker_nodes if node_id in keep]
            if kept:
                assignment[worker] = kept
        assigned = {node_id for values in assignment.values() for node_id in values}
        missing = sorted(keep - assigned)
        if missing:
            raise RowExecutionError(
                f"schedule does not assign row cut node(s): {missing}"
            )
        return Schedule(worker_assignment=assignment)

    def _cut_graph(
        self,
        graph: RuntimeGraph,
        cut: RowCut,
        crossings: Mapping[str, list[Any]],
    ) -> RuntimeGraph:
        nodes: dict[str, RuntimeOp] = {}
        for node_id in cut.nodes:
            nodes[node_id] = self._inject_crossings(graph.nodes[node_id], crossings)
        output_node_map = {
            node_id: name
            for node_id, name in graph.output_node_map.items()
            if node_id in nodes
        }
        output_paths = {
            node_id: path
            for node_id, path in graph.output_paths.items()
            if node_id in nodes
        }
        for node_id in cut.nodes:
            if node_id not in output_node_map:
                output_node_map[node_id] = node_id
        return RuntimeGraph(
            nodes=nodes,
            node_order=list(cut.nodes),
            output_node_map=output_node_map,
            output_paths=output_paths,
        )

    def _inject_crossings(
        self, node: RuntimeOp, crossings: Mapping[str, list[Any]]
    ) -> RuntimeOp:
        outside = node_reads(node) & set(crossings)
        if not outside:
            return node
        data_spec = node.data_spec
        if not isinstance(data_spec, PythonData):
            raise RowExecutionError(
                f"row repeat crossing into node '{node.node_id}' of task type"
                f" '{node.task_type}' is not supported; only python plan inputs"
                " accept a crossing value"
            )
        new_plan: list[ColumnPlanEntry] = []
        injected: set[str] = set()
        for entry in data_spec.plan:
            if (
                entry.kind is PlanKind.STAGE
                and entry.node is not None
                and entry.node in crossings
            ):
                _refuse_crossing_reader(node.node_id, entry)
                new_plan.append(
                    ColumnPlanEntry(
                        kind=PlanKind.LITERAL,
                        values=list(crossings[entry.node]),
                        whole=entry.whole,
                        role=entry.role,
                        label=entry.label,
                    )
                )
                injected.add(entry.node)
            else:
                new_plan.append(entry)
        unsupported = sorted(outside - injected)
        if unsupported:
            raise RowExecutionError(
                f"row repeat crossing into node '{node.node_id}' reads"
                f" {unsupported} outside its python plan inputs; only list plan"
                " inputs are supported"
            )
        if node.condition is not None:
            raise RowExecutionError(
                f"row repeat crossing into condition of node '{node.node_id}' is"
                " not supported"
            )
        updated = data_spec.model_copy(update={"plan": new_plan})
        return node.model_copy(update={"data_spec": updated})

    async def _run_cut(
        self,
        request_info: RequestInfo,
        schedule: Schedule,
        graph: RuntimeGraph,
        cut: RowCut,
        result: RowExecutionResult,
    ) -> dict[str, Any]:
        if not cut.nodes:
            return {}
        cut_set = set(cut.nodes)
        crossings: dict[str, list[Any]] = {}
        for node_id in cut.nodes:
            for ref in node_reads(graph.nodes[node_id]):
                if ref in cut_set or ref not in graph.nodes:
                    continue
                if ref not in result.flat_outputs:
                    raise RowExecutionError(
                        f"row cut {cut.index} node '{node_id}' crosses to node"
                        f" '{ref}', which has produced no value"
                    )
                crossings[ref] = _rows_from_flat(
                    result.flat_outputs[ref], ref, f"cut {cut.index}"
                )
        sub_graph = self._cut_graph(graph, cut, crossings)
        sub_schedule = self._projected_schedule(schedule, cut.nodes)
        await self._gather.before_cut(frozenset(sub_schedule.worker_assignment))
        sub_info = RequestInfo(
            request_id=request_info.request_id,
            runtime_graphs=request_info.runtime_graphs,
            data_profile_graphs={},
            data_profile_sources=request_info.data_profile_sources,
            hardware_requirements=request_info.hardware_requirements,
            member_request_ids=set(request_info.member_request_ids),
            task_owner_members=request_info.task_owner_members,
            gpu_worker_ids=set(request_info.gpu_worker_ids),
        )
        sub_info.batch_id = f"{request_info.batch_id}:rowcut{cut.index}"
        sub_info.runtime_graph = sub_graph
        sub_info.data_profile_graph = RuntimeGraph(
            nodes={}, node_order=[], output_node_map={}
        )
        connector = await self._manager.process_request(
            sub_info, sub_schedule, list(sub_schedule.worker_assignment)
        )
        flat_outputs = connector["flat_outputs"]
        for node_id, value in flat_outputs.items():
            result.flat_outputs[node_id] = value
        task_map = connector["task_node_map"]
        if isinstance(task_map, dict):
            result.task_node_map.update(task_map)
        histories = connector["chat_histories"]
        for node_id, history in histories.items():
            result.chat_histories[node_id] = history
        return flat_outputs

    async def _run_gather(
        self,
        request_info: RequestInfo,
        step: RowGatherStep,
        result: RowExecutionResult,
    ) -> None:
        plan = step.plan
        if plan is None:
            raise RowExecutionError("a delivery cut runs no gather")
        literals = boundary_literals(request_info.runtime_graph, plan)
        rows = self._list_values(result, plan, plan.input_id, literals)
        invariants = {
            binding.name: self._list_values(result, plan, binding.node, literals)
            for binding in plan.invariants
        }
        outcome = await self._gather.run_gather(plan, rows, invariants, request_info)
        result.chat_usage = StepUsage(
            prompt_tokens=(
                result.chat_usage.prompt_tokens + outcome.usage.prompt_tokens
            ),
            completion_tokens=(
                result.chat_usage.completion_tokens + outcome.usage.completion_tokens
            ),
        )
        result.flat_outputs[plan.gather_id] = [json.dumps(list(outcome.rows))]

    @staticmethod
    def _list_values(
        result: RowExecutionResult,
        plan: RowRepeatPlan,
        node_id: str,
        literals: Mapping[str, list[JsonValue]],
    ) -> list[JsonValue]:
        if node_id in literals:
            return list(literals[node_id])
        if node_id not in result.flat_outputs:
            raise RowExecutionError(
                f"row repeat '{plan.authored_id}': node '{node_id}' has no output"
                " before its gather"
            )
        return _rows_from_flat(result.flat_outputs[node_id], node_id, plan.authored_id)

    async def execute(
        self,
        request_info: RequestInfo,
        schedule: Schedule,
        selected_workers: Sequence[str],
    ) -> RowExecutionResult:
        """Run every cut and gather and return the full execution result."""
        self.validate(request_info)
        graph = request_info.runtime_graph
        steps = self.plan_cuts(graph)
        result = RowExecutionResult()
        for step in steps:
            await self._run_cut(request_info, schedule, graph, step.before, result)
            if step.before.kind is CutKind.ANCESTOR:
                await self._run_gather(request_info, step, result)
        return result

    async def run(
        self,
        request_info: RequestInfo,
        schedule: Schedule,
        selected_workers: Sequence[str],
    ) -> dict[str, Any]:
        result = await self.execute(request_info, schedule, selected_workers)
        return result.as_connector_result()


def require_no_row_repeats(graphs: Iterable[RuntimeGraph], entry: str) -> None:
    """Refuse any graph with row repeats at an entry that cannot run them."""
    for graph in graphs:
        require_row_execution(graph, entry)
