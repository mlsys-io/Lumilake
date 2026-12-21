"""RowRepeatPlan lookups and the gather-node guard for row-repeat jobs.

A job whose runtime graph carries keyed row-repeat plans is executed by
``RowExecution``; every other execution entry refuses such a graph so a
repeat's template nodes are never submitted as ordinary whole-list tasks.
"""

from collections.abc import Iterable

from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan
from lumilake_server.runtime.runtime_graph import RuntimeGraph


class RowRepeatGuardError(RuntimeError):
    """A row-repeat graph reached an execution entry that cannot run it."""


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


def require_no_row_repeats(graphs: Iterable[RuntimeGraph], entry: str) -> None:
    """Refuse any graph with row repeats at an entry that cannot run them."""
    for graph in graphs:
        require_row_execution(graph, entry)


def graph_row_repeats(graphs: Iterable[RuntimeGraph]) -> dict[str, RowRepeatPlan]:
    """The row-repeat plans of every graph, keyed by plan id."""
    plans: dict[str, RowRepeatPlan] = {}
    for graph in graphs:
        for plan_id, plan in graph.row_repeats.items():
            plans[plan_id] = plan
    return plans
