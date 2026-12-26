"""Template-driven dynamic rounds: declared round bodies rendered per round.

A template round has a fixed body instead of a planner proposal. The spec
declares ``first`` (round 1), ``next`` (every later round) and the export
whose emptiness stops the loop; ``{{round}}`` renders to the round's
zero-based suffix and ``{{prev}}`` is one less, and this module renders a
body, validates a template at submit, and builds the per-round state the job
loop delegates to.
"""

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictStr, ValidationError

from lumilake_server import paths
from lumilake_server.dynamic.driver import (
    DriverProtocolError,
    SubgraphPlan,
    entries_of,
    resolve_subgraph,
    validate_emitted_subgraph,
)
from lumilake_server.dynamic.library import LibraryEntry
from lumilake_server.ops.entries import (
    JoinOpEntry,
    LambdaOpEntry,
    OpEntry,
)
from lumilake_server.ops.spec_validation import describe_errors
from lumilake_server.parser.constructs import LambdaDoc
from lumilake_server.parser.routers import expand_routers, referenced_ids
from lumilake_server.runtime.python_step import WHOLE_RESULT_MODES

_ROUND = "{{round}}"
_PREV = "{{prev}}"


class TemplateBody(BaseModel):
    """One authored round body: its op mappings and its exports, unrendered."""

    model_config = ConfigDict(extra="forbid")

    ops: list[dict[str, Any]]
    export: list[str] = []


class DriverTemplate(BaseModel):
    """Fixed ``first``/``next`` round bodies and the export that stops the loop."""

    model_config = ConfigDict(extra="forbid")

    first: TemplateBody
    next: TemplateBody
    stop_when_empty: StrictStr


def _render_string(value: str, suffix: int) -> str:
    """Substitute the placeholders in one string of a template body."""
    return value.replace(_ROUND, str(suffix)).replace(_PREV, str(suffix - 1))


def _render_value(value: Any, suffix: int) -> Any:
    """Render the placeholders in a mapping, list or string."""
    if isinstance(value, str):
        return _render_string(value, suffix)
    if isinstance(value, list):
        return [_render_value(item, suffix) for item in value]
    if isinstance(value, dict):
        return {key: _render_value(item, suffix) for key, item in value.items()}
    return value


def render_body(body: TemplateBody, round_number: int) -> SubgraphPlan:
    """The one-based round's validated plan, carrying its authored op mappings."""
    if round_number < 1:
        raise DriverProtocolError("template rounds start at 1")
    suffix = round_number - 1
    ops = [_render_value(op, suffix) for op in body.ops]
    export = [_render_string(value, suffix) for value in body.export]
    try:
        plan = SubgraphPlan.model_validate(
            {"ops": ops, "export": export, "authored": ops}
        )
    except ValidationError as exc:
        raise DriverProtocolError(
            f"template round {round_number}: {describe_errors(exc)}"
        ) from exc
    return plan


def plan_for_round(template: DriverTemplate, round_number: int) -> SubgraphPlan:
    """Render ``first`` for round 1 and ``next`` for every later round."""
    body = template.first if round_number == 1 else template.next
    return render_body(body, round_number)


def stop_export(template: DriverTemplate, round_number: int) -> str:
    """The previous round's export id, which gates this round."""
    if round_number < 2:
        raise DriverProtocolError("stop_when_empty applies only after round 1")
    return _render_string(template.stop_when_empty, round_number - 1)


def archive_result_items(decoded: list[Any]) -> list[Any]:
    """Flatten a decoded whole-result export into the items it holds one level down."""
    items: list[Any] = []
    for value in decoded:
        if isinstance(value, list):
            items.extend(value)
        else:
            items.append(value)
    return items


def archived_element_count(items: list[Any]) -> int:
    """Count the rows an archived export holds, 0 when it returned none."""
    total = 0
    for item in items:
        held = item.get(paths.WHOLE_OUTPUT.name) if isinstance(item, dict) else item
        total += len(held) if isinstance(held, list) else 1
    return total


@dataclass(frozen=True)
class TemplateRound:
    """The state one template round hands to, and keeps for, the job loop:
    ``stop_export`` names the archived export whose element count decides
    whether the next round runs, and round 1 has none."""

    round_number: int
    stop_export: str | None
    plan: SubgraphPlan

    def record(self) -> dict[str, Any]:
        """The parent's stored plan record: the authored, rendered ops."""
        return {
            "next": "subgraph",
            "ops": self.plan.authored,
            "export": self.plan.export,
            "source": "template",
            "round": self.round_number,
        }

    def stopped(self, results: dict[str, list[Any]]) -> bool:
        """Whether the round before this one exported no rows."""
        if self.stop_export is None:
            return False
        return archived_element_count(results.get(self.stop_export) or []) == 0


def run_round(
    template: DriverTemplate,
    round_number: int,
    node_registry: dict[str, OpEntry],
) -> TemplateRound:
    """Render one round, refusing a stop export no earlier round registered."""
    export_id = None if round_number == 1 else stop_export(template, round_number)
    if export_id is not None and export_id not in node_registry:
        raise DriverProtocolError(
            f"stop export {export_id!r} is not in the node registry"
        )
    body = template.first if round_number == 1 else template.next
    return TemplateRound(
        round_number=round_number,
        stop_export=export_id,
        plan=render_body(body, round_number),
    )


def _require_export(plan: SubgraphPlan, export_id: str, round_number: int) -> None:
    if export_id not in plan.export:
        raise DriverProtocolError(
            f"stop_when_empty {export_id!r} must be exported by round {round_number}"
        )


def _require_row_list_export(op: OpEntry, export_id: str) -> None:
    """Require the stop export to be a whole-result LambdaOp or a JoinOp."""
    if isinstance(op, JoinOpEntry):
        return
    if not isinstance(op, LambdaOpEntry | LambdaDoc):
        raise DriverProtocolError(
            f"stop_when_empty {export_id!r} must be a LambdaOp or JoinOp, got {op.op!r}"
        )
    if op.mode not in WHOLE_RESULT_MODES:
        raise DriverProtocolError(
            f"stop_when_empty {export_id!r} must be a list, expand or reduce mode"
            f" LambdaOp or a JoinOp, got mode {op.mode!r}: only those exports read as"
            " an empty list"
        )


def round_referenced(
    template: DriverTemplate,
    round_number: int,
    library: dict[str, LibraryEntry] | None,
) -> set[str]:
    """The ids the round and the round after it read or export.

    A template is known whole, so a branch no rendered round names is not
    emitted, and a branch a later round reads is kept in the round that
    holds it. Only ``{{round}}`` and ``{{prev}}`` name a round's branches:
    the round itself and the round after it, whose renderings also hold
    every literal id of the body.
    """
    referenced: set[str] = set()
    for number in (round_number, round_number + 1):
        plan = plan_for_round(template, number)
        layout = resolve_subgraph(plan.ops, library)
        referenced |= referenced_ids(layout, plan.export)
    return referenced


def validate_template(
    template: DriverTemplate,
    library: dict[str, LibraryEntry] | None,
    *,
    max_nodes_per_round: int,
) -> None:
    """Validate a template at submit: rounds 1-3 and their stop exports."""
    plans = {number: plan_for_round(template, number) for number in (1, 2, 3)}
    _require_export(plans[1], stop_export(template, 2), 1)
    _require_export(plans[2], stop_export(template, 3), 2)
    registry: dict[str, OpEntry] = {}
    for number in (1, 2, 3):
        plan = plans[number]
        resolved_ops = resolve_subgraph(plan.ops, library)
        expanded = entries_of(
            expand_routers(
                resolved_ops,
                referenced=round_referenced(template, number, library),
            )
        )
        validate_emitted_subgraph(
            expanded,
            registry,
            max_nodes_per_round,
            export=plan.export,
            results={op_id: [] for op_id in registry},
        )
        registry.update({op.id: op for op in expanded})
    for number in (2, 3):
        export_id = stop_export(template, number)
        _require_row_list_export(registry[export_id], export_id)
