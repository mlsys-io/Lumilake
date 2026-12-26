"""Standalone router step: each branch lambda and the shared partition step.

The task sources are ``scripts/route_branch_task.py`` and
``scripts/route_partition_task.py``, read back as text so lint and type checks
cover the programs the worker runs.
"""

from collections.abc import Sequence

from lumilake_server.ops.router_ops import (
    ERROR_BRANCH,
    RouterMatch,
    RouterRuleSpec,
    RouterSpec,
)
from lumilake_server.runtime.scripts.render import program, render


def _match_rule(rule: RouterRuleSpec) -> tuple[str, str | None]:
    """One rule as the match kind and expected value the helpers compare with."""
    if rule.match is RouterMatch.EMPTY:
        return (rule.match.value, None)
    return (rule.match.value, rule.value)


def branch_source(router: RouterSpec, branch: str) -> str:
    """The list-mode LambdaOp source that selects one ``branch`` of a router."""
    names = [rule.branch for rule in router.rules]
    tests = [_match_rule(rule) for rule in router.rules]
    error = branch == ERROR_BRANCH and router.error_branch
    skip: list[tuple[str, str | None]] = tests
    keep: tuple[str, str | None] | None = None
    if not error and branch in names:
        own = names.index(branch)
        skip, keep = tests[:own], tests[own]
    return render(
        program("route_branch_task"),
        {
            "__LABEL__": f"{router.id}.{branch}",
            "__PATH__": router.path,
            "__SKIP__": [] if error else skip,
            "__KEEP__": None if error else keep,
            "__ERROR__": error,
        },
    )


def partition_source(router: RouterSpec, branches: Sequence[str] | None = None) -> str:
    """The list-mode LambdaOp source that partitions rows into ``branches``.

    It returns ``{"branches": {branch: [rows...]}}``; each consumer of a
    branch projects that branch list through the partition's result. A row
    whose matched branch is not emitted is dropped from the result.
    """
    return render(
        program("route_partition_task"),
        {
            "__LABEL__": router.id,
            "__PATH__": router.path,
            "__NAMES__": list(router.branches if branches is None else branches),
            "__RULES__": [(rule.branch, _match_rule(rule)) for rule in router.rules],
            "__DEFAULT__": router.default_branch,
            "__ERROR__": router.error_branch,
            "__ERROR_NAME__": ERROR_BRANCH,
        },
    )
