"""Router expansion: one list-mode lambda document per branch."""

import re
from collections.abc import Sequence

from lumilake_server.data_specs import PythonMode
from lumilake_server.ops.router_ops import ERROR_BRANCH, RouterSpec
from lumilake_server.ops.util_ops import RouterPartition
from lumilake_server.runtime.router_step import branch_source, partition_source

from .constructs import DocumentOp, LambdaDoc, RouterOp

__all__ = ["expand_routers"]

_PLAIN_ID_RE = re.compile(r"^\w+$")


def expand_routers(
    ops: Sequence[DocumentOp], copied: frozenset[str] = frozenset()
) -> list[DocumentOp]:
    """Expand each typed router into its per-branch lambda documents.

    ``copied`` holds the ids of the routers an unrolled repeat copied; their
    ids carry the repeat and iteration, so they skip the undotted-name check.
    """
    expanded: list[DocumentOp] = []
    for entry in ops:
        if not isinstance(entry, RouterOp):
            expanded.append(entry)
            continue
        _check_name(entry, copied)
        partition_code = partition_source(entry)
        for branch in entry.branches:
            expanded.append(
                LambdaDoc(
                    id=f"{entry.id}.{branch}",
                    op="LambdaOp",
                    inputs=entry.inputs,
                    mode=PythonMode.LIST,
                    fn_name="route_branch",
                    code=branch_source(entry, branch),
                    clears_markers=branch != ERROR_BRANCH,
                    partition=RouterPartition(
                        router=entry.id, branch=branch, code=partition_code
                    ),
                )
            )
    return expanded


def _check_name(router: RouterSpec, copied: frozenset[str]) -> None:
    """A router written by the user is undotted; a copied one carries its ids."""
    if router.id in copied or _PLAIN_ID_RE.match(router.id):
        return
    raise ValueError(
        f"RouterOp '{router.id}' id: must be letters, digits or underscores,"
        f" got {router.id!r}"
    )
