"""Router expansion: one list-mode lambda document per branch."""

import re
from collections.abc import Sequence

from lumilake_server.data_specs import PythonMode
from lumilake_server.ops.router_ops import (
    ERROR_BRANCH,
    RouterSpec,
    branch_lambda_code,
    partition_lambda_code,
)

from .constructs import DocumentOp, LambdaDoc, RouterOp

__all__ = ["branch_outputs_of", "expand_routers"]

_PLAIN_ID_RE = re.compile(r"^\w+$")


def branch_outputs_of(router: RouterSpec, outputs: Sequence[str]) -> frozenset[str]:
    """The branches of ``router`` named directly as outputs (``<id>.<branch>``).

    One partition node archives one output name, so a router with more than one
    such output falls back to per-branch steps.
    """
    prefix = f"{router.id}."
    return frozenset(
        ref[len(prefix) :]
        for ref in outputs
        if ref.startswith(prefix) and ref[len(prefix) :] in router.branches
    )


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
        partition_code = partition_lambda_code(entry)
        for branch in entry.branches:
            expanded.append(
                LambdaDoc(
                    id=f"{entry.id}.{branch}",
                    op="LambdaOp",
                    inputs=entry.inputs,
                    mode=PythonMode.LIST,
                    fn_name=f"route_{branch}",
                    code=branch_lambda_code(entry, branch),
                    clears_markers=branch != ERROR_BRANCH,
                    partition_of=entry.id,
                    partition_branch=branch,
                    partition_code=partition_code,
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
