"""Router expansion: one list-mode lambda document per branch."""

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from lumilake_server.data_specs import PythonMode, placeholder_references
from lumilake_server.ops.router_ops import ERROR_BRANCH, RouterSpec
from lumilake_server.ops.util_ops import RouterPartition
from lumilake_server.runtime.router_step import branch_source, partition_source

from .constructs import DocumentOp, LambdaDoc, RouterOp
from .yaml_workflow import YamlOutput

__all__ = ["expand_routers", "referenced_ids"]

_PLAIN_ID_RE = re.compile(r"^\w+$")


def expand_routers(
    ops: Sequence[DocumentOp],
    copied: frozenset[str] = frozenset(),
    referenced: set[str] | None = None,
) -> list[DocumentOp]:
    """Expand each typed router into its per-branch lambda documents.

    ``copied`` holds the ids of the routers an unrolled repeat copied; their
    ids carry the repeat and iteration, so they skip the undotted-name check.
    ``referenced`` names the ids the document reads, in the names ``ops``
    uses; a branch no reader names is not emitted, and ``None`` emits every
    branch.
    """
    expanded: list[DocumentOp] = []
    for entry in ops:
        if not isinstance(entry, RouterOp):
            expanded.append(entry)
            continue
        _check_name(entry, copied)
        branches = [
            branch
            for branch in entry.branches
            if referenced is None or f"{entry.id}.{branch}" in referenced
        ]
        partition_code = partition_source(entry, branches)
        for branch in branches:
            branch_id = f"{entry.id}.{branch}"
            expanded.append(
                LambdaDoc(
                    id=branch_id,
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


def referenced_ids(
    ops: Sequence[DocumentOp],
    outputs: Sequence[Any] = (),
    rename: Callable[[str | None, str], str | None] | None = None,
) -> set[str]:
    """Every id the document reads through an op or an output.

    A reference field is every string an entry's own fields hold, so a
    field this scan does not name still keeps the id it reads. A raw
    ``${node.path}`` placeholder contributes the name it writes as written.
    ``rename(referrer, ref)`` maps a name to the name its reader uses (a
    repeat's iteration frame), or ``None``.
    """
    refs: set[str] = set()
    for entry in ops:
        reads = set(entry.inputs)
        if not isinstance(entry, RouterOp):
            reads.update(_entry_refs(entry))
        refs.update(_resolve(reads, rename, entry.id))
        refs.update(placeholder_references(entry))
    for out in outputs:
        ref = _output_ref(out)
        if ref:
            refs.update(_resolve({ref}, rename, None))
    return refs


def _resolve(
    reads: set[str],
    rename: Callable[[str | None, str], str | None] | None,
    referrer: str | None,
) -> set[str]:
    if rename is None:
        return reads
    mapped: set[str] = set()
    for ref in reads:
        target = rename(referrer, ref)
        mapped.add(ref if target is None else target)
    return mapped


def _output_ref(out: Any) -> str:
    if isinstance(out, YamlOutput):
        return out.ref
    if isinstance(out, str):
        return out
    return ""


def _entry_refs(entry: DocumentOp) -> set[str]:
    """Every string an entry's own fields hold, beyond its ``inputs``."""
    dumped = entry.model_dump(exclude_unset=True, exclude={"id", "op", "inputs"})
    return _strings(dumped)


def _strings(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, Mapping):
        return {text for item in value.values() for text in _strings(item)}
    if isinstance(value, (list, tuple)):
        return {text for item in value for text in _strings(item)}
    return set()


def _check_name(router: RouterSpec, copied: frozenset[str]) -> None:
    """A router written by the user is undotted; a copied one carries its ids."""
    if router.id in copied or _PLAIN_ID_RE.match(router.id):
        return
    raise ValueError(
        f"RouterOp '{router.id}' id: must be letters, digits or underscores,"
        f" got {router.id!r}"
    )
