"""Explicit semantic projection of a standalone python step to its fingerprint."""

import hashlib

from lumilake_server.data_specs import ColumnPlanEntry, PythonData, PythonMode
from lumilake_server.runtime.memo import MemoFingerprint, semantic_digest


def _slot(entry: ColumnPlanEntry) -> dict[str, object]:
    """One input slot descriptor; values and upstream names stay out."""
    return {
        "kind": entry.kind.value,
        "path": entry.path,
        "role": entry.role,
        "flatten": entry.flatten,
        "grouped": entry.grouped,
        "whole": entry.whole,
        "label": entry.label,
    }


def _policy(spec: PythonData) -> dict[str, object]:
    join = spec.join
    return {
        "mode": (spec.mode or PythonMode.ROW).value,
        "by": spec.by,
        "on_fail": spec.on_fail.value,
        "on_empty": spec.on_empty.value,
        "parse": (
            spec.parse.model_dump(mode="json", exclude_none=True)
            if spec.parse is not None
            else None
        ),
        "template": spec.template,
        "join": (
            {
                "by": join.by,
                "row_key": join.row_key,
                "how": join.how.value,
                "require_match": join.require_match,
                "cardinality": join.cardinality.value,
                "on_missing": join.on_missing.value,
                "inputs": join.inputs,
                "attach": join.attach,
            }
            if join is not None
            else None
        ),
    }


def python_fingerprint(
    spec: PythonData, runtime_version: str, image_digest: str
) -> MemoFingerprint:
    """The fingerprint of a standalone python step's typed PythonData."""
    code = spec.code or ""
    fields = {
        "fn_name": spec.fn_name,
        "code_digest": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "policy": _policy(spec),
        "slots": [_slot(entry) for entry in spec.plan],
    }
    return MemoFingerprint(
        kind="python_step",
        runtime_version=runtime_version,
        image_digest=image_digest,
        semantic=semantic_digest(fields),
    )
