"""Record reuse: one typed fingerprint, receipts, origins, job report and encoding."""

import hashlib
import json
import re
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MEMO_MOUNT_ENV = "LUMILAKE_MEMO_MOUNT"
"""Task environment naming the mounted snapshot file; absent means reuse is off."""

_DIGEST = re.compile(r"^(?:@)?sha256:[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReuseIneligible(StrEnum):
    """Why an op is not memoized under a workflow's ``reuse: true``."""

    DISABLED = "reuse_disabled"
    API = "api_task"
    RETRIEVAL = "retrieval"
    EMBEDDING = "embedding"
    UNSEEDED = "unseeded_sampling"
    KEYED_SEED = "keyed_seed_function"
    AGGREGATE = "aggregate_table"
    UNPINNED = "unpinned_revision"
    UNSUPPORTED = "unsupported_op"
    UNSUPPORTED_INPUT = "unsupported_input"
    UNAVAILABLE_VERSION = "unavailable_version"


class ReuseDisposition(StrEnum):
    """How a task produced one unit: from the cache or by computing it."""

    SERVED = "served"
    COMPUTED = "computed"


class MemoFingerprint(_Strict):
    """One op kind's identity: runtime and execution image, plus semantic digest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["python_step", "model_op"]
    runtime_version: str = Field(min_length=1)
    image_digest: str
    semantic: str

    @field_validator("image_digest")
    @classmethod
    def _digest(cls, value: str) -> str:
        if not _DIGEST.fullmatch(value):
            raise ValueError(f"execution image digest {value!r} is not sha256")
        return value


class UnitReceipt(_Strict):
    """One task output position's memo disposition, kept beside ``value.items``."""

    key: str
    disposition: ReuseDisposition
    unit_index: int = Field(ge=0)


class Origin(_Strict):
    """The job, workflow, task and unit position that produced a cached value."""

    job_id: str
    workflow_id: str
    task_id: str
    unit_index: int = Field(ge=0)


class ServedPosition(_Strict):
    """One output position of one consumer op served from a cached origin."""

    consumer_op: str
    position: int = Field(ge=0)
    origin: Origin


class OpReuse(_Strict):
    """One op's reuse counts, reasons, clashes and served positions."""

    op: str
    positions_served: int = 0
    positions_computed: int = 0
    unique_keys_computed: int = 0
    engine_calls: int = 0
    ineligible: list[ReuseIneligible] = Field(default_factory=list)
    clashes: list[str] = Field(default_factory=list)
    served: list[ServedPosition] = Field(default_factory=list)
    reuse_unavailable: str | None = None


class JobReuse(_Strict):
    """The typed ``reuse`` field of the job record and response."""

    ops: list[OpReuse] = Field(default_factory=list)


def is_commit_revision(revision: str) -> bool:
    """Whether ``revision`` pins a commit rather than a mutable branch or tag."""
    return bool(_COMMIT.fullmatch(revision))


def encode(value: Any) -> str:
    """Order-preserving JSON: dict insertion order is part of the encoding."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def semantic_digest(fields: Any) -> str:
    """``sha256`` of explicitly named semantic fields in sorted key order."""
    text = json.dumps(
        fields,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint_digest(fingerprint: MemoFingerprint) -> str:
    """``sha256`` of the fingerprint's fields in sorted key order."""
    return semantic_digest(fingerprint.model_dump(mode="json"))


def unit_key(fingerprint: MemoFingerprint, unit_input: Any) -> str:
    """``sha256(fingerprint_digest || encode(unit_input))``."""
    body = fingerprint_digest(fingerprint) + encode(unit_input)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()
