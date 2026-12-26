"""Record-reuse types shared by the runtime graph, the job record and storage."""

from enum import StrEnum
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field

MEMO_MOUNT_ENV = "LUMILAKE_MEMO_MOUNT"
IMAGE_DIGEST = r"^(?:@)?sha256:[0-9a-f]{64}$"
RUNTIME_VERSION = r"^[0-9][0-9A-Za-z._+-]*$"


class Scope(NamedTuple):
    org_id: str
    principal_id: str


class NodePathRead(NamedTuple):
    node: str | None
    path: str | None


class StoredValue(NamedTuple):
    value: bytes | None
    origin: str | None


class StoredRow(NamedTuple):
    fingerprint: str
    unit: str
    value: bytes | None
    origin: str | None


Rows = dict[str, dict[str, StoredValue]]


class MemoKind(StrEnum):
    PYTHON = "python_step"
    MODEL = "model_op"


class ReuseDisposition(StrEnum):
    SERVED = "served"
    COMPUTED = "computed"


class ReuseIneligible(StrEnum):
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
    MODEL_SHAPE = "unsupported_model_shape"
    UNAVAILABLE_VERSION = "unavailable_version"


class ReuseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MemoFingerprint(ReuseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: MemoKind
    runtime_version: str = Field(pattern=RUNTIME_VERSION)
    image_digest: str = Field(pattern=IMAGE_DIGEST)
    semantic: str


class UnitReceipt(ReuseModel):
    key: str
    disposition: ReuseDisposition


class Origin(ReuseModel):
    job_id: str
    workflow_id: str
    task_id: str
    unit_index: int = Field(ge=0)


class OpReuse(ReuseModel):
    op: str
    positions_served: int = 0
    positions_computed: int = 0
    unique_keys_computed: int = 0
    engine_calls: int = 0
    ineligible: list[ReuseIneligible] = Field(default_factory=list)
    clashes: list[str] = Field(default_factory=list)
    served: dict[str, Origin] = Field(default_factory=dict)
    reuse_unavailable: str | None = None
    reuse_partial: str | None = None


class JobReuse(ReuseModel):
    ops: list[OpReuse] = Field(default_factory=list)
    warning: str | None = None
