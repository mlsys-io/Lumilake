"""Record-reuse types shared by the runtime graph, the job record and storage."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

MEMO_MOUNT_ENV = "LUMILAKE_MEMO_MOUNT"
IMAGE_DIGEST = r"^(?:@)?sha256:[0-9a-f]{64}$"
RUNTIME_VERSION = r"^[0-9][0-9A-Za-z._+-]*$"

Scope = tuple[str, str]
Rows = dict[str, dict[str, tuple[bytes | None, str | None]]]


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


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MemoFingerprint(_M):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: MemoKind
    runtime_version: str = Field(pattern=RUNTIME_VERSION)
    image_digest: str = Field(pattern=IMAGE_DIGEST)
    semantic: str


class UnitReceipt(_M):
    key: str
    disposition: ReuseDisposition


class Origin(_M):
    job_id: str
    workflow_id: str
    task_id: str
    unit_index: int = Field(ge=0)


class OpReuse(_M):
    op: str
    positions_served: int = 0
    positions_computed: int = 0
    unique_keys_computed: int = 0
    engine_calls: int = 0
    ineligible: list[ReuseIneligible] = []
    clashes: list[str] = []
    served: dict[str, Origin] = {}
    reuse_unavailable: str | None = None


class JobReuse(_M):
    ops: list[OpReuse] = []
    warning: str | None = None
