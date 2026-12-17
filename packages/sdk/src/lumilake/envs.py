"""Environment-variable registry.

All module-level reads use safe defaults so ``from lumilake import envs``
succeeds in any environment. Server startup calls :func:`load_env_file_or_raise`
and :func:`validate`; SDK / CLI / deploy consumers do not.
"""

import logging
import math
import os
import re
from collections.abc import Mapping
from typing import Any, overload
from urllib.parse import urlsplit

from dotenv import find_dotenv, load_dotenv
from pydantic import TypeAdapter, ValidationError

# Side effect: pick up a .env if one exists. No raise — server callers
# that need the file invoke load_env_file_or_raise() explicitly.
_env_path = find_dotenv()
if _env_path:
    load_dotenv(_env_path)


def load_env_file_or_raise() -> None:
    """Raise if no .env exists and LUMILAKE_SKIP_DOTENV_CHECK is unset.

    Server startup calls this; SDK / CLI consumers do not.
    """
    if find_dotenv():
        return
    if os.environ.get("LUMILAKE_SKIP_DOTENV_CHECK"):
        return
    raise FileNotFoundError(
        "No .env file found. Copy .env.example to .env, or set "
        "LUMILAKE_SKIP_DOTENV_CHECK=1 if you are deploying via Docker "
        "where env vars are injected directly."
    )


# Logging — always-defaulted, safe to read on any consumer.
LUMILAKE_LOG_LEVEL: str = os.environ.get("LUMILAKE_LOG_LEVEL", "INFO")

# Optimizer used when a job omits its own ``optimizer`` field. Must resolve
# to a ``BaseOptimizer`` registered in ``OPTIMIZER_TYPES`` (built-in or
# plugin-registered). Types advertised only via an ``OptimizerProvider``
# are per-job only.
LUMILAKE_DEFAULT_OPTIMIZER: str = os.environ.get("LUMILAKE_DEFAULT_OPTIMIZER", "halo")

# Server-required (empty defaults; validate() enforces non-empty).
LUMILAKE_SERVER_HOST: str = os.environ.get("LUMILAKE_SERVER_HOST", "")
LUMILAKE_SERVER_PORT: int = int(os.environ.get("LUMILAKE_SERVER_PORT", "0") or "0")
RUNTIME_ORCHESTRATOR_URL: str = os.environ.get("LUMILAKE_RUNTIME_ORCHESTRATOR_URL", "")
RUNTIME_TOKEN: str | None = os.environ.get("LUMILAKE_RUNTIME_TOKEN") or None
"""Scheduler-internal FlowMesh credential.

Carries Lumilake's own identity for control-plane reads (worker enumeration,
profile fetches the scheduler needs to plan dispatch). Never used by HTTP
route handlers — those forward the per-request bearer.
"""
LUMILAKE_API_TRUSTED_ORIGINS: str = os.environ.get("LUMILAKE_API_TRUSTED_ORIGINS", "")
"""Comma-separated origins (scheme://host[:port]) the server may attach its
own PAT to for API-mode LLMChatOp calls, in addition to the always-trusted
``https://lum.id`` and the origin of ``LUMILAKE_API_DEFAULT_URL``.
A caller-selected endpoint outside this set must carry its own credential.
"""
LUMILAKE_API_DEFAULT_URL: str = (
    os.environ.get("LUMILAKE_API_DEFAULT_URL", "").strip()
    or "https://lum.id/llm/v1/chat/completions"
)
"""Chat-completions endpoint an API-mode LLMChatOp targets when its
``config.api.url`` is unset. An unset or empty value means the hosted
serving endpoint. Its origin is always trusted, so the server attaches
``LUMILAKE_RUNTIME_TOKEN`` to it like any allowlisted origin.
"""
LUMILAKE_REQUIRE_IDENTITY_PROVIDER: bool = os.environ.get(
    "LUMILAKE_REQUIRE_IDENTITY_PROVIDER", ""
).strip().lower() in {"1", "true", "yes", "on"}
LUMILAKE_RECOVER_IN_FLIGHT_JOBS: bool = os.environ.get(
    "LUMILAKE_RECOVER_IN_FLIGHT_JOBS", "1"
).strip().lower() in {"1", "true", "yes", "on"}
"""Whether server startup marks pending/running jobs as failed.

Default ``True`` for single-instance deployments (a crash leaves jobs
stuck in ``running``; failing them forward unblocks operators). Set to
``0`` in any HA / multi-instance deployment where a starting standby
must not clobber jobs the active instance is still running.

Default-on semantics: ``KEY=`` (explicit empty) and ``KEY=0`` both
disable, unlike ``LUMILAKE_REQUIRE_IDENTITY_PROVIDER`` whose default is
off and whose explicit-empty matches the unset case.
"""

# Server-tunable, defaulted.
LUMILAKE_JOB_MANAGER_TYPE: str = os.environ.get(
    "LUMILAKE_JOB_MANAGER_TYPE", "priority"
).lower()
# ``or "<default>"`` so an empty env value (KEY="" in .env) falls through
# to the default. ``os.environ.get(k, default)`` only uses ``default``
# when the key is *unset*; an empty-string value bypasses it and the
# subsequent ``int()`` / ``float()`` would crash.
LUMILAKE_OPTIMIZER_BATCH_SIZE: int = int(
    os.environ.get("LUMILAKE_OPTIMIZER_BATCH_SIZE") or "10"
)
LUMILAKE_QUEUE_QUANTUM_HIGH: int = int(
    os.environ.get("LUMILAKE_QUEUE_QUANTUM_HIGH") or "20"
)
LUMILAKE_QUEUE_QUANTUM_MEDIUM: int = int(
    os.environ.get("LUMILAKE_QUEUE_QUANTUM_MEDIUM") or "10"
)
LUMILAKE_QUEUE_QUANTUM_LOW: int = int(
    os.environ.get("LUMILAKE_QUEUE_QUANTUM_LOW") or "5"
)
LUMILAKE_STARVATION_LIMIT: int = int(os.environ.get("LUMILAKE_STARVATION_LIMIT") or "3")
LUMILAKE_BATCH_ACCUMULATION_SECONDS: float = float(
    os.environ.get("LUMILAKE_BATCH_ACCUMULATION_SECONDS") or "0"
)
LUMILAKE_CPU_WORKER_GROUP_SIZE: int = int(
    os.environ.get("LUMILAKE_CPU_WORKER_GROUP_SIZE") or "0"
)
LUMILAKE_GPU_WORKER_GROUP_SIZE: int = int(
    os.environ.get("LUMILAKE_GPU_WORKER_GROUP_SIZE") or "0"
)
# In-flight batches a worker may carry before the scheduler stops offering it.
# ``1`` admits a worker again only once the batch it was claimed for finishes;
# higher values queue the next batch on the worker, so its CPU work overlaps the
# current batch's GPU work.
LUMILAKE_DISPATCH_QUEUE_DEPTH: int = int(
    os.environ.get("LUMILAKE_DISPATCH_QUEUE_DEPTH") or "1"
)
# Whether dispatch filters selection by free capacity. Default on: an unrunnable
# batch is skipped in favour of runnable work. With ``0`` selection is
# capacity-blind, so a batch that no worker can run stalls dispatch
# (head-of-line blocking) until capacity frees.
LUMILAKE_CAPACITY_AWARE_SELECTION: bool = os.environ.get(
    "LUMILAKE_CAPACITY_AWARE_SELECTION", "1"
).strip().lower() in {"1", "true", "yes", "on"}
# Maximum idle age in seconds of a worker's last successful compatible local
# vLLM run for the scheduler to prefer it at claim. 0 disables the preference.
LUMILAKE_WARM_ENGINE_MAX_AGE_SECONDS: float = float(
    os.environ.get("LUMILAKE_WARM_ENGINE_MAX_AGE_SECONDS") or "45"
)

# Scheduling policy: "default" (per-user round-robin with affinity clustering),
# "fifo", "spt", "lpt", "plas", or "cohort_pack".
LUMILAKE_SCHEDULER_POLICY: str = (
    (os.environ.get("LUMILAKE_SCHEDULER_POLICY") or "default").strip().lower()
)
# JSON object of keyword arguments for the selected policy (docs/SCHEDULING.md
# lists each policy's arguments).
LUMILAKE_SCHEDULER_CUSTOM_ARGS: str = (
    os.environ.get("LUMILAKE_SCHEDULER_CUSTOM_ARGS") or "{}"
)
_SCHEDULER_CUSTOM_ARGS = TypeAdapter(dict[str, Any])


def scheduler_custom_args() -> dict[str, Any]:
    """The scheduler policy's arguments, as a validated JSON object."""
    return _SCHEDULER_CUSTOM_ARGS.validate_json(LUMILAKE_SCHEDULER_CUSTOM_ARGS)


# Analytic cost-model coefficients (see cost.py / docs/SCHEDULING.md S6).
LUMILAKE_COST_DB_SEC_PER_QUERY: float = float(
    os.environ.get("LUMILAKE_COST_DB_SEC_PER_QUERY") or "0.05"
)
LUMILAKE_COST_CPU_SEC_PER_NODE: float = float(
    os.environ.get("LUMILAKE_COST_CPU_SEC_PER_NODE") or "0.1"
)
LUMILAKE_COST_DEFAULT_MODEL_SIZE_B: float = float(
    os.environ.get("LUMILAKE_COST_DEFAULT_MODEL_SIZE_B") or "20"
)
LUMILAKE_COST_INPUT_QUERY_COUNT: int = int(
    os.environ.get("LUMILAKE_COST_INPUT_QUERY_COUNT") or "1"
)

LUMILAKE_POLL_TIMEOUT_SECONDS: float = float(
    os.environ.get("LUMILAKE_POLL_TIMEOUT_SECONDS") or "inf"
)
LUMILAKE_POLL_INTERVAL_SECONDS: float = float(
    os.environ.get("LUMILAKE_POLL_INTERVAL_SECONDS") or "5"
)
# How long the scheduler waits for a worker group to become available before
# giving up on a batch. Distinct from LUMILAKE_POLL_TIMEOUT_SECONDS, which
# bounds the completion poll for an already-running batch. A finite bound here
# stops an unfulfillable batch (e.g. a GPU batch with no GPU worker) from
# wedging the scheduler forever and starving every batch behind it.
LUMILAKE_WORKER_GROUP_WAIT_SECONDS: float = float(
    os.environ.get("LUMILAKE_WORKER_GROUP_WAIT_SECONDS") or "300"
)
# How many consecutive scheduler observations a partition must be
# A partition must be observed unsatisfiable against total cluster capacity
# across this many consecutive scheduler iterations AND for at least
# LUMILAKE_UNSATISFIABLE_DWELL_SECONDS before it is failed as permanently
# unsatisfiable. The observation count stops a single stale snapshot from
# arming the timer; the elapsed time is what actually survives a fleet blip
# (workers briefly deregistered), which can outlast many fast scheduler
# iterations. A genuinely impossible requirement (e.g. a gpu_model no worker
# has) is unsatisfiable on every observation and fails after the dwell.
# ~30s keeps the failure an order of magnitude faster than the pre-capacity
# worker-group wait while surviving a realistic deregistration.
LUMILAKE_UNSATISFIABLE_DWELL_OBSERVATIONS: int = int(
    os.environ.get("LUMILAKE_UNSATISFIABLE_DWELL_OBSERVATIONS") or "3"
)
LUMILAKE_UNSATISFIABLE_DWELL_SECONDS: float = float(
    os.environ.get("LUMILAKE_UNSATISFIABLE_DWELL_SECONDS") or "30"
)
LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS: float = float(
    os.environ.get("LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS") or "60"
)

# Data-plane routing via lumid.data. All DataRetrievalOps (sql, s3, agent
# modes) route through lumid-data-app. Data profiling (EXPLAIN cost
# estimation, S3 object listing, and live sampling) also routes through
# lumid-data-app. LUMID_DATA_URL is required for any workflow that contains
# a DataRetrievalOp or has profiling enabled. LUMID_DATA_TOKEN defaults to
# LUMILAKE_RUNTIME_TOKEN (the FlowMesh bearer) since most deploys use the
# same lum.id PAT for both; set LUMID_DATA_TOKEN explicitly to override
# (e.g. when FlowMesh is unauthenticated locally but lumid-data-app isn't).
LUMID_DATA_URL: str = os.environ.get("LUMID_DATA_URL", "").strip()
# URL embedded into DataRetrievalOp / s3-input FlowMesh tasks for the worker to
# reach lumid-data-app. Empty unless set; call sites fall back to LUMID_DATA_URL.
# Set it when workers reach lumid-data-app at a different address than the server
# does (e.g. the server uses an in-cluster Service name that the external worker
# fleet cannot resolve).
LUMID_DATA_WORKER_URL: str = os.environ.get("LUMID_DATA_WORKER_URL", "").strip()
LUMID_DATA_TOKEN: str | None = (
    os.environ.get("LUMID_DATA_TOKEN") or RUNTIME_TOKEN or None
)
# lum.id/data jobs API for submissions that carry ``lumid_job`` (docs/ENV.md).
LUMID_JOBS_URL: str = os.environ.get("LUMID_JOBS_URL", "").strip() or LUMID_DATA_URL
LUMID_JOBS_RUNTIME_KEY: str | None = os.environ.get("LUMID_JOBS_RUNTIME_KEY") or None
# ``or "<default>"`` covers the LUMID_DATA_TIMEOUT_SECONDS="" case —
# ``os.environ.get(k, default)`` returns "" if the key is set to empty,
# bypassing the default and crashing ``float("")``.
LUMID_DATA_TIMEOUT_SECONDS: float = float(
    os.environ.get("LUMID_DATA_TIMEOUT_SECONDS") or "30"
)

LUMILAKE_HTTP_TIMEOUT_SECONDS: float = float(
    os.environ.get("LUMILAKE_HTTP_TIMEOUT_SECONDS") or "300"
)
LUMILAKE_LOG_DOWNLOAD_SPOOL_MAX_MB: int = int(
    os.environ.get("LUMILAKE_LOG_DOWNLOAD_SPOOL_MAX_MB") or "16"
)
LUMILAKE_REMOTE_OPTIMIZER_URL: str = os.environ.get(
    "LUMILAKE_REMOTE_OPTIMIZER_URL", ""
).strip()

LUMILAKE_PLUGINS: tuple[str, ...] = tuple(
    plugin
    for raw in os.environ.get("LUMILAKE_PLUGINS", "").split(",")
    if (plugin := raw.strip())
)

LUMILAKE_DATA_PROFILE_NUM_TEST_QUERIES: int = int(
    os.environ.get("LUMILAKE_DATA_PROFILE_NUM_TEST_QUERIES", "1")
)
LUMILAKE_S3_PROFILE_COST_PER_FILE: float = float(
    os.environ.get("LUMILAKE_S3_PROFILE_COST_PER_FILE", "0.05")
)
LUMILAKE_S3_PROFILE_COST_PER_MIB: float = float(
    os.environ.get("LUMILAKE_S3_PROFILE_COST_PER_MIB", "0.01")
)
LUMILAKE_LOCAL_DATA_PROFILE_PLAN_VARIANTS: str = os.environ.get(
    "LUMILAKE_LOCAL_DATA_PROFILE_PLAN_VARIANTS",
    "default,prefer_index,prefer_seq,prefer_nestloop",
)
LUMILAKE_DISABLE_DATA_PROFILE: bool = os.environ.get(
    "LUMILAKE_DISABLE_DATA_PROFILE", ""
).strip().lower() in {"1", "true", "yes", "on"}
LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING: bool = os.environ.get(
    "LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING", ""
).strip().lower() in {"1", "true", "yes", "on"}


def _positive_float(name: str, raw: str | None, default: float) -> float:
    _log = logging.getLogger(__name__)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        _log.warning(
            "%s: could not parse %r as a float; using default %.1f",
            name,
            raw,
            default,
        )
        return default
    if not math.isfinite(value) or value <= 0:
        _log.warning(
            "%s: value %r is not a positive finite number; using default %.1f",
            name,
            raw,
            default,
        )
        return default
    return value


# vLLM runtime defaults
LUMILAKE_VLLM_MAX_NUM_BATCHED_TOKENS: int = int(
    os.environ.get("LUMILAKE_VLLM_MAX_NUM_BATCHED_TOKENS", "2048")
)
LUMILAKE_VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE: int = int(
    os.environ.get("LUMILAKE_VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE", "64")
)
LUMILAKE_VLLM_GPU_MEMORY_UTILIZATION: float = float(
    os.environ.get("LUMILAKE_VLLM_GPU_MEMORY_UTILIZATION", "0.9")
)
# 0 = use the model's native context length; > 0 caps it so the KV cache fits
# smaller-VRAM GPUs (a model's default max_model_len can demand more KV cache
# than fits after weights, failing vLLM engine init).
LUMILAKE_VLLM_MAX_MODEL_LEN: int = int(
    os.environ.get("LUMILAKE_VLLM_MAX_MODEL_LEN", "0")
)


S3_DATA_PREFIX: str | None = os.getenv("S3_DATA_PREFIX")
S3_ARCHIVE_PREFIX: str | None = os.getenv("S3_ARCHIVE_PREFIX")

# Job-history index backend. "blob" (default) keeps the historical behaviour:
# jobs_index.json / output_index.json are single blobs rewritten in full on
# every save. "sqlite" moves ONLY those two indexes into a local SQLite file;
# job records and artifacts stay in blob storage either way.
#
# The blob index is O(n)-per-write and unbounded, so it eventually exceeds the
# lumid-data blob quota and every submission fails with HTTP 413. See
# SqliteJobStorage for the full rationale.
LUMILAKE_JOB_INDEX_BACKEND: str = (
    os.environ.get("LUMILAKE_JOB_INDEX_BACKEND", "blob").strip().lower()
)

# Where the SQLite index lives. Must be a real block device -- SQLite locking
# is not safe on NFS. Defaults alongside the plugin's existing lumid_acl.sqlite.
LUMILAKE_JOB_INDEX_DB_PATH: str = os.environ.get(
    "LUMILAKE_JOB_INDEX_DB_PATH", "/app/plugin-data/jobs.sqlite"
)

# Prune TERMINAL jobs (completed/failed/cancelled) older than this many days.
# 0 disables pruning. Pending/running rows are never pruned regardless of age.
LUMILAKE_JOB_INDEX_RETENTION_DAYS: int = int(
    os.environ.get("LUMILAKE_JOB_INDEX_RETENTION_DAYS", "90")
)

FLOWMESH_OUTPUT_DESTINATION: str = os.environ.get(
    "LUMILAKE_FLOWMESH_OUTPUT_DESTINATION", "local"
)

LUMILAKE_REGISTRY: str = os.environ.get("LUMILAKE_REGISTRY", "ghcr.io/mlsys-io")
LUMILAKE_IMAGE_TAG: str = os.environ.get("LUMILAKE_IMAGE_TAG", "")
# Name of the deploy stack, which becomes the Compose project name and the
# name carried in every container, volume and worker name the stack creates.
# Empty by default, giving the bare names (``lumilake-server``, ...).
LUMILAKE_STACK_NAME: str = os.environ.get("LUMILAKE_STACK_NAME", "")


@overload
def get_lumilake_timeout(
    default: float,
    environ: Mapping[str, str] | None = None,
) -> float: ...


@overload
def get_lumilake_timeout(
    default: None = None,
    environ: Mapping[str, str] | None = None,
) -> float | None: ...


def get_lumilake_timeout(
    default: float | None = None,
    environ: Mapping[str, str] | None = None,
) -> float | None:
    """Return the current SDK/CLI timeout override, if valid."""
    source = os.environ if environ is None else environ
    raw = source.get("LUMILAKE_TIMEOUT")
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def get_lumilake_base_url(environ: Mapping[str, str] | None = None) -> str | None:
    source = os.environ if environ is None else environ
    return source.get("LUMILAKE_BASE_URL") or None


def get_lumilake_api_key(environ: Mapping[str, str] | None = None) -> str | None:
    """Bearer presented to the Lumilake server's IdentityProvider plugin."""
    source = os.environ if environ is None else environ
    raw = source.get("LUMILAKE_API_KEY")
    if not raw:
        return None
    stripped = raw.strip()
    return stripped or None


HARDWARE_CPU_REQUIREMENT: int = int(os.environ.get("HARDWARE_CPU_REQUIREMENT", "8"))
HARDWARE_MEMORY_REQUIREMENT: str = os.environ.get("HARDWARE_MEMORY_REQUIREMENT", "16Gi")
HARDWARE_GPU_REQUIREMENT: int = int(os.environ.get("HARDWARE_GPU_REQUIREMENT", "1"))
HARDWARE_GPU_MEMORY_REQUIREMENT: str = os.environ.get(
    "HARDWARE_GPU_MEMORY_REQUIREMENT", "8Gi"
)


def _absolute_http_url(value: str) -> bool:
    parts = urlsplit(value)
    return parts.scheme.lower() in {"http", "https"} and bool(parts.hostname)


_STACK_NAME_PATTERN = re.compile(r"[a-z0-9](?:[a-z0-9_-]{0,46}[a-z0-9])?")

# FlowMesh names an unnamed bundled deployment's stack ``lumilake``.
RESERVED_STACK_NAMES: frozenset[str] = frozenset({"lumilake"})


def valid_stack_name(name: str) -> bool:
    """Return True when ``name`` names this deployment's own stack.

    FlowMesh strips leading and trailing ``-``, ``_`` and ``.`` from its
    suffix and truncates it to 48 characters, so the pattern ends in a letter
    or digit and allows 48 characters at most; a longer or trailing-punctuation
    name would share its FlowMesh stack with another deployment.
    """
    return (
        bool(_STACK_NAME_PATTERN.fullmatch(name)) and name not in RESERVED_STACK_NAMES
    )


def stack_name_requirement(name: str) -> str:
    """Return the rule a stack name must meet, naming ``name``."""
    return (
        f"LUMILAKE_STACK_NAME={name!r} must be lowercase letters, digits, "
        "hyphens and underscores, starting and ending with a letter or digit, "
        "at most 48 characters, and not `lumilake`, which unnamed bundled "
        "deployments use"
    )


def validate() -> None:
    """Enforce required env vars and valid value ranges.

    Raises ``ValueError`` on the first problem.
    """
    required = {
        "LUMILAKE_SERVER_HOST": LUMILAKE_SERVER_HOST,
        "LUMILAKE_RUNTIME_ORCHESTRATOR_URL": RUNTIME_ORCHESTRATOR_URL,
    }
    for name, value in required.items():
        if not value:
            raise ValueError(f"{name} is required and must be non-empty")
    if LUMILAKE_REQUIRE_IDENTITY_PROVIDER and not RUNTIME_TOKEN:
        raise ValueError(
            "LUMILAKE_RUNTIME_TOKEN is required when "
            "LUMILAKE_REQUIRE_IDENTITY_PROVIDER is set; the scheduler needs "
            "a server-internal FlowMesh credential for control-plane reads."
        )
    if LUMILAKE_SERVER_PORT <= 0:
        raise ValueError("LUMILAKE_SERVER_PORT must be a positive integer")
    if not _absolute_http_url(LUMILAKE_API_DEFAULT_URL):
        raise ValueError(
            "LUMILAKE_API_DEFAULT_URL must be an absolute http or https URL "
            f"with a host; got {LUMILAKE_API_DEFAULT_URL!r}"
        )

    if LUMILAKE_JOB_MANAGER_TYPE not in ("priority",):
        raise ValueError("LUMILAKE_JOB_MANAGER_TYPE must be 'priority'")
    if LUMILAKE_COST_DB_SEC_PER_QUERY <= 0:
        raise ValueError("LUMILAKE_COST_DB_SEC_PER_QUERY must be > 0")
    if LUMILAKE_COST_CPU_SEC_PER_NODE <= 0:
        raise ValueError("LUMILAKE_COST_CPU_SEC_PER_NODE must be > 0")
    if LUMILAKE_COST_DEFAULT_MODEL_SIZE_B <= 0:
        raise ValueError("LUMILAKE_COST_DEFAULT_MODEL_SIZE_B must be > 0")
    if LUMILAKE_COST_INPUT_QUERY_COUNT <= 0:
        raise ValueError("LUMILAKE_COST_INPUT_QUERY_COUNT must be > 0")
    try:
        scheduler_custom_args()
    except ValidationError as exc:
        raise ValueError(
            "LUMILAKE_SCHEDULER_CUSTOM_ARGS must be a JSON object"
        ) from exc
    if LUMILAKE_STARVATION_LIMIT < 0:
        raise ValueError("LUMILAKE_STARVATION_LIMIT must be >= 0")
    if LUMILAKE_BATCH_ACCUMULATION_SECONDS < 0:
        raise ValueError("LUMILAKE_BATCH_ACCUMULATION_SECONDS must be >= 0")
    if LUMILAKE_CPU_WORKER_GROUP_SIZE < 0:
        raise ValueError("LUMILAKE_CPU_WORKER_GROUP_SIZE must be >= 0")
    if LUMILAKE_GPU_WORKER_GROUP_SIZE < 0:
        raise ValueError("LUMILAKE_GPU_WORKER_GROUP_SIZE must be >= 0")
    if LUMILAKE_DISPATCH_QUEUE_DEPTH < 1:
        raise ValueError("LUMILAKE_DISPATCH_QUEUE_DEPTH must be >= 1")
    if LUMILAKE_CPU_WORKER_GROUP_SIZE == 0 and LUMILAKE_GPU_WORKER_GROUP_SIZE == 0:
        raise ValueError(
            "At least one of LUMILAKE_CPU_WORKER_GROUP_SIZE or "
            "LUMILAKE_GPU_WORKER_GROUP_SIZE must be > 0"
        )
    if LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS <= 0:
        raise ValueError("LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS must be > 0")
    if LUMID_DATA_TIMEOUT_SECONDS <= 0:
        raise ValueError("LUMID_DATA_TIMEOUT_SECONDS must be > 0")
    if LUMILAKE_HTTP_TIMEOUT_SECONDS <= 0:
        raise ValueError("LUMILAKE_HTTP_TIMEOUT_SECONDS must be > 0")
    if os.environ.get("LUMID_DATA_TOKEN") is None and RUNTIME_TOKEN is not None:
        logging.getLogger(__name__).warning(
            "LUMID_DATA_TOKEN is unset; falling back to LUMILAKE_RUNTIME_TOKEN. "
            "Set LUMID_DATA_TOKEN explicitly when FlowMesh and lumid-data-app "
            "live at different trust boundaries."
        )
    if LUMILAKE_STACK_NAME and not valid_stack_name(LUMILAKE_STACK_NAME):
        raise ValueError(stack_name_requirement(LUMILAKE_STACK_NAME))
