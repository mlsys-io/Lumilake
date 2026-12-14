# Environment Reference

Lumilake reads configuration from `.env` for local deployment and from process environment variables for direct server runs. Generate the template with:

```bash
lumilake deploy -C <deploy-dir> init
```

`-C / --project-dir` (or `LUMILAKE_DEPLOY_DIR`) selects the directory the env files are written to and later read from. Workspace-checkout users may prefix every command with `uv run`; from a PyPI install (`pip install 'lumilake[cli]'`) invoke `lumilake` directly.

To also generate a bundled FlowMesh stack env file:

```bash
lumilake deploy -C <deploy-dir> init --flowmesh
```

Run `lumilake deploy -C <deploy-dir> doctor` after editing `.env`.

## Required Keys

| Key | Purpose |
|-----|---------|
| `LUMILAKE_SERVER_HOST` | Host the server binds to. |
| `LUMILAKE_SERVER_PORT` | Port the server binds to. |
| `LUMILAKE_RUNTIME_ORCHESTRATOR_URL` | FlowMesh server URL used for workflow dispatch. |
| `LUMILAKE_IMAGE_TAG` | Docker image tag used by local deployment. Defaults to `dev` (the rolling main-built image). Pin to a `vX.Y.Z` semver tag for production. |
| `LUMILAKE_REGISTRY` | Container registry the deploy CLI pulls the server image from. Defaults to `ghcr.io/mlsys-io`. **Trust-bearing**: setting this points `lumilake deploy pull` at a different host, so only override it to a registry you control. |
| `LUMILAKE_STACK_NAME` | Name of this deploy stack: the Compose project name, and the name carried in every container, volume and FlowMesh worker the stack creates, so several stacks can share one host. Empty by default, keeping the bare names (`lumilake-server`, ...) and the Compose project Compose derives from the directory. `demo` names the `demo` Compose project, `lumilake-server-demo` and `flowmesh_node_demo_*`, with the `demo_worker_cpu_0` worker aliases. Must be lowercase letters, digits, hyphens and underscores, starting and ending with a letter or digit, at most 48 characters; `lumilake` is reserved because it is the FlowMesh name an unnamed bundled deployment uses. |

## Lumid.data routing

All data access routes through lumid-data-app. All `DataRetrievalOp`s — `sql`, `s3`, and `agent` modes — route through lumid-data-app at runtime. Data profiling (EXPLAIN cost estimation via `POST /profile`, S3 object listing via `GET /blobs`, and live sampling via `POST /retrieve`) also routes through lumid-data-app. Standalone `LambdaOp` and reshape `python` tasks fetch their runtime and large literals through the worker-reachable lumid-data URL. `LUMID_DATA_URL` is required for any deployment that runs those tasks, workflows with `DataRetrievalOp`s, or data profiling, and an effective lumid-data bearer token is required: `LUMID_DATA_TOKEN` overrides the fallback to `LUMILAKE_RUNTIME_TOKEN`.

| Key | Purpose |
|-----|---------|
| `LUMID_DATA_URL` | Base URL for the lumid-data-app instance. Required for all `DataRetrievalOp` modes, for data profiling, and for standalone `LambdaOp` and reshape `python` tasks. |
| `LUMID_DATA_WORKER_URL` | Optional worker-facing base URL for lumid-data-app blobs. Falls back to `LUMID_DATA_URL`; set it when workers reach lumid-data-app at a different address from the server. |
| `LUMID_DATA_TOKEN` | Bearer token sent to lumid-data-app. Optional — falls back to `LUMILAKE_RUNTIME_TOKEN` when unset; the effective bearer (this key OR the fallback) is required for all `DataRetrievalOp` modes and for data profiling. |
| `LUMID_DATA_TIMEOUT_SECONDS` | HTTP timeout for lumid-data-app calls. Defaults to `30`. |
| `LUMID_JOBS_URL` | Base URL of the lum.id/data jobs API, used for submissions that carry `lumid_job`. Defaults to `LUMID_DATA_URL`. |
| `LUMID_JOBS_RUNTIME_KEY` | This server's runtime service key on the lum.id/data hub (a local key labelled `runtime:lumilake`). Required to accept `lumid_job` submissions: the server uses it to fetch each job's job-scoped data token. |
| `S3_DATA_PREFIX` | Logical blob-key prefix in lumid-data-app's store for compute data (workflow inputs/outputs). Used as the base key prefix for S3-input resolution and output writes. |
| `S3_ARCHIVE_PREFIX` | Logical blob-key prefix in lumid-data-app's store for job records and runtime artifacts (the archive layer). Required. |

## Server and Logging

| Key | Purpose |
|-----|---------|
| `LUMILAKE_LOG_LEVEL` | Server log level. Defaults to `INFO`. |
| `LUMILAKE_SKIP_DOTENV_CHECK` | Set to `1` when the server's env is injected directly (Docker) so startup does not require a `.env` file. |
| `LUMILAKE_REQUIRE_IDENTITY_PROVIDER` | When truthy, rejects requests with 503 unless at least one `IdentityProvider` plugin is registered. Recommended for cloud deploys; leave unset locally. |
| `LUMILAKE_RUNTIME_TOKEN` | Credential the server uses for FlowMesh worker listing and profile reads, for cancelling a job's FlowMesh workflows, and, for a trusted `config.api` origin, as the `Authorization: Bearer` of an API-mode `LLMChatOp` request. It never authorizes inbound requests. Leave empty for local; in cloud, set to a token whose FlowMesh principal can list workers and cancel workflows. Required when `LUMILAKE_REQUIRE_IDENTITY_PROVIDER` is set. |
| `LUMILAKE_API_DEFAULT_URL` | Chat-completions endpoint an API-mode `LLMChatOp` targets when its `config.api.url` is unset. Defaults to `https://lum.id/llm/v1/chat/completions`; an explicit `config.api.url` always wins. Must be an absolute `http`/`https` URL with a host — any other value fails server startup. Its origin is always trusted, so the server attaches `LUMILAKE_RUNTIME_TOKEN` to it. |
| `LUMILAKE_API_TRUSTED_ORIGINS` | Comma-separated `scheme://host[:port]` origins, in addition to the default `https://lum.id` and the origin of `LUMILAKE_API_DEFAULT_URL`, the server may attach `LUMILAKE_RUNTIME_TOKEN` to for API-mode `LLMChatOp` requests (see [OPS.md](OPS.md#llmchatop-via-external-api)). A `config.api.url` outside this allowlist must supply its own `config.api.authorization`, or the request is rejected. |
| `LUMILAKE_RECOVER_IN_FLIGHT_JOBS` | Whether server startup marks pending/running jobs as failed. Default `1` (recommended for single-instance deploys). Set to `0` in HA / multi-instance deploys so a starting standby doesn't clobber jobs the active instance is still running. A job whose own record is already terminal is left as it is (its index entry is rewritten); jobs submitted after startup are untouched; and if storage is unreachable at startup the pass retries in the background. |
| `LUMILAKE_JOB_MANAGER_TYPE` | Job manager type. Currently only `priority`. |
| `LUMILAKE_HTTP_TIMEOUT_SECONDS` | Outbound HTTP timeout for server-side calls. FlowMesh calls give up connecting after 10 seconds, or the HTTP timeout when that is shorter. It is also the per-request timeout of an API-mode LLM step that leaves `config.api.timeout_sec` unset. Defaults to `300`. |
| `LUMILAKE_LOG_DOWNLOAD_SPOOL_MAX_MB` | Log downloads up to this size (MiB) are assembled in memory; a larger archive is written to a temporary file on the server first. Defaults to `16`. |

## Scheduler and Runtime Tuning

| Key | Purpose |
|-----|---------|
| `LUMILAKE_DEFAULT_OPTIMIZER` | Optimizer used when a job omits its own `optimizer` field (`POST /api/v1/jobs`, `POST /api/v1/jobs/preview`, CLI `--optimizer`). Must name `halo` or `topological-sort`, or a type a plugin registers at install time. Types advertised only via an `OptimizerProvider` are not eligible here and must be selected per job. Defaults to `halo`. |
| `LUMILAKE_OPTIMIZER_BATCH_SIZE` | Maximum batch size used by the optimizer loop. |
| `LUMILAKE_BATCH_ACCUMULATION_SECONDS` | Wait window before forming the first optimization batch. Skipped when free capacity already exceeds the queue. |
| `LUMILAKE_DISPATCH_QUEUE_DEPTH` | In-flight batches a worker may carry before the scheduler stops offering it. Defaults to `1`, which admits a worker again only once the batch it was claimed for finishes. A higher value offers the worker while an earlier batch is still queued or running on it, so the next batch's CPU work overlaps the current batch's GPU work. The trade-off is latency: work admitted later, including a higher-priority job, waits behind up to depth − 1 of the earlier batches already queued on that worker. |
| `LUMILAKE_STARVATION_LIMIT` | Starvation threshold; `0` means immediate override. |
| `LUMILAKE_OPTIMIZER_SUBPROCESS_TIMEOUT_SECONDS` | Timeout for optimizer subprocess execution. |
| `LUMILAKE_QUEUE_QUANTUM_HIGH` | High-priority queue quantum. Defaults to `20`. |
| `LUMILAKE_QUEUE_QUANTUM_MEDIUM` | Medium-priority queue quantum. Defaults to `10`. |
| `LUMILAKE_QUEUE_QUANTUM_LOW` | Low-priority queue quantum. Defaults to `5`. |
| `LUMILAKE_POLL_TIMEOUT_SECONDS` | Overall timeout for runtime polling, including time a batch spends queued behind earlier batches on its workers. Defaults to `inf`. |
| `LUMILAKE_POLL_INTERVAL_SECONDS` | Interval between runtime status polls. Defaults to `5`. |
| `LUMILAKE_FLOWMESH_OUTPUT_DESTINATION` | FlowMesh result delivery mode. `local` (default) or `http`. |

### Scheduling policy

`LUMILAKE_SCHEDULER_POLICY` selects how the scheduler orders a batch: `default` (per-user round-robin with affinity clustering), `fifo`, `spt`, `lpt`, `plas`, or `cohort_pack` (see `docs/SCHEDULING.md`).

| Key | Purpose |
|-----|---------|
| `LUMILAKE_SCHEDULER_POLICY` | Scheduling policy: `default`, `fifo`, `spt`, `lpt`, `plas`, or `cohort_pack`; defaults to `default`. See `docs/SCHEDULING.md` for each policy. |
| `LUMILAKE_SCHEDULER_CUSTOM_ARGS` | JSON object of keyword arguments for the policy selected by `LUMILAKE_SCHEDULER_POLICY`; it applies to that policy only. It is validated at server start: an unknown key, an invalid value, or any key for a policy that takes none fails startup. Defaults to `{}`. Each policy's arguments are listed in `docs/SCHEDULING.md`. Example: `LUMILAKE_SCHEDULER_POLICY=cohort_pack` with `LUMILAKE_SCHEDULER_CUSTOM_ARGS='{"patience": 3, "gamma": 0.5}'`. |
| `LUMILAKE_CAPACITY_AWARE_SELECTION` | Capacity-aware selection. Default `1` (on): the scheduler skips a batch no free worker can run in favour of runnable work, and a GPU job never holds up a CPU-only job with the same principal, optimizer and hardware request. `0` makes selection capacity-blind: CPU and GPU jobs in the same class are treated alike, and a batch no worker can run blocks dispatch until capacity frees. |
| `LUMILAKE_COST_DB_SEC_PER_QUERY` | Estimated seconds per data-retrieval query in the analytic cost model. Defaults to `0.05`. |
| `LUMILAKE_COST_CPU_SEC_PER_NODE` | Estimated seconds per pure-CPU node in the analytic cost model. Defaults to `0.1` — a small constant for non-GPU, non-DB work whose duration is otherwise unmodeled. |
| `LUMILAKE_COST_DEFAULT_MODEL_SIZE_B` | Fallback model size (billions of parameters) for the analytic job-cost estimator when a GPU op's model name carries no inferable size. Defaults to `20`. HALO placement does not use it. |
| `LUMILAKE_COST_INPUT_QUERY_COUNT` | Assumed input query count per graph for cost estimation. Defaults to `1`. |

## Worker Groups

| Key | Purpose |
|-----|---------|
| `LUMILAKE_CPU_WORKER_GROUP_SIZE` | Number of CPU workers FlowMesh provisions. |
| `LUMILAKE_GPU_WORKER_GROUP_SIZE` | GPU workers one dispatch claims, and so the GPU workers `deploy` provisions. At least one of CPU / GPU size must be `> 0`. `0` still claims one GPU worker for a workflow with GPU work, so a GPU worker registered outside `lumilake deploy` serves it. |
| `LUMILAKE_GPU_DEVICES` | GPU device ids Lumilake assigns to FlowMesh workers (one per device). Specific index (`0`), comma-separated subset (`0,2`), or `all` to cover every `nvidia-smi` device. A MIG slice's uuid (`MIG-...`) puts its worker on that slice alone, so one card serves several deployments. Blank or unset (the default) creates no GPU workers. |

## Plugins

| Key | Purpose |
|-----|---------|
| `LUMILAKE_PLUGINS` | Comma-separated list of plugin module names the server imports at startup. See `docs/PLUGINS.md`. |
| `LUMILAKE_PLUGIN_DIR` | Host directory the server reads plugins from, read-only. Each `*.py` placed here is importable by the names listed in `LUMILAKE_PLUGINS`. Defaults to `./plugins` relative to the deploy directory. |
| `LUMILAKE_REMOTE_OPTIMIZER_URL` | Base URL of the external schedule-protocol service. Required only when a plugin's `OptimizerProvider` constructs a `RemoteOptimizer`. Leave empty in standard deployments. Must use `https://` in production; `http://` is permitted only for loopback addresses (`localhost`, `127.0.0.1`, `::1`). The remote optimizer receives the caller's lum.id bearer token verbatim via `Authorization: Bearer <token>`. Configure this to point only at a trusted upstream that you operate or that lum.id federates with. Use HTTPS in any production deployment. |

## Data Profiling

| Key | Purpose |
|-----|---------|
| `LUMILAKE_DATA_PROFILE_NUM_TEST_QUERIES` | Number of test queries per data profile. Defaults to `1`. |
| `LUMILAKE_S3_PROFILE_COST_PER_FILE` | Cost-model coefficient (per file) for S3 profile estimates. |
| `LUMILAKE_S3_PROFILE_COST_PER_MIB` | Cost-model coefficient (per MiB) for S3 profile estimates. |
| `LUMILAKE_LOCAL_DATA_PROFILE_PLAN_VARIANTS` | Comma-separated planner variants used for local data profiles. Defaults to `default,prefer_index,prefer_seq,prefer_nestloop`. |
| `LUMILAKE_DISABLE_DATA_PROFILE` | When truthy (`1`/`true`/`yes`/`on`), the server skips data profiling and the optimizer falls back to its static cost model (any supplied profile results are dropped). Defaults to off. |
| `LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING` | When truthy (`1`/`true`/`yes`/`on`), preflight may issue a bounded `LIMIT N` query via lumid-data-app `POST /retrieve` against an upstream when no `sample_value` is set. Off by default — set `sample_value` on the upstream `data_spec` for zero live-execution surface, or set this var to `1` to opt in to bounded live queries. Requires `LUMID_DATA_URL` and an effective lumid-data bearer (set `LUMID_DATA_TOKEN`, or fall back to `LUMILAKE_RUNTIME_TOKEN`). |

## vLLM Backend

| Key | Purpose |
|-----|---------|
| `LUMILAKE_VLLM_MAX_NUM_BATCHED_TOKENS` | vLLM `max_num_batched_tokens`. Defaults to `2048`. |
| `LUMILAKE_VLLM_MAX_CUDAGRAPH_CAPTURE_SIZE` | vLLM CUDA-graph capture size. Defaults to `64`. |
| `LUMILAKE_VLLM_GPU_MEMORY_UTILIZATION` | vLLM GPU memory utilization fraction. Defaults to `0.9`. It also bounds placement: a vLLM node is placed only on a GPU worker whose memory fraction is at least this value (a whole-device worker takes any value), so a vLLM op placed on a card shared below this fraction needs a lower `gpu_memory_utilization` in its model spec. See [`docs/SCHEDULING.md`](SCHEDULING.md) §4. |
| `LUMILAKE_VLLM_MAX_MODEL_LEN` | vLLM `max_model_len` cap. Defaults to `0` (use the model's native context). Set `> 0` when a model's native context demands more KV cache than fits after weights on smaller-VRAM GPUs (else vLLM engine init fails with insufficient KV cache memory). |

## Hardware Requirements

Used by FlowMesh worker placement as the fallback when a job does not pass an explicit per-job override (see `lumilake job submit --cpu / --memory / --gpu / --gpu-memory / --hardware-json`). Overrides merge field-by-field against these defaults — unset fields fall back here.

| Key | Purpose |
|-----|---------|
| `HARDWARE_CPU_REQUIREMENT` | CPU cores per worker. Defaults to `8`. |
| `HARDWARE_MEMORY_REQUIREMENT` | Memory per worker. Defaults to `16Gi`. |
| `HARDWARE_GPU_REQUIREMENT` | GPUs per worker. Defaults to `1`. |
| `HARDWARE_GPU_MEMORY_REQUIREMENT` | GPU memory per worker. Defaults to `8Gi`. |

A python step (`LambdaOp`) runs in a per-worker session capped by the FlowMesh worker's `SSH_MAX_CPU` and `SSH_MAX_MEMORY` (reported as the worker's `ssh_limits`), so a batch with python steps is placed only where those limits hold its CPU and the largest memory its python steps ask for: a step's own `memory_mb`, else the job's `memory`, else `HARDWARE_MEMORY_REQUIREMENT`. A step without a GPU request runs on a CPU worker, so only the batch's CPU group is held to the limits its steps need; a step that asks for GPUs runs on a GPU worker, and that group is held to its limits. A job no worker can place this way fails with an error naming the per-task CPU and memory the check used; lower `hardware.cpu`, and `hardware.memory` or the step's `memory_mb`, to fit. Other task types are held to the worker's hardware alone.

Jobs with different `hardware` overrides (no `hardware`, `{"cpu": 8}`, `{"cpu": 8, "memory": "16Gi"}`) are dispatched separately instead of batched together, even when env defaults would resolve them to the same effective request.

The worker filter is role-aware: ``cpu`` and ``memory`` filter every worker (CPU and GPU), but ``gpu`` and ``gpu_memory`` only filter GPU-capable workers. A mixed CPU+GPU graph that sets ``gpu=1`` therefore still picks up CPU workers for its CPU ops; ``gpu`` is not a job-wide "GPU workers only" switch. Submitting `--gpu 0` against a workflow that contains a GPU op (vLLM / transformers / diffusers / text-to-image) is rejected with a clear error.

## FlowMesh TLS and Worker Config

Picked up by the bundled FlowMesh deploy helpers.

| Key | Purpose |
|-----|---------|
| `SERVER_HTTP_PORT` | FlowMesh HTTP API port in `.env.flowmesh`. `lumilake deploy init --flowmesh` and `lumilake deploy up` point `LUMILAKE_RUNTIME_ORCHESTRATOR_URL` in `.env` and `FLOWMESH_BASE_URL` in `.env.flowmesh` at this port. |
| `SERVER_GRPC_PORT` | FlowMesh gRPC port in `.env.flowmesh`. Change it when a co-tenant FlowMesh stack already owns `50051`. |
| `REDIS_CONTROL_PORT` | FlowMesh control Redis port in `.env.flowmesh`. Change it when another stack already owns `6379`. |
| `REDIS_TELEMETRY_PORT` | FlowMesh telemetry Redis port in `.env.flowmesh`. Change it when another stack already owns `6380`. |
| `FLOWMESH_BASE_URL` | FlowMesh HTTP base URL consumed by FlowMesh workers. Defaults to `http://localhost:<SERVER_HTTP_PORT>`. |
| `FLOWMESH_VERSION` | FlowMesh image tag in `.env.flowmesh`. Set it to the tag of the FlowMesh release whose `flowmesh-sdk` Lumilake pins; the bundled example sets the moving `dev` tag. |
| `REDIS_TLS_DIR` | Directory holding Redis TLS certs, in `.env.flowmesh`. Empty disables TLS bind-mounts. |
| `SERVER_TLS_DIR` | Directory holding FlowMesh server gRPC TLS certs, in `.env.flowmesh`. Empty disables TLS. |
| `SERVER_WORKER_CONFIG` | Path to a FlowMesh worker config override, in `.env.flowmesh`. |
| `WORKER_RESULTS_DIR` | Where the FlowMesh server and its workers keep task results and traces, in `.env.flowmesh`. A path (absolute, or relative to the deployment) is a host directory mounted into both, so results and traces survive `deploy down` and `deploy clean`; a bare name is a Docker volume. Empty keeps the stack's `<slug>_results` volume, which `deploy clean` deletes. |
| `SERVER_RESULTS_DIR` | The same place for the FlowMesh server alone, in `.env.flowmesh`. Set it only when `WORKER_RESULTS_DIR` is empty. Two different values fail `deploy up`, since a server pointed elsewhere cannot read its workers' results. |

A configured `WORKER_RESULTS_DIR` is given to both the FlowMesh server and its workers, so the server reads exactly where the workers write.

A relative path in `REDIS_TLS_DIR`, `SERVER_TLS_DIR`, `SERVER_WORKER_CONFIG` or `FLOWMESH_PLUGIN_DIR` resolves under the deployment's `.flowmesh` directory, beside its `.env.flowmesh`. `FLOWMESH_PLUGIN_DATA_DIR` does too, so each deployment mounts its own `.flowmesh/plugin-data` rather than the bundled stack's folder; a bare name there selects a named Docker volume instead.

`lumilake deploy init --flowmesh` writes `.env.flowmesh`. On hosts that also run another FlowMesh stack, check the common defaults before `deploy up`: HTTP `8000`, gRPC `50051`, Redis control `6379`, and Redis telemetry `6380`.

## SDK / CLI Client

Consumed by the SDK and deploy CLI helpers.

| Key | Purpose |
|-----|---------|
| `LUMILAKE_BASE_URL` | SDK / CLI override for the saved server URL (see `docs/SDK.md` and `docs/CLI.md` for resolution order). |
| `LUMILAKE_API_KEY` | Bearer token sent as `Authorization: Bearer <key>` by the SDK / CLI. Required when the server runs an `IdentityProvider` plugin with `LUMILAKE_REQUIRE_IDENTITY_PROVIDER=1`. |
| `LUMILAKE_TIMEOUT` | SDK / CLI HTTP timeout override in seconds. Values `<= 0` are ignored. |
| `LUMILAKE_DEPLOY_DIR` | Default `--project-dir` for `lumilake deploy`. |

See `.env.example` for the deploy-time template and defaults.
