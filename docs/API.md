# API Overview

The Lumilake server serves the routes below. A local deployment listens on `http://127.0.0.1:9000` by default.

| Endpoint | Purpose |
|----------|---------|
| `GET /healthz` | Server health check. |
| `GET /docs` | Interactive API browser. |

Versioned API routes live under `/api/v1`.

## Jobs

| Route | Purpose |
|-------|---------|
| `POST /api/v1/jobs/preview` | Compile workflow specs and generate an optimizer schedule without dispatching runtime work. Accepts an optional `optimizer` field (omitted falls back to `LUMILAKE_DEFAULT_OPTIMIZER`) and an optional `hardware` object (`{cpu, memory, gpu, gpu_memory, gpu_model}`) whose unset fields fall back to the server's `HARDWARE_*` env defaults. A `lumid_job` field is accepted and ignored, so one payload works on both routes; a preview reads with the server's data token. An api-driven dynamic workflow is rejected with 422: there is no round graph to preview before the planner runs. |
| `POST /api/v1/jobs/requires-gpu` | Answer whether a submission needs a GPU worker, as `{"ok": true, "data": {"requires_gpu": bool, "gpu_nodes": [...]}}`. Takes the same body and `Workflow-Format` header as `POST /api/v1/jobs` (native graph, YAML or n8n) and the same permission as a preview. Each workflow is parsed and its runtime graph built with one row per input, and every node is classified by the rule the dispatcher uses: a local model step (vLLM / transformers / diffusers / omni), an inference, embedding or diffusion task, or a python step that asks for GPUs needs one; an API-mode model step does not. `gpu_nodes` lists the runtime node ids that need a GPU. Input names are read, and a list input's first value stands in as its one placeholder row; no input is resolved, no optimizer runs and nothing is sent to FlowMesh, so the call is cheap and has no side effects. A workflow that does not parse or build is refused with 422, as is an api- or template-driven dynamic workflow, whose rounds are decided at run time; state `hardware` for those. |
| `POST /api/v1/jobs` | Submit one or more workflows. The submission may set `round` (a non-negative integer, one per job), the zero-based round it names for its stored records. Set, a YAML workflow's records are stored at `round + 1` and its keyed rows drawn at `round + 1`; a native or n8n payload moves its records only. Omitted, the job stores at round 0 and its keyed rows draw with no round. A named round lines up with a template-driven dynamic round of that index, which stores and seeds at `round + 1`; an API- or proposer-driven dynamic round stores one round above its seed, so `round` matches such a round's seed or its address, not both. A dynamic workflow refuses `round`. Accepts an optional `optimizer` field (omitted falls back to `LUMILAKE_DEFAULT_OPTIMIZER`) and an optional `hardware` object (`{cpu, memory, gpu, gpu_memory, gpu_model}`) whose unset fields fall back to the server's `HARDWARE_*` env defaults. The role split matters: `cpu` / `memory` constraints filter every worker (CPU and GPU), but `gpu` / `gpu_memory` / `gpu_model` constraints only filter GPU-capable workers — so `hardware.gpu = 1` against a mixed CPU+GPU graph still admits CPU workers for the graph's CPU ops, instead of forcing the entire graph onto GPU workers. `gpu_model` matches a GPU worker when the string appears case-insensitively as a substring of any of its device names (e.g. `"RTX 5080"`). Submitting `hardware.gpu = 0` against a workflow that contains a GPU op (vLLM / transformers / diffusers / text-to-image) is rejected with HTTP 422. Python steps must also fit each worker's session limits (see `HARDWARE_*` in [`ENV.md`](ENV.md)). If no available worker satisfies the constraints the job stays queued; cancel the job to release it. A request no worker in the cluster can ever satisfy fails, after a short dwell, with an error naming the CPU and memory each task asked for (see [`SCHEDULING.md`](SCHEDULING.md) §3). Cancel the job to release it. Use `GET /api/v1/optimizer` to enumerate valid optimizer names. An optional `lumid_job` object (`{job_id}`) binds the submission to a lum.id/data job: the submitting principal must carry the `lumid-job:bind` scope (`*` also passes) and own the job, and a server without an identity plugin refuses it with 422; the server fetches a job-scoped data token for that principal from `LUMID_JOBS_URL` with `LUMID_JOBS_RUNTIME_KEY` (403 if the job does not belong to the principal, 502 if the jobs API refuses otherwise or is unreachable), and every `DataRetrievalOp` and `s3://` list input of the job then reads with that token and the server's `LUMID_DATA_WORKER_URL` / `LUMID_DATA_URL` instead of `LUMID_DATA_TOKEN`. The server's own `s3:` input expansion and data profiling for that job use the job token too, so they see only its declared sources. The token is never stored in the job record, and batches never mix jobs with different data credentials. Standalone `LambdaOp` runtime blobs keep using `LUMID_DATA_TOKEN`. |
| `GET /api/v1/jobs` | List jobs visible to the caller. |
| `GET /api/v1/jobs/{job_id}` | Fetch one job. The response includes `workflow_dispatches`: one raw row per actual scheduler dispatch of a workflow, with `workflow_id`, `graph_name`, `public_graph_name`, `slice_index`, `slice_start`, `slice_length`, `total_length`, `enqueued_at`, `dispatched_at`, `miss_count`, `batch_id`, `execution_request_id`, `batch_workflow_ids`, `workers`, `flowmesh_workflow_id` (the batch's first FlowMesh workflow id) and `flowmesh_workflow_ids` (the batch's FlowMesh workflow ids in dispatch order, set once they are known; a reusing job's batch submits its structural phase, each model level it dispatched, then the planned run for what is left, so one row can list several). Rows are raw facts; no durations or counts are computed server-side. A job submitted with `reuse: true` also carries `reuse_decisions`: one `{op, decision, reason, records, outcomes}` per op name across the job's workflows, where `decision` is `hit` (the store answered every record) or `miss` (the op ran, with `reason` naming the first cause: `spec changed`, `input changed`, `membership changed`, `version changed`, `realization changed`, `upstream miss` (naming its own input's cause), `no entry`, `failed entry`, `unversioned upstream`, `no realization`, `unkeyed row`, `value not servable`, `records decided at run time`, `input dispatched`, `read by a non-literal op`, or `read by dispatched '<op>'`, and a partial run's own `partial records`, `partial children`, `no children` or `partial group records`; a change to how an op reads its inputs, such as `mode`, `by`, `join`, `attach` or `row_key`, or to its plan's input nodes, reports `no entry` rather than a per-record cause), and `outcomes` lists one `{record, decision, reason}` row per record, each `hit` or `miss(<reason>)` on its own, so a revision that changed one key names that key. `partial records` means the store answered some of a keyed model op's rows, so the job recomputes only the rest. A job whose record write was refused carries `store_refusals`: one `{op, record, round, reason}` per refusal, naming the op whose two records shared a key at one round with different values. The job's results stand, and its records, index and lineage hold nothing from the refused write, so a later reusing job reports `no entry` for it. |
| `POST /api/v1/jobs/{job_id}/cancel` | Cancel a job and its runtime request. |
| `GET /api/v1/jobs/{job_id}/progress` | Fetch job progress details. |
| `GET /api/v1/jobs/{job_id}/result` | Fetch the stored result for a completed job. |
| `GET /api/v1/jobs/{job_id}/inputs` | Fetch the resolved job inputs. |
| `GET /api/v1/jobs/{job_id}/lineage?op=&record=&round=` | Return the stored records at that op, key and round, each followed by the records it read. Each entry carries `digest`, `op`, `record`, `round`, `status`, the job and the physical FlowMesh `task_id` that computed it; the worker, timings and spans of that task are read from FlowMesh by that id. Submitting a workflow with `store: true` is what writes these records; see `docs/WORKFLOWS.md`. `record` is omitted for an op stored as one whole-op entry, and `round` defaults to the newest round the job's store index lists. For an op stored as one whole-op entry, a job that ran it over several sets of input rows has one record per set; the read starts from each, in index order, and lists a record that several of them read once. Returns 404 when the job or the record is not in the store. Records are shared across tenants. |
| `GET /api/v1/jobs/{job_id}/artifact?path=...` | Download a stored artifact referenced by the job result. |
| `GET /api/v1/jobs/{job_id}/workflows` | List FlowMesh workflows associated with the job (one per batch submission, in dispatch order: an ordinary job has one per execution batch, a reusing job's batch one for its structural phase, one for each model level it dispatched and one for the planned run for what is left). |
| `GET /api/v1/jobs/{job_id}/workflows/{workflow_id}/logs?limit&before&after` | Fetch one page of logs for a job's FlowMesh workflow. |
| `GET /api/v1/jobs/{job_id}/workflows/{workflow_id}/logs/stream?cursor` | Stream logs for a job's FlowMesh workflow as SSE. |
| `GET /api/v1/jobs/{job_id}/workflows/{workflow_id}/logs/download` | Download per-task archived logs as a tar archive (`application/x-tar`). |

## Workers

| Route | Purpose |
|-------|---------|
| `GET /api/v1/workers` | List runtime workers. |
| `GET /api/v1/workers/{worker_id}` | Fetch one runtime worker. |

## Optimizer

| Route | Auth / Permission | Request body | Response body | Purpose |
|-------|------------------|--------------|---------------|---------|
| `GET /api/v1/optimizer` | Bearer token | none | `{"types": ["halo", ...]}` (`OptimizerListResponse`) | List all optimizer type names available on this server — both locally registered and advertised by installed `OptimizerProvider` plugins. Names are lowercased. Use this to determine valid values for the `optimizer` field on job or preview submission. |
| `POST /api/v1/optimizer/schedule` | Bearer token + JOB:WRITE + submission guards | `ScheduleRequest` (`graph`, `worker_names`, `worker_profiles`, `data_profile_results?`, `optimizer_type`) | `ScheduleResponse` (`worker_assignment`) | Generate an optimizer schedule for a supplied runtime graph. Used by lumilake-as-remote-optimizer scenarios where an external Lumilake instance acts as the scheduling backend. |

## Traces

| Route | Purpose |
|-------|---------|
| `GET /api/v1/trace` | List execution traces. |
| `GET /api/v1/trace/{exec_id}` | Fetch one execution trace. |

## Response Shape

Most API responses use an envelope:

```json
{
  "ok": true,
  "data": {}
}
```

Every such response uses the same envelope; `/openapi.json` names it per route as `OkResponse_<Payload>_`.

Errors use normal HTTP status codes with a JSON error body. The Python SDK unwraps successful envelopes and raises typed exceptions for HTTP failures.

### Error Status Codes

- `400 Bad Request` — malformed request syntax (the JSON or YAML body could not be parsed).
- `404 Not Found` — the resource is missing.
- `409 Conflict` — the resource is in a state that cannot satisfy the request; the cancel endpoint includes the job's terminal `status` (`completed` / `failed` / `cancelled`) in `detail`.
- `422 Unprocessable Entity` — the payload was syntactically valid but failed validation (schema, header value, batch-size, input shape, unresolved location, duplicate graph name, graph compilation, ...).
- `5xx` — server-side faults (DB unavailable, runtime backend error).

The `X-Request-ID` response header echoes the request trace id (either the inbound `X-Request-ID` header or a freshly minted `req-<uid>` token); the same id is attached to every server log record produced under that request.
