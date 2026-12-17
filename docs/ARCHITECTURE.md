# Architecture Overview

Lumilake is organized as a small control plane around workflow parsing, scheduling, runtime dispatch, and result archival.

```text
                 +---------------------+
                 | CLI / SDK / HTTP API |
                 +----------+----------+
                            |
                            v
                 +---------------------+
                 | Lumilake FastAPI app |
                 +----------+----------+
                            |
          +-----------------+-----------------+
          |                                   |
          v                                   v
+-------------------+              +--------------------+
| Parser + graph IR  |              | Hooks / plugins     |
| native / YAML / n8n|              | identity, guards,   |
+---------+---------+              | permissions, usage, |
          |                        | registrar, optimizer|
          v                        +--------------------+
+-------------------+
| HALO scheduler    |
| runtime graph plan|
+---------+---------+
          |
          v
+-------------------+        +---------------------------+
| FlowMesh runtime  |<------>| Workers and executors      |
| manager           |        +---------------------------+
+---------+---------+
          |
          v
+-------------------+
| Archive + results |
| lumid-data-app    |
| (S3_ARCHIVE_      |
|     PREFIX)       |
+-------------------+
```

## Main Packages

| Distribution | Module(s) | Role |
|--------------|-----------|------|
| (image only) | `lumilake_server` | FastAPI application, routes, runtime graph, ops, optimizer, job manager, FlowMesh manager. Ships in `ghcr.io/mlsys-io/lumilake_server`; never published to PyPI. |
| `lumilake-sdk` | `lumilake` | Sync and async clients, shared `envs` / `log`. |
| `lumilake-cli` | `lumilake_cli` | Typer-based command line interface. |
| `lumilake-deploy` | `lumilake_deploy` | Local Docker / FlowMesh deployment helpers. |
| `lumilake-hook` | `lumilake_hook` | Lumilake resource-kind helpers for shared hook integrations. |
| `lumilake` | (no code) | Metapackage providing the `[sdk]` / `[cli]` / `[deploy]` / `[hook]` / `[all]` extras. |

## Runtime Flow

1. A client submits a native graph, YAML workflow, or n8n workflow.
2. The server resolves inputs from inline values, SQL queries, or S3 prefixes.
3. The parser builds Lumilake runtime graph specs.
4. HALO optimizes the runtime graph and assigns work to available FlowMesh workers.
5. The runtime manager dispatches the plan to FlowMesh. A node the plan put on a GPU worker stays on that worker; a CPU node may run on any CPU worker.
6. Progress, results, traces, and artifacts are stored through the archive layer.

Optimization merges runtime nodes that are identical in every spec, dependency, condition and enforcement, so one FlowMesh task serves every reader of it. A node whose output is a function of its inputs merges across ops: greedy or beam-search text decoding, Python steps, retrievals, embeddings, classifications and non-chat API calls. A node that samples instead merges only with copies of its own workflow op, whether or not they bind a seed.

A convergent `RepeatOp` (`until_settled`) runs as one child job per round plus a final tail job. Each child is dispatched alone and is one ordinary FlowMesh workflow.

At each claim for a batch that asks for one GPU worker and whose GPU ops are all local vLLM inference on one compatible engine (same model, revision and engine settings, with no adapter, checkpoint or beam search), the scheduler offers the freshest free worker that last ran that engine first.
The evidence is the FlowMesh task feed: a first-attempt task that finished with a start and finish time.
The hint expires after `LUMILAKE_WARM_ENGINE_MAX_AGE_SECONDS` (45 s, under the worker's 60 s idle cleanup) and is dropped on a failed or cancelled task, a different engine dispatched to the worker, or a replaced worker instance.
It only orders the free candidates, so hardware, utilization, queue-depth and reservation checks are unchanged; with no match the ordinary order applies.

Standalone `python` tasks receive their shared Lambda runtime through a content-addressed FlowMesh blob instead of embedding it in every task's source. Large literal plan entries are also uploaded once by digest and mounted as JSON files; literals at or below 1 KiB stay inline. FlowMesh verifies each blob by SHA-256 and caches the verified bytes per worker.

## Storage Model

Lumilake separates compute data from job archive data.

- **`DataRetrievalOp`** (all modes — `sql`, `s3`, `agent`) routes through lumid-data-app using the `type: lumid` FlowMesh connector. `LUMID_DATA_URL` is required, plus an effective lumid-data bearer token (`LUMID_DATA_TOKEN` overrides the fallback to `LUMILAKE_RUNTIME_TOKEN`).
- **Data profiling** (EXPLAIN cost estimation via `POST /profile`, S3 object listing via `GET /blobs`, and live sampling via `POST /retrieve`) also routes through lumid-data-app, gated by the same URL + effective-token contract.
- **Archive** (job records, runtime artifacts) is written under `S3_ARCHIVE_PREFIX`, a logical blob-key prefix in lumid-data-app's store. All archive reads and writes route through lumid-data-app using `LUMID_DATA_URL` / `LUMID_DATA_TOKEN`.
- **Dispatch blobs** (the shared Lambda runtime and large literal payloads) use the same archive prefix and lumid-data-app HTTP interface as runtime artifacts. Their keys are content-addressed, so each digest is uploaded once per workflow and can be mounted by every standalone `python` task in that workflow that needs it.
- **Server-side input resolution** (resolving `InputOp` SQL/S3 inputs) routes through lumid-data-app. `S3_DATA_PREFIX` is a logical blob-key prefix in lumid-data-app's store used as the base for S3-input key expansion. `DBLocation` output is not supported; submitting a job with a `DBLocation` output returns 422.
