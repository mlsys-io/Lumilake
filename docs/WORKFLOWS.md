# Workflow Formats

Lumilake accepts three workflow input formats:

- **YAML** - a concise Lumilake-authored format for examples and hand-written workflows.
- **Native graph JSON** - serialized Lumilake graph payloads.
- **n8n JSON** - exported n8n workflows parsed by the server.

Pass the format with the CLI `--format` option or the `Workflow-Format` HTTP header when submitting directly to the API.

## YAML Structure

A YAML workflow is a top-level mapping with optional `name`, optional `seed`, optional `inputs`, optional `functions`, required `ops`, and optional `outputs`.

```yaml
name: example
seed: 7
inputs:
  Stock: []

ops:
  - id: "Fundamentals"
    op: DataRetrievalOp
    inputs: [Stock]
    data_spec:
      type: lumid
      mode: agent
      description: "Show me {ref_stock}'s last 5 quarters of fundamentals."
      params:
        - label: ref_stock
          node: Stock

outputs:
  - name: result
    ref: "Fundamentals"
```

`inputs` declares workflow-level input names. `ops` declares user-facing operation IDs, operation types, dependencies, and op-specific fields. `outputs` exposes selected op values as named workflow outputs.

`seed` is the job seed, an integer that defaults to 0 and is recorded with the job; a keyed `rowwise_seed` derives each row's seed from it. A native graph payload takes the same top-level field, and workflows submitted together must share one seed. A bare native payload reserves the key `seed` for it, so an op there cannot carry that id. A submission body may also set a top-level `round` field — a field of the submission, not of this workflow document, so a `round:` key written in the YAML does nothing. Omitted, a YAML job stores at round 0 and its keyed seeds draw with no round. Set to `r`, its records sit at `round + 1` and its keyed rows draw at `round + 1`, which is where a template-driven dynamic round of that index stores and seeds; an API- or proposer-driven dynamic round stores one round above its seed, so `r` matches such a round's seed or its address, not both. A native or n8n payload takes the round for its records only, not its seeds. A dynamic workflow names its own rounds and refuses `round`.

A submission gives each input a list of values. When `input_batch_size` is unset, each slice holds one row; set it to at least the longest list so the job runs in one slice.

In a one-slice job, inputs may carry different lengths. A shorter column is read whole by a whole-run op (a `list`, `expand` or `reduce` `LambdaOp`, or an `inner` or `full` `JoinOp`), or broadcast when it holds one value.

An op that pairs columns by position (a `row` or `aligned` `LambdaOp`, a chat or retrieval row-wise param) refuses columns of different lengths at submit and names the op. A classification op refuses unequal `query` and `candidates` counts, for literal lists at submit and for upstream columns when its pairs step runs.

When the job is sliced, every input must hold one value or the batch maximum, and the refusal names setting `input_batch_size` to the longest list as the remedy. A declared output whose row count follows a column shorter than the widest one is refused at submit.

A workflow with an unquoted `on`, `yes` or bare-number key is refused with a 400, because YAML reads such a key as a boolean or number and workflow keys must be strings.

Supported YAML op types are `DataOp`, `DataRetrievalOp`, `MessageOp`, `LLMChatOp`, `LLMCompletionOp`, `LLMVisionOp`, `ImageGenerationOp`, `EmbeddingOp`, `ClassificationOp`, `HttpFetchOp`, `FormatOp`, `LambdaOp`, `ParseOp`, `RouterOp`, `JoinOp`, and `RepeatOp`. `InputOp` and `OutputOp` are generated from the `inputs` and `outputs` blocks.

`RepeatOp` repeats an op body a fixed number of times, unrolled at submit into one ordinary op per iteration:

```yaml
ops:
  - id: Retry
    op: RepeatOp
    times: 3
    input: Draft          # what the first iteration reads
    output: Gated         # body id the next iteration reads
    body:
      - {id: Status, op: RouterOp, inputs: [$in], path: label, default_branch: ok, rules: [{branch: fail, match: equals, value: fail}]}
      - {id: Answer, op: LLMChatOp, inputs: [Status.fail], messages: [...], config: {...}}
      - {id: Gated, op: JoinOp, inputs: [$in, Status.fail, Answer], by: row_id}
```

A router inside a body gives the round a gate: `Status` routes `$in` into `ok` and `fail`, `Answer` reads only the `fail` rows, and `Gated` joins `$in`, `fail` and `Answer` so every row carries forward.

Iteration `i` copies each body entry to `Retry.i.<bodyId>`; a body entry's router branches are copied beside it as `Retry.i.<bodyId>.<branch>`, and an op inside the body names one as `<bodyId>.<branch>`. `$in` reads `input` on the first iteration and `Retry.<i-1>.<output>` afterwards, elsewhere `Retry` reads the last iteration, and `input` may name another repeat or a router branch outside every repeat. A body entry's literal `config.seed` is redrawn per iteration from that seed, the body id and the iteration, so two iterations never share a draw; a keyed (row-derived) seed is likewise drawn per iteration: a static submission that names no round draws it from the body id and the iteration, a static submission that names a round and a repeat inside a dynamic round draw it from the unrolled copy's own id and the round, so iterations and rounds both draw apart. Submit refuses an invalid `times`, an unknown field or colliding id, an `input` that names nothing, an `output` that is not a body id or names a body `RouterOp`, a `config.seed` that is not an integer, a body entry that is not a mapping or whose id contains `.`, a body holding a `RepeatOp` or reading its own repeat id, a body id read from outside, `$in` outside a body, a cycle, or more than 1,000 unrolled entries in total.

`LLMChatOp` supports output validation and local beam search; see [`docs/OPS.md`](OPS.md#llmchatop-output-enforcement-and-beam-search).

### Shared functions (`functions:` and `uses:`)

The top-level `functions:` mapping holds Python source keyed by name, and a `LambdaOp`'s `uses:` list names the blocks it runs. Each entry is one or more top-level `def`s, classes, imports, assignments or compound statements.

```yaml
functions:
  seed: |
    def seed_value(row):
        return row["name"]

ops:
  - {id: first, op: LambdaOp, inputs: [rows], fn_name: seed_value, uses: [seed]}
```

A block is appended after the op's `code`, or becomes its whole code when `code` is absent, and the op behaves as if that source were written in it. `uses` needs a top-level `def`, so it cannot pair with a lambda-expression `code`.

A `LambdaOp` that an `LLMChatOp` reads is evaluated inline, where the code may import nothing, so a shared block that imports is refused there. Submission is refused, naming the op and the function, when `uses` names an undefined function, names one twice, sits on a non-`LambdaOp`, a `functions:` entry does not parse, or two blocks or a block and the op's own code define one name. `functions:` and `uses:` are YAML-only and apply to static workflows.

## Per-record store (`store:`)

Set `store: true` at the top level of a YAML document, beside `graph` in a native payload, or at the top level of a dynamic workflow beside `type: dynamic`. It defaults to off, and a dynamic workflow's every round writes its records. An op's `key` is in [`docs/OPS.md`](OPS.md#per-record-store-keys); read a stored record's chain with `GET /api/v1/jobs/{job_id}/lineage` in [`docs/API.md`](API.md).

## Reusing stored records (`reuse:`)

Set `reuse: true` beside `store: true` at the top level of a YAML document, or beside `graph` in a native payload, to keep what an earlier storing run already computed; without `store: true` the submit is refused with 422. An op is kept when every one of its records is stored; a keyed op the store answers only in part recomputes just the missing rows, and its consumers read every live row.

A python step, chat, classification, embedding or hosted (`api`) chat op is kept when the store holds every one of its records. A kept op's consumers read its stored values, and a request the store answers in full submits nothing. A kept output is rebuilt from those records, and a chat, completion or dynamic round output runs instead. An output is kept only from a keyed row op or a list-mode Lambda, and a dynamic round's outputs always rerun.

A keyed model op reads its rows one per record, so a partial run computes only the rows the store lacks and serves the rest. The rows it reads are cut to those records, a served producer's rows reach it through a generated step, and a generated step merges the recomputed rows back in live order for the op's consumers. Those steps are not stored, and the records a run writes are the ones a full run would. A model op that is a workflow output has no partial run, because only a full run keeps the output's chat history and archives every path the output names; the same op feeding another op still reuses its stored rows.

A reusing job with a keyed model op first runs the python steps above it in a phase of their own and stores their rows. The phase's records and the entries it wrote go straight to the plan, so a step that declares another node's key is read at the address the writer stored it, and the plan serves those steps from the entries the phase wrote. A step whose own inputs reach a model op, or a step this phase leaves out, stays in the main run.

The plan then runs one model level at a time: it plans over the whole graph on the records this run holds, dispatches every model op at the next depth with the python steps that reach them and the steps between depths, and stores their records, so the round after decides the next level per record from real rows. A model op that is a workflow output, a fetch itself, a model op that reads a re-ran retrieval, and a model op below an output model op, all stay in the main run rather than a level. A run whose every record the store holds dispatches nothing.

A retrieval re-runs, so its consumers hit while its rows are unchanged; a retrieval below any other op re-runs together with its consumers. A python step reads a re-ran retrieval's rows at any path. A model op that reads a retrieval stays in the main run, where it reads the same re-read its other readers do.

A job records one decision per op, `hit` or `miss`, and one row per record naming that record's own decision and miss cause (`spec changed`, `input changed`, `membership changed`, `version changed`, `no entry`, and the rest); see [`docs/API.md`](API.md). A record's stored entry names the ordered input keys it read and the model revision the op pins, so a deleted or an added key misses only the affected group and leaves every other record served. A standalone python task's declared `image` is its own version: a different declared image misses that task's records with `version changed`. The version is the declared string, so a rebuilt image that keeps a mutable tag such as `:latest` is not detected. Addresses are keyed by op name, so two workflows that share an op name share its address and a differing op spec there misses as `spec changed`. A change inside a `RouterOp` branch is not tracked per key: a branch is a whole-op record, so a change there misses the branch whole and its readers report `upstream miss`.

## n8n code-node notes

An n8n **Code** node (`n8n-nodes-base.code`) becomes a `LambdaOp`. Its `parameters.pythonCode` is the function source, and its `notes` field carries Lumilake annotations as a JSON object with kebab-case keys:

| Notes key | Type | Meaning |
|---|---|---|
| `inputs` | list of node names | Upstreams; defaults to the node's main incoming edges. |
| `is-output` | bool | Emit this node's value as a workflow output. |
| `output-field` | string | Output name when `is-output` is set; defaults to the node name. |
| `mode` | string | `row` (default), `list`, `aligned`, `expand` or `reduce`, as YAML `LambdaOp` `mode`. |
| `by` | string | Grouping path for `mode: reduce`, as YAML `by`. |
| `image` | string | Container image for the standalone `python` task. |
| `timeout-s` | number | Task timeout, as YAML `timeout_s` (at most 3600 with an `image`, else 600). |
| `memory-mb` | integer | Task memory limit, as YAML `memory_mb`. |
| `expected-runtime-s` | number | HALO planning hint: seconds per input row; never enforced. |
| `cache` | bool | Opt-in task caching, passed to FlowMesh as `cache: true` only when set. |
| `sample-value` | any non-null JSON | Representative value for data-profile preflight placeholders; never executed. |

A Code node with an `image` always runs as its own standalone `python` task. `expected-runtime-s` is planning-only and never reaches the FlowMesh task spec.

In an n8n `chainLlm` prompt, a reference like `{{ $('Node').item.<field> }}` renders that node's item field (nested traversal works, e.g. `item.output.<field>` or `item.json.<field>`). A field reference to a row-mode Code node runs that node as a standalone `python` task and binds the field as a column; a field reference to a workflow input projects the field server-side; a field reference to an upstream LLM's structured output binds the field column. A whole-item reference (`item`, `item.json` or `item.output` with no field) keeps the item as a whole.

## Output projection (`path:`)

`outputs[]` entries accept an optional `path:` selector that picks which field of the upstream op's result items to emit. The shape is `items.<field>` for a single-level field, or `items.<field>.<sub>...` for nested traversal:

```yaml
outputs:
  - name: ohlc_sql
    ref: "OHLC via SQL"
    path: items.table        # SQL retrieval — emit the rows table
  - name: news_html
    ref: "News HTML via S3"
    path: items.content      # S3 retrieval — emit the raw bytes/text
  - name: ohlc_agent
    ref: "OHLC via Agent"
    path: items.table        # agent retrieval — replays a generated plan and emits rows
  - name: prompt
    ref: "Summary"
    path: items.metadata.prompt   # nested traversal works for dict-shaped fields
```

When omitted, the path defaults are mode-derived: `items.table` for `mode: sql`, `items.content` for `mode: s3`, `items.table` for `mode: agent` (the agent replays a generated SQL/retrieval plan and emits rows), and `items.output` for LLM-op outputs.

For DataFrame-shaped fields (e.g. `items.table` from SQL retrievals which arrive as JSON-encoded DataFrames), the walker decodes the string once and continues traversal — so `items.table.symbol` projects the `symbol` column.

The path `items` (exactly, with no field) selects the whole result item rather than one field of it. Dynamic workflows use it to archive each leaf and each `export`ed op so later rounds can read any field of the stored item; see [`docs/SDK.md`](SDK.md#dynamic-workflows).

> **n8n note.** n8n-imported workflows do **not** support the `path:`
> selector — n8n's UI has no equivalent annotation. They fall back to the
> mode-derived default automatically, which covers the common
> case. To override the projection on an n8n-imported workflow, edit the
> compiled native graph or re-export as YAML.

## References

Operation `inputs` reference workflow input names or other op IDs. Message bodies can reference another op by using its bare ID as `content`; the parser inserts the formatting node needed to wire that value into the message. For multi-value templating, use an explicit `FormatOp`.

Data specs can reference upstream values through `params` entries:

```yaml
params:
  - label: id
    node: "News Retrieval - SQL"
    path: items.table.id
```

A `sql` retrieval may name each emitted row's record key as `key: {column: <name>}` inside its `data_spec`; a consumer then reads the key at `items.table.<name>`, the same column a `path` reads. See [`docs/OPS.md`](OPS.md#dataretrievalop) for the declaration and the checks that run when each task's result arrives.

For `DataRetrievalOp` placeholders whose upstream is another `DataRetrievalOp`, set `sample_value` in the upstream `data_spec` to supply a representative value for data-profile preflight without issuing a live sample query. Use a scalar for single-column sources, or a `{column: value, ...}` mapping when downstream `path` entries project specific columns. For a `LambdaOp` upstream, set `sample_value` on the op (or the Code node's `sample-value` note) the same way — preflight never executes user code, so it needs a representative value to resolve the placeholder.

An `aggregate_table` or `rowwise_columns` column may reference a workflow input or a `DataOp` by `node` alone: the column carries that op's literal values whole and takes no `path`.

A `sql`-mode retrieval must define its row order; see [`docs/OPS.md`](OPS.md#dataretrievalop) for the rule and its refusals. A retrieval whose whole result is one value declares `rows: table` instead.

Live sampling is **off by default**. The recommended path is to set `sample_value` on the upstream `data_spec` — that supplies a representative value at build time with zero live execution. To explicitly opt in to bounded live queries, set `LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING=1`. To skip data profiling entirely, set `LUMILAKE_DISABLE_DATA_PROFILE=1`.

When live sampling is enabled, preflight routes a bounded `LIMIT N` query through lumid-data-app (`POST /retrieve`), subject to the shared `LUMID_DATA_TIMEOUT_SECONDS` HTTP timeout. lumid-data-app is responsible for enforcing SELECT-only / read-only semantics and any per-tenant rate or row caps; the Lumilake server does not open database connections directly.

## Examples

Runnable examples live in `examples/templates/`. Each is shipped as a YAML + n8n pair; see `docs/E2E_DEMO.md` for the full reproduction recipe (data plane, demo dataset, deploy).

- `examples/templates/yaml/trading-agent.yaml` + `examples/templates/n8n/trading-agent.json`
- `examples/templates/yaml/agent-retrieval.yaml` + `examples/templates/n8n/agent-retrieval.json`
- `examples/templates/yaml/image-generation.yaml` + `examples/templates/n8n/image-generation.json`
- `examples/templates/yaml/lambda-json-rows.yaml` + `examples/templates/n8n/lambda-json-rows.json`

Use `lumilake job preview examples/templates/yaml/trading-agent.yaml --format yaml --input Stock=NVDA` to validate and inspect a YAML schedule without dispatching runtime work. Add `--optimizer <name>` to preview with a specific optimizer instead of the server default.
