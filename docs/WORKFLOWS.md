# Workflow Formats

Lumilake accepts three workflow input formats:

- **YAML** - a concise Lumilake-authored format for examples and hand-written workflows.
- **Native graph JSON** - serialized Lumilake graph payloads.
- **n8n JSON** - exported n8n workflows.

Pass the format with the CLI `--format` option or the `Workflow-Format` HTTP header when submitting directly to the API.

The server validates each input once, through one model of the whole thing, and reads typed fields afterwards. An n8n export is validated as it arrives (the request envelope, each workflow, each node with its notes, and each node type's `parameters`); a payload that fails names the node and the field.

An n8n node's notes are typed too: a boolean note is a JSON boolean (`true`, not `"true"` or `1`), and `op-type` and `mode` take the listed values. A numeric count — the `max-steps` note, an agent's `options.maxIterations` or a model node's `options.maxTokens` — is a JSON integer; a string, even one that looks numeric, is refused.

## Native graph JSON

A native graph is a mapping of op id to op payload, each payload naming `_id`, `_op`, `_inputs` and `_max_iter`, and the rest of its fields by the name the operation document gives them.

A wrapped native submission carries its graph under `graph` and the job seed under `seed` beside it. A bare payload, whose every top-level key is an op, reserves the key `seed` for the job seed, so an op there cannot carry that id.

An op key the op type does not name is refused at submit, and the refusal names the op and the key. The wiring keys are underscored: a payload that spells `id`, `op`, `inputs` or `max_iter` plainly is refused.

A graph key that differs from its op's `_id` is refused at submit.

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

`seed` is the job seed, an integer that defaults to 0 and is recorded with the job; a keyed `rowwise_seed` derives each row's seed from it. A native graph payload takes the same top-level field, and workflows submitted together must share one seed. A bare native payload reserves the key `seed` for it, so an op there cannot carry that id.

A submission gives each input a list of values. When `input_batch_size` is unset, each slice holds one row; set it to at least the longest list so the job runs in one slice.

In a one-slice job, inputs may carry different lengths. A shorter column is read whole by a whole-run op (a `list`, `expand` or `reduce` `LambdaOp`, or an `inner`, `full` or `many_to_many` `JoinOp`), or broadcast when it holds one value.

An op that pairs columns by position (a `row` or `aligned` `LambdaOp`, a chat or retrieval row-wise param) refuses columns of different lengths at submit and names the op. A classification op refuses unequal `query` and `candidates` counts, for literal lists at submit and for upstream columns when its pairs step runs.

When the job is sliced, every input must hold one value or the batch maximum, and the refusal names setting `input_batch_size` to the longest list as the remedy. A declared output whose row count follows a column shorter than the widest one is refused at submit.

A workflow with an unquoted `on`, `yes` or bare-number key is refused with a 400, because YAML reads such a key as a boolean or number and workflow keys must be strings.

An entry key its op type does not name is refused, and the refusal names the op and the field.

Supported YAML op types are `DataOp`, `DataRetrievalOp`, `MessageOp`, `LLMChatOp`, `LLMCompletionOp`, `LLMVisionOp`, `ImageGenerationOp`, `EmbeddingOp`, `ClassificationOp`, `HttpFetchOp`, `FormatOp`, `LambdaOp`, `ParseOp`, `RouterOp`, `JoinOp`, and `RepeatOp`. `InputOp` and `OutputOp` are generated from the `inputs` and `outputs` blocks.

`RepeatOp` repeats an op body a fixed number of times, one op per iteration:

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

A body may route its rows with a `RouterOp`, and a later body op reads a branch as `<bodyId>.<branch>`. In the example, `Answer` rewrites only the rows `Status` sends to `fail`, and `Gated` joins them back so every row reaches the next iteration.

`$in` is what the body reads: `input` on the first iteration and the previous iteration's `output` after it. An op outside the repeat that reads `Retry` gets the last iteration's `output`. A seeded body op draws a different seed in each iteration, so iterations never repeat one draw. Submit refuses a repeat it cannot unroll, for example a nested `RepeatOp`, a body id read from outside the repeat, or more than 1,000 unrolled entries in total.

### Per-row repeat (`key`, `until`, `attempt_seconds`)

A `RepeatOp` that names `key`, `until` and `attempt_seconds` runs the body once per keyed row instead of a fixed number of times. All three fields are required together, with a positive integer `max_iter` and no `times`:

```yaml
ops:
  - id: Updated
    op: RepeatOp
    input: Touched
    key: node_id
    until: accepted
    max_iter: 1000000
    attempt_seconds: [40, 80]
    output: ProfileStep
    body:
      - {id: ProfilePrompt, op: LambdaOp, inputs: [$in, TopicStrings], mode: list, fn_name: profile_prompt}
      - {id: ProfileChat, op: LLMChatOp, inputs: [ProfilePrompt], messages: [...], config: {model: ...}}
      - {id: ProfileReplyRow, op: LambdaOp, inputs: [ProfileChat], mode: row, fn_name: reply_row, code: ...}
      - {id: ProfileStep, op: LambdaOp, inputs: [$in, ProfileReplyRow, ProfileConfirmRow, TopicStrings], mode: list, fn_name: profile_decide}
  - {id: Endpoints, op: LambdaOp, inputs: [EpochZero, Updated], mode: list, fn_name: endpoints}
```

Each input row enters the body as its own carry row, `$in`. `key` names the field that identifies a row, `until` names the boolean stop field a finished body row carries, and `attempt_seconds` gives the first and every later attempt deadline in seconds. A false stop field feeds the row back into another iteration; true commits it. The gathered output is one list in input order, and the repeat id reads that list when the gather finishes. Submit lowers one body template per repeat and binds the body's references through the ordinary lowering: body ids resolve to private steps, `$in` is the carry port, and outer ids become read-only whole invariant lists. Submit refuses a nested repeat, a body id read from outside the repeat, an output that is not a body op, an output disconnected from the carry, a non-output observer in the body, an unknown reference, a cycle and a bare router output, naming the repeat and body op.

Inside a per-row repeat, a body `LambdaOp` takes a keyed seed as `seed: {key: {node, path}}` and a rowwise `LLMChatOp` takes one as `rowwise_seed: {key: {node, path}}`. The key's node must be the op's only row source, `$in` or one earlier body op, and its path must read the repeat's `key` field, for example `items.output.node_id`. A seeded `LambdaOp` runs in `mode: row` and is called as `fn(row, seed)`; a seeded chat sends one row with `n` 1 and no beam search, and cannot use `rowwise_messages`. Each seed is derived from the job `seed`, the body op, the iteration and the row's admission, so a retry of the same invocation keeps its seed, while a later iteration or a row re-admitted after expiry draws a new one. Submit refuses any other form, such as a list-mode op, a second input, another node or an invariant as the key source, or `pairing: shared`; a key that is missing, null or different from the row's key fails the job.

A graph with a per-row repeat is planned and placed once per job before execution: its schedule, template length and worker placement do not grow with the row count or `max_iter`. A keyed RepeatOp runs as one row execution for the whole input set and cannot be split into input slices, so submit one input value per job or set input_batch_size to the full input length.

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

A Code node with an `image` always runs as its own standalone `python` task. `expected-runtime-s` is a planning hint only; it is never enforced.

In an n8n `chainLlm` prompt, a reference like `{{ $('Node').item.<field> }}` renders that node's item field (nested traversal works, e.g. `item.output.<field>` or `item.json.<field>`). A field reference to a row-mode Code node runs that node as a standalone `python` task and binds the field as a column; a field reference to a workflow input binds the field as a column instead of the whole item; a field reference to an upstream LLM's structured output binds the field column. A whole-item reference (`item`, `item.json` or `item.output` with no field) keeps the item as a whole.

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

When omitted, the path defaults are mode-derived: `items.table` for `mode: sql`, `items.content` for `mode: s3`, `items.table` for `mode: agent`, and `items.output` for LLM-op outputs.

Paths traverse into table fields, so `items.table.symbol` projects the `symbol` column.

The path `items` (exactly, with no field) selects the whole result item rather than one field of it. Dynamic workflows use it to archive each leaf and each `export`ed op so later rounds can read any field of the stored item; see [`docs/SDK.md`](SDK.md#dynamic-workflows).

> **n8n note.** n8n-imported workflows do **not** support the `path:` selector — n8n's UI has no equivalent annotation. They fall back to the mode-derived default automatically, which covers the common case. To override the projection on an n8n-imported workflow, edit the compiled native graph or re-export as YAML.

## References

Operation `inputs` reference workflow input names or other op IDs. Message bodies can reference another op by using its bare ID as `content`. For multi-value templating, use an explicit `FormatOp`.

Data specs can reference upstream values through `params` entries:

```yaml
params:
  - label: id
    node: "News Retrieval - SQL"
    path: items.table.id
```

A `sql` retrieval can name the column that identifies its rows with `key: {column: <name>}`; see [`docs/OPS.md`](OPS.md#dataretrievalop).

For `DataRetrievalOp` placeholders whose upstream is another `DataRetrievalOp`, set `sample_value` in the upstream `data_spec` to supply a representative value for data-profile preflight without issuing a live sample query. Use a scalar for single-column sources, or a `{column: value, ...}` mapping when downstream `path` entries project specific columns. For a `LambdaOp` upstream, set `sample_value` on the op (or the Code node's `sample-value` note) the same way — preflight never executes user code, so it needs a representative value to resolve the placeholder.

An `aggregate_table` or `rowwise_columns` column may reference a workflow input or a `DataOp` by `node` alone: the column carries that op's literal values whole and takes no `path`.

A `sql`-mode retrieval must define its row order; see [`docs/OPS.md`](OPS.md#dataretrievalop) for the rule and its refusals. A retrieval whose whole result is one value declares `rows: table` instead.

Live sampling is **off by default**. The recommended path is to set `sample_value` on the upstream `data_spec` — that supplies a representative value at build time with zero live execution. To explicitly opt in to bounded live queries, set `LUMILAKE_DATA_PROFILE_ENABLE_LIVE_SAMPLING=1`. To skip data profiling entirely, set `LUMILAKE_DISABLE_DATA_PROFILE=1`.

When live sampling is enabled, preflight routes a bounded `LIMIT N` query through lumid-data-app (`POST /retrieve`), subject to the shared `LUMID_DATA_TIMEOUT_SECONDS` HTTP timeout.

## Examples

Runnable examples live in `examples/templates/`. Each is shipped as a YAML + n8n pair; see `docs/E2E_DEMO.md` for the full reproduction recipe (data plane, demo dataset, deploy).

- `examples/templates/yaml/trading-agent.yaml` + `examples/templates/n8n/trading-agent.json`
- `examples/templates/yaml/agent-retrieval.yaml` + `examples/templates/n8n/agent-retrieval.json`
- `examples/templates/yaml/image-generation.yaml` + `examples/templates/n8n/image-generation.json`
- `examples/templates/yaml/lambda-json-rows.yaml` + `examples/templates/n8n/lambda-json-rows.json`

Use `lumilake job preview examples/templates/yaml/trading-agent.yaml --format yaml --input Stock=NVDA` to validate and inspect a YAML schedule without dispatching runtime work. Add `--optimizer <name>` to preview with a specific optimizer instead of the server default.
