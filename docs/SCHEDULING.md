# Scheduling for Dynamic Jobs

How Lumilake orders and dispatches work, and why dynamic (chain) jobs need more than a simple item-count round-robin. This page describes the scheduling behaviour and the reasoning behind it.

For control-plane topology, the package map and the storage model, see [`docs/ARCHITECTURE.md`](ARCHITECTURE.md). For the operation classes a workload is built from, see [`docs/OPS.md`](OPS.md). For the settings named here, see [`docs/ENV.md`](ENV.md).

## 1. Scope

Covered: the chain model and why it is hard, how dispatch decides what runs, what causes idle workers, how fair share is measured, and where cost estimation belongs.

Not covered: intra-graph placement, which HALO handles after a batch is chosen.

## 2. The chain model

A dynamic workflow turns a job into a **chain**. The parent job owns the run; each round is planned by an LLM, submitted as a child job, awaited, and the next round is planned from the result. The loop ends when the planner returns a stop plan or the round cap is reached, so **chain length is not known up front** — the planner decides at runtime, and round `k+1` cannot be queued, batched or anticipated before round `k` finishes.

Two consequences follow. **A chain pays one queueing delay per round:** rounds are awaited back to back with no sleep, so the gap between them is queueing, not planner think-time; a chain of *R* rounds queues *R* times, and its end-to-end latency is the sum of those waits plus execution. And **each round arrives cold:** a round enters the queue as a fresh child job with its own enqueue time. The parent carries `chain_id` and `chain_round` so the scheduler can tell round 7 of 8 from a first-time submission.

The unit the user cares about is the **chain**, not the round.

## 3. What the scheduler does

Each pass, the scheduler looks at the free workers first and then picks a batch they can run, so a job that no free worker can take never holds up one that a free worker can. The pass repeats without blocking, so an idle worker gets work as soon as there is any it can serve.

Two conditions make a job wait rather than run:

- **No free worker fits it right now.** The job stays queued and the scheduler tries again as workers free up; cancel the job to release it.
- **No worker in the cluster can ever fit it.** A request no worker can satisfy — hardware above every worker, or a `gpu_model` no worker has — fails after the scheduler has watched it for `LUMILAKE_UNSATISFIABLE_DWELL_OBSERVATIONS` consecutive passes and at least `LUMILAKE_UNSATISFIABLE_DWELL_SECONDS`, with an error naming the CPU and memory each task asked for. `LUMILAKE_CAPACITY_AWARE_SELECTION=0` turns this failure off: the job then waits indefinitely.

Jobs run in separate batches when their principal, bearer token, `config.api` credential, lumid.data job credential, optimizer or hardware request differs, because one FlowMesh dispatch carries one of each. Within those batches, a GPU job never suppresses a CPU-only job under the same principal, token, optimizer and hardware request; the capacity-aware-selection lever (`LUMILAKE_CAPACITY_AWARE_SELECTION`, on by default) is what keeps that split, at the cost of some co-batching. A running batch is never preempted.

`LUMILAKE_DISPATCH_QUEUE_DEPTH` (default `1`) sets how many batches a worker may carry at once. A higher value lets the next batch's CPU work overlap the current batch's GPU work, and a later job, including a higher-priority one, then waits behind up to depth − 1 of the earlier batches already queued on that worker.

## 4. GPU memory fractions

A node runs only on a GPU worker whose owned memory fraction (`gpu_memory_fraction`) is at least the fraction its engine reserves (`gpu_memory_utilization`); a whole-device worker takes any value.

## 5. What still causes idle workers

A bubble is idle worker time while the queue holds a job that worker could have served. Idle time with only GPU work queued and no GPU free is not a bubble. The scheduler checks capacity before choosing a batch, and the capacity-aware split keeps a GPU job from blocking its CPU-only siblings.

One bubble remains: a worker is claimed as a whole and its group is a fixed size (`LUMILAKE_CPU_WORKER_GROUP_SIZE`, `LUMILAKE_GPU_WORKER_GROUP_SIZE`). A job needing two of a worker's eight GPUs still claims the whole worker, and a group of four cannot be assembled from three free workers whose combined capacity would suffice. Sizing the group to the demand recovers that.

## 6. Scheduling policies

`LUMILAKE_SCHEDULER_POLICY` selects the policy by name. A policy takes the candidate *set* and returns the batch subset, so a policy can score sets of jobs rather than each job alone — batch execution cost is not separable over its members (a model swap is charged once per distinct model in the batch, not per item).

The policy chooses which queued jobs go into the next batch, and nothing else. A candidate that has been passed over `LUMILAKE_STARVATION_LIMIT` times goes ahead of the policy: starved jobs are taken first, oldest first, and the rest of the batch is filled with workflows similar to them. Otherwise the policy sees the whole pool of candidates and the batch size. A pass on which no free worker could run the job does not count as being passed over. Everything after selection — the optimizer, the dispatch — is the same under every policy.

Each policy returns at most `batch_size` ids, a subset of the candidates, and may use only the queued jobs, their graphs, and what has already run — never the future. The policies:

- **`default`**: affinity clustering with per-user round-robin fairness. It clusters the candidates by a distance over base models, system-prompt tokens and graph size, and picks the batch-sized subset with the lowest average intra-batch distance. It then keeps one job per user in round-robin order (that user's affinity pick when it has one), and fills the rest of the batch in affinity order, then candidate order. It is the default because it needs no cost estimate, so it orders every workload, including ones the cost model cannot estimate.
- **`fifo`**: enqueue order (`enqueued_at`, then `workflow_id`).
- **`spt`**: smallest `estimate_area` first; jobs without an estimate after all estimated ones; ties by enqueue order.
- **`lpt`**: largest `estimate_area` first; jobs without an estimate after all estimated ones; ties by enqueue order.
- **`plas`**: program-level least attained service (Autellix). Keyed by the job's chain (`chain_id`, else the request id), lowest attained service first; ties by enqueue order. Each admitted job charges its `estimate_area` to the chain.
- **`cohort_pack`**: dispatches units of chains cut from template-pure cohorts. Slices are grouped by chain, round and template (the request's template hash: the workflow without its inputs), so a group never mixes templates. The *cohort* of a ready template and round `r` is the chains ready on it plus every chain whose last committed round is `r - 1`, whose committed template history matches theirs, and which is not itself ready on another template or round (a round-0 cohort has no mates). A mate counts with the size of the largest batch its last committed round went out in (a round dispatched in several batches counts as its widest batch). There is no time bound, and Lumilake has no end-of-chain signal, so a chain that has ended keeps counting as a mate: a unit waiting for it goes after more than `patience` misses, or at once when no complete unit is ready (the anchor then falls back to any unit). On every selection the cohort is cut into balanced *units* of whole chains, in chain order, aiming at `ceil(S / B)` units for `S` cohort slices and batch size `B`; the cut never divides a chain between units, and a chain wider than `B` is a unit alone. A unit is complete when every chain cut into it is ready. The anchor unit is template-pure. Units are recomputed, not remembered: chains batched together usually arrive together and so are cut together again, but a chain that joins the cohort later can change the cut. A dispatch never exceeds the batch size, so an anchor unit with more than `B` slices goes out over several dispatches: this one takes its first `B` slices (its members in cut order, each group's slices by enqueue time, slice index and workflow id) and the rest stays queued for later selections. The anchor is the complete unit whose slices have the highest miss count, oldest first among ties; an incomplete unit passed over more than `patience` dispatches goes first instead: the one passed over most, then the lexically smallest chain id (a longer id ranks ahead of an id it extends), then the oldest. The global `LUMILAKE_STARVATION_LIMIT` overrides every policy once a candidate reaches it, so the effective release threshold is the smaller of `patience + 1` policy-level misses and that limit; set the limit above `patience` to let units wait for their mates as configured. Unless the unit is spread over lanes (below), the remaining room is filled by considering up to three whole ready rounds of any unit, of other templates too, and keeping the set with the lowest estimated time per slice, if it is strictly lower than the unit alone (ties: break the fewest other units, then take the rounds with the lowest total enqueue-order rank). With no fixed or mixing cost and `beta` `>= 1`, merging never lowers the time per slice, so the batch stays template-pure; with `beta < 1` the economy of scale alone can make merging pay. The batch-cost model (the `fixed_seconds`, `mix_seconds`, `beta`, `area_to_seconds` and `batch_size` args) turns the fixed and mixing costs into slice units using the per-slice `estimate_area` of the anchor unit's first round (a job the cost model cannot estimate counts as area `1`), then compares candidate batches by slice count, so slices count as equally costly. When the free-lane count is known, the unit's batch may be cut so the rest goes out on lanes that would otherwise idle (the free lanes minus one per other ready unit), while the model says each extra batch saves at least `gamma` times the lane-time it costs; that batch is not filled. The free-lane count is the number of whole dispatches the free workers can serve for the anchor unit's jobs: workers that meet its hardware, divided by the worker group size of each class it claims (a CPU-only partition claims a CPU group; a GPU partition a GPU and a CPU group; a configured CPU group of zero still claims one CPU worker when the work has a `DataRetrievalOp`, API-mode or `LambdaOp` step), taking the smallest; `0` when no class is claimed. When the candidates need a task type only some workers serve, the CPU side is also bounded by the eligible CPU workers advertising every such type (the union over the anchor unit's candidates, a conservative bound), and the count is `0` when the free workers' hardware is not known. The policy sees it only while `LUMILAKE_CAPACITY_AWARE_SELECTION` is on (its default); with it off the policy does not spread.

  `cohort_pack` takes these keys in `LUMILAKE_SCHEDULER_CUSTOM_ARGS` (a JSON object, e.g. `{"patience": 3, "gamma": 0.5}`); an unknown key or a value outside its constraint fails server startup:

  | Key | Meaning | Constraint | Default |
  |-----|---------|------------|---------|
  | `fixed_seconds` | Fixed cost per batch, in seconds. | finite, `>= 0` | `0.0` |
  | `mix_seconds` | Cost per extra distinct template in a batch, in seconds. | finite, `>= 0` | `0.0` |
  | `beta` | Economy-of-scale exponent: a `k`-slice batch scales its per-slice work by `(k / batch_size) ** (beta - 1)`. | finite, `> 0` | `1.0` |
  | `area_to_seconds` | Seconds of unit-speed work per unit of `estimate_area`. The fixed and mixing costs are divided by this times the per-slice `estimate_area` of the anchor unit's first round to get slice units; a job the cost model cannot estimate counts as area `1`. Candidate batches are then compared by slice count. | finite, `> 0` | `1.0` |
  | `gamma` | Spreading break-even factor: a unit's batch is cut for one more idle lane while the time saved is at least this multiple of the lane-time it costs. | finite, `>= 0` | `1.0` |
  | `batch_size` | Reference batch size of the economy-of-scale factor and of the spreading rule (distinct from the dispatch batch size `B`). | `> 0` | `10` |
  | `patience` | An incomplete unit whose slices have been passed over more than this many dispatches stops waiting for its missing mates and goes first. A chain that has ended keeps counting as a mate, so a unit waiting for it goes after more than this many misses, or at once when no complete unit is ready. | `>= 0` | `8` |

The size-based policies (`spt`, `lpt`) and the attained-service policy (`plas`) use the analytic cost model of §7. `estimate_area` is a predicted critical-path estimate charged when a job is admitted; it is never reconciled against observed duration, so a persistently wrong estimate distorts the ordering. A policy orders only the jobs the batch is chosen from, so it cannot rebalance across principals.

## 7. Where cost estimation belongs

HALO already estimates execution cost, but it does so for a batch that has already been chosen, and it minimises makespan **within** a batch. Nothing optimised **across** batches. Selection needs a different quantity — how much resource-area an item will consume — to rank items before a batch exists.

Selection uses the same GPU cost function as HALO rather than a second estimator. Two cost models that disagree would be worse than one imperfect one.

```text
   graph ops --> per-op duration        --+
                   GPU: HALO's own cost   |
                   DB / CPU: coefficients |
                                          +-> critical path (not the sum;
   hardware request --> dominant share ---+     the graph runs in parallel)
                                                      |
                                                      v
                                            area = path * share
```

Estimates are **analytic and hyperparameter-first**. There is no trace corpus, so nothing here fits or learns; every coefficient is a named setting with a reasoned default. That is a deliberate trade: the estimates are coarser than HALO's own — which derives input counts per node where this uses a configured default — in exchange for having no dependency on data that does not exist yet. Calibrating the coefficients against measured durations is the obvious later step, and requires a corpus first.

### HALO model sizing

HALO infers each GPU model's parameter count from a built-in size table, the size in the model name (`7B`, `560M`), or the model's weight headers (local Hugging Face cache, else the Hub); if none gives a size, planning fails with an error naming the model.
