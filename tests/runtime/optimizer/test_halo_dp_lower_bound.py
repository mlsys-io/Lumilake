"""The DP lower bound must never prune the optimal schedule, and it must keep
the state count bounded on wide multi-entry graphs."""

import math
import random
from collections.abc import Sequence

import pytest

from lumilake_hook import DataProfileCostEstimate, DataProfileResultRow, GpuDevice
from lumilake_server.data_specs import DataSpecModel
from lumilake_server.runtime.optimizer.halo import HaloOptimizer
from lumilake_server.runtime.optimizer.schedule.halo_dp import DPSolver
from lumilake_server.runtime.optimizer.schedule.models import (
    DBQuery,
    QueryPlanChoice,
    ScheduleNode,
    Worker,
)
from lumilake_server.runtime.runtime_graph import RuntimeGraph
from lumilake_server.runtime.runtime_ops import RuntimeOp
from tests.support.data_specs import runtime_op
from tests.support.worker_profiles import worker_profile


def _op(node_id: str, engine: str, model: str) -> RuntimeOp:
    if engine == "vllm":
        return RuntimeOp(
            node_id=node_id,
            task_type="inference",
            backend="vllm",
            model=model,
            data_spec=DataSpecModel(),
            inference_spec={},
        )
    if engine == "db":
        return RuntimeOp(
            node_id=node_id,
            task_type="data_retrieval",
            backend="data_retrieval",
            model="",
            data_spec=DataSpecModel(),
            inference_spec={},
        )
    return RuntimeOp(
        node_id=node_id,
        task_type="python",
        backend="python",
        model="",
        data_spec=DataSpecModel(),
        inference_spec={},
    )


def _plans(rng: random.Random):
    return tuple(
        QueryPlanChoice(
            plan_id=f"p{idx}",
            description="plan",
            cost=None,
            raw_cost=rng.uniform(1.0, 9.0),
            footprints={"t": rng.randint(1, 5)},
        )
        for idx in range(rng.randint(1, 3))
    )


def _random_solver_kwargs(rng: random.Random, *, gpu_worker_count: int) -> dict:
    node_count = rng.randint(4, 7)
    gpu_workers = [f"gpu-{i}" for i in range(gpu_worker_count)]
    cpu_workers = [f"cpu-{i}" for i in range(rng.randint(1, 3))]
    nodes: list[str] = []
    graph: dict[str, ScheduleNode] = {}
    dependencies: dict[str, tuple[str, ...]] = {}
    plan_choices: dict[tuple[str, str], tuple[QueryPlanChoice, ...]] = {}
    node_worker_options: dict[str, tuple[str, ...]] = {}
    exec_table: dict[tuple[str, str], float] = {}
    for idx in range(node_count):
        node_id = f"n{idx}"
        parents = tuple(f"n{j}" for j in range(idx) if rng.random() < 0.35)
        if gpu_workers and rng.random() < 0.55:
            engine = "vllm"
            model = rng.choice(["mA", "mB"])
        elif rng.random() < 0.5:
            engine = "db"
            model = ""
        else:
            engine = "python"
            model = ""
        queries: tuple[DBQuery, ...] = ()
        if engine == "db" or rng.random() < 0.3:
            query_name = f"{node_id}_query"
            queries = (DBQuery(name=query_name, sql="", parameters={}),)
            plan_choices[(node_id, query_name)] = _plans(rng)
        graph[node_id] = ScheduleNode(
            op=_op(node_id, engine, model), engine=engine, db_queries=queries
        )
        dependencies[node_id] = parents
        nodes.append(node_id)
        tier = gpu_workers if engine == "vllm" else cpu_workers
        width = rng.randint(1, len(tier)) if rng.random() < 0.3 else len(tier)
        eligible = tuple(tier[:width])
        node_worker_options[node_id] = eligible
        if engine == "vllm":
            for worker_id in eligible:
                exec_table[(node_id, worker_id)] = rng.uniform(2.0, 8.0) * (
                    1.0 + 0.2 * (int(worker_id.split("-")[1]) % 3)
                )
    workers = {
        worker_id: Worker(id=worker_id, kind="gpu", device="cuda:0")
        for worker_id in gpu_workers
    }
    workers.update(
        {
            worker_id: Worker(id=worker_id, kind="cpu", device="cpu")
            for worker_id in cpu_workers
        }
    )
    model_init = rng.uniform(3.0, 15.0)

    def exec_cost_fn(node: ScheduleNode, worker: Worker) -> float:
        return exec_table[(node.node_id, worker.id)]

    def cache_multiplier(signatures, choice: QueryPlanChoice) -> float:
        overlap = 0
        for signature in signatures:
            for name, weight in signature.footprints:
                if name in choice.footprints:
                    overlap += min(weight, choice.footprints[name])
        if overlap <= 0:
            return 1.0
        return max(0.5, 1.0 - 0.03 * overlap)

    def model_init_cost(node: ScheduleNode, last_model: str | None) -> float:
        if node.engine != "vllm":
            return 0.0
        return 0.0 if node.op.model == last_model else model_init

    def llm_cache_bonus(
        _node: ScheduleNode, last_node: str | None, parents: Sequence[str]
    ) -> float:
        if not parents or not last_node:
            return 1.0
        return 0.9 if last_node in parents else 1.0

    worker_ids = tuple(gpu_workers + cpu_workers)
    return {
        "graph": graph,
        "dependencies": dependencies,
        "workers": workers,
        "worker_ids": worker_ids,
        "plan_choices": plan_choices,
        "window_size": rng.choice([1, 2]),
        "exec_cost_fn": exec_cost_fn,
        "cache_multiplier_fn": cache_multiplier,
        "model_init_cost_fn": model_init_cost,
        "llm_cache_bonus_fn": llm_cache_bonus,
        "node_ids": nodes,
        "epoch_penalty_fn": lambda epoch: 1.0 * (1.0 + 0.1 * epoch),
        "cpu_load_cost_weight": rng.uniform(0.3, 1.2),
        "cpu_load_early_weight": rng.uniform(0.5, 2.2),
        "cpu_cost_mode": rng.choice(["default", "naive"]),
        "disable_cpu_load_cost": rng.random() < 0.1,
        "node_worker_options": node_worker_options,
        "gpu_worker_ids": tuple(gpu_workers) or None,
        "cpu_worker_ids": tuple(cpu_workers),
        "gpu_cost_max_weight": rng.uniform(0.5, 1.0),
        "gpu_cost_sum_weight": rng.uniform(0.0, 0.5),
        "gpu_batch_slack": rng.choice([0, 1]),
        "enable_batch_shape_pruning": rng.choice([True, False]),
        "enable_worker_symmetry": rng.choice([True, False]),
        "cache_multiplier_floor": 0.5,
        "gpu_depth_cost_weight": rng.uniform(0.0, 1.5),
        "debug_log": False,
        "progress_enabled": False,
    }


def test_lower_bound_keeps_the_exact_optimum_on_random_graphs() -> None:
    rng = random.Random(12345)
    gpu_counts: set[int] = set()
    for index in range(96):
        gpu_worker_count = (0, 1, 2, 3)[index % 4]
        kwargs = _random_solver_kwargs(rng, gpu_worker_count=gpu_worker_count)
        pruned = DPSolver(**kwargs, enable_lower_bound_pruning=True)
        unpruned = DPSolver(**kwargs, enable_lower_bound_pruning=False)
        pruned_cost = pruned.solve()[0]
        unpruned_cost = unpruned.solve()[0]
        assert math.isclose(pruned_cost, unpruned_cost, rel_tol=1e-9, abs_tol=1e-9), (
            f"graph {index} gpu_workers={gpu_worker_count}: "
            f"pruned={pruned_cost} unpruned={unpruned_cost}"
        )
        assert pruned._solve_calls <= unpruned._solve_calls
        gpu_counts.add(gpu_worker_count)
    assert gpu_counts == {0, 1, 2, 3}


def _wide_graph(groups: int):
    """Independent 24-node entries shaped like the TrialGPT batch."""
    nodes: dict[str, ScheduleNode] = {}
    order: list[str] = []
    dependencies: dict[str, tuple[str, ...]] = {}
    plans: dict[tuple[str, str], tuple[QueryPlanChoice, ...]] = {}

    def add(node: ScheduleNode, parents: Sequence[str]) -> None:
        nodes[node.node_id] = node
        order.append(node.node_id)
        dependencies[node.node_id] = tuple(parents)
        if node.db_queries:
            qname = node.db_queries[0].name
            plans[(node.node_id, qname)] = tuple(
                QueryPlanChoice(
                    plan_id=f"{node.node_id}-plan{i}",
                    description="plan",
                    cost=None,
                    raw_cost=cost,
                    footprints={f"tbl_{node.node_id}": fp},
                )
                for i, (cost, fp) in enumerate(
                    [(40.0, 10), (32.0, 8), (24.0, 6), (16.0, 4)]
                )
            )

    def db(nid: str, parents: Sequence[str]) -> None:
        add(
            ScheduleNode(
                op=_op(nid, "db", ""),
                engine="db",
                db_queries=(DBQuery(name=f"{nid}_query", sql="", parameters={}),),
            ),
            parents,
        )

    def py(nid: str, parents: Sequence[str]) -> None:
        add(ScheduleNode(op=_op(nid, "python", ""), engine="python"), parents)

    def llm(nid: str, parents: Sequence[str]) -> None:
        add(
            ScheduleNode(op=_op(nid, "vllm", "Qwen/Qwen3.8-27B-FP8"), engine="vllm"),
            parents,
        )

    for g in range(groups):
        p = f"g{g}_"
        db(p + "r1", ())
        db(p + "r2", ())
        db(p + "r3", ())
        py(p + "seg", (p + "r3",))
        py(p + "pair", (p + "r1", p + "r2"))
        py(p + "prompts", (p + "pair", p + "seg"))
        py(p + "norm", (p + "r1",))
        for v in ("v1", "v2"):
            py(p + v + "_lookup", (p + "prompts", p + "norm"))
            llm(p + v, (p + v + "_lookup",))
            py(p + v + "_merge", (p + v + "_lookup", p + v))
        py(p + "join", (p + "prompts", p + "v1_merge", p + "v2_merge"))
        py(p + "agg", (p + "join",))
        py(p + "v3_lookup", (p + "agg",))
        llm(p + "v3", (p + "v3_lookup",))
        py(p + "v3_merge", (p + "v3_lookup", p + "v3"))
        py(p + "assess", (p + "agg", p + "v3_merge"))
        py(p + "scored", (p + "join", p + "assess"))
        py(p + "rank", (p + "scored",))
        py(p + "out", (p + "rank",))
        py(p + "v1_text", (p + "v1_merge",))
        py(p + "v2_text", (p + "v2_merge",))

    gpu_ids = ("gpu-0",)
    cpu_ids = ("cpu-0",)
    workers = {
        "gpu-0": Worker(id="gpu-0", kind="gpu", device="cuda:0"),
        "cpu-0": Worker(id="cpu-0", kind="cpu", device="cpu"),
    }
    options = {
        nid: (gpu_ids if node.engine == "vllm" else cpu_ids)
        for nid, node in nodes.items()
    }
    return nodes, order, dependencies, plans, workers, options


def _trialgpt_shape_graph(groups: int):
    nodes: dict[str, RuntimeOp] = {}
    order: list[str] = []

    def add(op: RuntimeOp) -> None:
        nodes[op.node_id] = op
        order.append(op.node_id)

    def db(nid: str, parents=()):
        add(
            runtime_op(
                node_id=nid,
                task_type="data_retrieval",
                backend="data_retrieval",
                model="data_retrieval",
                data_spec={
                    "type": "lumid",
                    "mode": "sql",
                    "template": "SELECT 1 FROM t",
                },
                model_spec={},
                inference_spec={},
                dependencies=tuple(parents),
            )
        )

    def py(nid: str, parents=()):
        add(
            runtime_op(
                node_id=nid,
                task_type="python",
                backend="python",
                model="",
                data_spec={
                    "code": "def f(c):\n    return c[0]\n",
                    "plan": [],
                    "timeout_s": 600,
                },
                model_spec={},
                inference_spec={},
                dependencies=tuple(parents),
            )
        )

    def llm(nid: str, parents=(), source: str | None = None):
        columns = (
            [{"label": "x", "node": source, "path": "items.output"}]
            if source is not None
            else []
        )
        add(
            runtime_op(
                node_id=nid,
                task_type="inference",
                backend="vllm",
                model="Qwen/Qwen3.8-27B-FP8",
                data_spec={"type": "dataframe", "columns": columns},
                model_spec={},
                inference_spec={"max_tokens": 512},
                dependencies=tuple(parents),
            )
        )

    plans: dict[str, list[DataProfileResultRow]] = {}
    for g in range(groups):
        p = f"g{g}_"
        db(p + "r1")
        db(p + "r2")
        db(p + "r3")
        py(p + "seg", (p + "r3",))
        py(p + "pair", (p + "r1", p + "r2"))
        py(p + "prompts", (p + "pair", p + "seg"))
        py(p + "norm", (p + "r1",))
        for v in ("v1", "v2"):
            py(p + v + "_lookup", (p + "prompts", p + "norm"))
            llm(p + v, (p + v + "_lookup",), source=p + "prompts")
            py(p + v + "_merge", (p + v + "_lookup", p + v))
        py(p + "join", (p + "prompts", p + "v1_merge", p + "v2_merge"))
        py(p + "agg", (p + "join",))
        py(p + "v3_lookup", (p + "agg",))
        llm(p + "v3", (p + "v3_lookup",), source=p + "agg")
        py(p + "v3_merge", (p + "v3_lookup", p + "v3"))
        py(p + "assess", (p + "agg", p + "v3_merge"))
        py(p + "scored", (p + "join", p + "assess"))
        py(p + "rank", (p + "scored",))
        py(p + "out", (p + "rank",))
        py(p + "v1_text", (p + "v1_merge",))
        py(p + "v2_text", (p + "v2_merge",))
        for r in ("r1", "r2", "r3"):
            nid = p + r
            q = f"{nid}_query"
            plans[f"data_profile::{nid}::{q}"] = [
                DataProfileResultRow(
                    node_id=nid,
                    raw_node_id=nid,
                    query_name=q,
                    table=f"tbl{nid[-3:]}",
                    cost_estimates=[
                        DataProfileCostEstimate(
                            plan_id=f"{nid}-plan{idx}",
                            description=f"plan {idx}",
                            raw_cost=cost,
                            footprints={f"tbl{nid[-3:]}": fp},
                        )
                        for idx, (cost, fp) in enumerate(
                            [(40.0, 10), (32.0, 8), (24.0, 6), (16.0, 4)]
                        )
                    ],
                )
            ]
    graph = RuntimeGraph(
        nodes=nodes, node_order=order, output_node_map={}, dsl_to_runtime={}
    )
    profiles = {
        "gpu-0": worker_profile(
            devices=(GpuDevice(),), task_types={"python", "data_retrieval"}
        ),
        "cpu-0": worker_profile(task_types={"python", "data_retrieval"}),
    }
    return graph, profiles, plans


def test_lower_bound_bounds_states_on_the_192_node_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph, profiles, plans = _trialgpt_shape_graph(8)
    assert len(graph.nodes) == 192
    lines: list[str] = []
    optimizer = HaloOptimizer()
    monkeypatch.setattr(
        optimizer.logger, "info", lambda msg, *args: lines.append(str(msg) % args)
    )
    schedule = optimizer.generate_schedule(
        graph=graph,
        worker_names=["gpu-0", "cpu-0"],
        worker_profiles=profiles,
        data_profile_results=plans,
    )
    scheduled = [
        node_id
        for worker_nodes in schedule.worker_assignment.values()
        for node_id in worker_nodes
    ]
    assert len(scheduled) == 192
    assert set(scheduled) == set(graph.nodes)
    solved = [line for line in lines if "Halo DP solved:" in line]
    assert solved, lines
    states = int(solved[-1].split("states=")[1].split()[0])
    memo = int(solved[-1].split("memo=")[1].split()[0])
    assert states < 10_000
    assert memo < 10_000


def test_progress_log_reports_root_cost_not_subproblem_cost() -> None:
    nodes, order, dependencies, plans, workers, options = _wide_graph(3)
    lines: list[str] = []
    solver = DPSolver(
        graph=nodes,
        dependencies=dependencies,
        workers=workers,
        worker_ids=("gpu-0", "cpu-0"),
        plan_choices=plans,
        window_size=2,
        exec_cost_fn=lambda node, worker: (
            (0.5846 * 27.0 + 0.15) if node.engine == "vllm" else 0.0
        ),
        cache_multiplier_fn=lambda sigs, choice: 1.0,
        model_init_cost_fn=lambda node, last: (
            135.0 if node.engine == "vllm" and last != node.op.model else 0.0
        ),
        llm_cache_bonus_fn=lambda node, last, parents: 1.0,
        node_ids=order,
        epoch_penalty_fn=lambda epoch: 1.0 * (1.0 + 0.1 * epoch),
        cpu_load_cost_weight=1.1375,
        cpu_load_early_weight=2.2,
        node_worker_options=options,
        gpu_worker_ids=("gpu-0",),
        cpu_worker_ids=("cpu-0",),
        gpu_cost_max_weight=1.0,
        gpu_cost_sum_weight=0.0,
        gpu_batch_slack=0,
        cache_multiplier_floor=0.5,
        gpu_depth_cost_weight=1.075,
        debug_log=True,
        progress_enabled=True,
        progress_interval_s=1e-9,
        progress_logger=lines.append,
    )
    cost, _, _ = solver.solve()
    progress = [line for line in lines if "[DP][progress]" in line]
    assert progress, "progress lines must be emitted"
    reported = [
        float(line.split("best=")[1].split()[0])
        for line in progress
        if "best=" in line and line.split("best=")[1].split()[0] != "n/a"
    ]
    # Every reported best must be a root-level schedule cost, i.e. at least the
    # final optimum (intermediate root candidates are >= optimum).
    assert reported
    assert all(value >= cost - 1e-9 for value in reported)
    best_lines = [line for line in lines if "[DP][best]" in line]
    for line in best_lines:
        value = float(line.split("cost=")[1].split()[0])
        assert value >= cost - 1e-9


def _http_op(node_id: str) -> RuntimeOp:
    return RuntimeOp(
        node_id=node_id,
        task_type="http",
        backend="http",
        model="",
        data_spec=DataSpecModel(),
        inference_spec={},
    )


def _unequal_worker_kwargs(rng: random.Random, gpu_worker_count: int) -> dict:
    """Random graph with HTTP nodes, unequal GPU workers and uneven eligibility."""
    kwargs = _random_solver_kwargs(rng, gpu_worker_count=gpu_worker_count)
    nodes = kwargs["graph"]
    order = list(kwargs["node_ids"])
    for idx in range(2):
        nid = f"http{idx}"
        parents = tuple(order[-2:]) if order else ()
        nodes[nid] = ScheduleNode(op=_http_op(nid), engine="http", db_queries=())
        kwargs["dependencies"][nid] = parents
        order.append(nid)
        kwargs["node_worker_options"][nid] = kwargs["cpu_worker_ids"]
    kwargs["node_ids"] = order
    kwargs["http_latency_s"] = {
        nid: rng.uniform(0.5, 4.0) for nid in order if nodes[nid].engine == "http"
    }
    gpu_ids = tuple(kwargs["gpu_worker_ids"])
    for idx, wid in enumerate(gpu_ids):
        kwargs["workers"][wid] = Worker(
            id=wid,
            kind="gpu",
            device="cuda:0",
            capacity=1.0 + 0.5 * idx,
            gpu_memory_fraction=0.25 * (idx + 1),
        )
    return kwargs


@pytest.mark.parametrize("gpu_count", [2, 3])
def test_lower_bound_exact_with_http_nodes_and_unequal_workers(
    gpu_count: int,
) -> None:
    rng = random.Random(2026 + gpu_count)
    for index in range(24):
        kwargs = _unequal_worker_kwargs(rng, gpu_count)
        pruned = DPSolver(**kwargs, enable_lower_bound_pruning=True)
        unpruned = DPSolver(**kwargs, enable_lower_bound_pruning=False)
        pruned_cost = pruned.solve()[0]
        unpruned_cost = unpruned.solve()[0]
        assert math.isclose(pruned_cost, unpruned_cost, rel_tol=1e-9, abs_tol=1e-9), (
            f"gpus={gpu_count} graph {index}: "
            f"pruned={pruned_cost} unpruned={unpruned_cost}"
        )


@pytest.mark.parametrize("gpu_count", [1, 2, 3])
def test_tolerance_keeps_the_exact_cost_on_tie_heavy_graphs(gpu_count: int) -> None:
    rng = random.Random(9000 + gpu_count)
    for index in range(24):
        kwargs = _random_solver_kwargs(rng, gpu_worker_count=gpu_count)
        kwargs["epoch_penalty_fn"] = lambda epoch: 1.0
        kwargs["cpu_load_cost_weight"] = 0.0
        kwargs["gpu_cost_max_weight"] = 1.0
        kwargs["gpu_cost_sum_weight"] = 0.0
        pruned = DPSolver(**kwargs, enable_lower_bound_pruning=True)
        unpruned = DPSolver(**kwargs, enable_lower_bound_pruning=False)
        pruned_cost = pruned.solve()[0]
        unpruned_cost = unpruned.solve()[0]
        assert math.isclose(pruned_cost, unpruned_cost, rel_tol=1e-9, abs_tol=1e-9), (
            f"gpu_workers={gpu_count} graph {index}: "
            f"pruned={pruned_cost} unpruned={unpruned_cost}"
        )


@pytest.mark.parametrize(
    ("cache_multiplier", "cpu_load_cost_weight"),
    [
        (1.0, 0.25),
        (0.8, 1.0),
        (0.5, 2.0),
        (0.25, 0.5),
    ],
)
def test_192_node_wideshape_states_stay_small_on_one_gpu(
    cache_multiplier: float, cpu_load_cost_weight: float
) -> None:
    nodes, order, dependencies, plans, workers, options = _wide_graph(8)
    solver = DPSolver(
        graph=nodes,
        dependencies=dependencies,
        workers=workers,
        worker_ids=("gpu-0", "cpu-0"),
        plan_choices=plans,
        window_size=2,
        exec_cost_fn=lambda node, worker: (
            (0.5846 * 27.0 + 0.15) if node.engine == "vllm" else 0.0
        ),
        cache_multiplier_fn=lambda sigs, choice: cache_multiplier,
        model_init_cost_fn=lambda node, last: (
            135.0 if node.engine == "vllm" and last != node.op.model else 0.0
        ),
        llm_cache_bonus_fn=lambda node, last, parents: 1.0,
        node_ids=order,
        epoch_penalty_fn=lambda epoch: 1.0 + 0.1 * epoch,
        cpu_load_cost_weight=cpu_load_cost_weight,
        cpu_load_early_weight=2.2,
        node_worker_options=options,
        gpu_worker_ids=("gpu-0",),
        cpu_worker_ids=("cpu-0",),
        gpu_cost_max_weight=1.0,
        gpu_cost_sum_weight=0.0,
        gpu_batch_slack=0,
        cache_multiplier_floor=cache_multiplier,
        gpu_depth_cost_weight=1.075,
        debug_log=False,
        progress_enabled=False,
    )
    cost, schedule, _ = solver.solve()
    assert math.isfinite(cost)
    assert len(schedule) == len(order)
    assert solver._solve_calls < 1000
    assert len(solver._memo) < 1000


@pytest.mark.parametrize("gpu_count", [2, 3])
def test_192_node_shape_finishes_on_several_gpus(
    monkeypatch: pytest.MonkeyPatch, gpu_count: int
) -> None:
    graph, profiles, plans = _trialgpt_shape_graph(8)
    worker_names = [f"gpu-{i}" for i in range(gpu_count)] + ["cpu-0"]
    worker_profiles = {
        f"gpu-{i}": worker_profile(
            devices=(GpuDevice(),), task_types={"python", "data_retrieval"}
        )
        for i in range(gpu_count)
    }
    worker_profiles["cpu-0"] = worker_profile(task_types={"python", "data_retrieval"})
    lines: list[str] = []
    optimizer = HaloOptimizer()
    monkeypatch.setattr(
        optimizer.logger, "info", lambda msg, *args: lines.append(str(msg) % args)
    )
    schedule = optimizer.generate_schedule(
        graph=graph,
        worker_names=worker_names,
        worker_profiles=worker_profiles,
        data_profile_results=plans,
    )
    scheduled = [
        node_id
        for worker_nodes in schedule.worker_assignment.values()
        for node_id in worker_nodes
    ]
    assert len(scheduled) == 192
    assert set(scheduled) == set(graph.nodes)
    solved = [line for line in lines if "Halo DP solved:" in line]
    assert solved, lines
    states = int(solved[-1].split("states=")[1].split()[0])
    memo = int(solved[-1].split("memo=")[1].split()[0])
    assert states < 1000
    assert memo < 1000


@pytest.mark.parametrize("distinct_exec_costs", [False, True])
def test_worker_symmetry_keeps_interchangeable_workers_apart(
    distinct_exec_costs: bool,
) -> None:
    def llm(nid: str) -> ScheduleNode:
        return ScheduleNode(
            op=_op(nid, "vllm", "mA"),
            engine="vllm",
            db_queries=(),
        )

    kwargs = _random_solver_kwargs(random.Random(77), gpu_worker_count=2)
    graph = {"a": llm("a"), "b": llm("b"), "c": llm("c")}
    kwargs.update(
        graph=graph,
        dependencies={"a": (), "b": (), "c": ("a", "b")},
        node_ids=["a", "b", "c"],
        node_worker_options={
            "a": ("gpu-0", "gpu-1"),
            "b": ("gpu-0", "gpu-1"),
            "c": ("gpu-0",),
            "cpu-0": ("cpu-0",),
        },
        workers={
            "gpu-0": Worker(id="gpu-0", kind="gpu", device="cuda:0"),
            "gpu-1": Worker(id="gpu-1", kind="gpu", device="cuda:0"),
            "cpu-0": Worker(id="cpu-0", kind="cpu", device="cpu"),
        },
        exec_cost_fn=lambda node, worker: (
            10.0 if distinct_exec_costs and worker.id == "gpu-0" else 1.0
        ),
        model_init_cost_fn=lambda node, last: (0.0 if last == node.op.model else 10.0),
        llm_cache_bonus_fn=lambda node, last, parents: 1.0,
        epoch_penalty_fn=lambda epoch: 1.0,
        cpu_load_cost_weight=0.0,
        cpu_load_early_weight=0.0,
        gpu_cost_max_weight=0.0,
        gpu_cost_sum_weight=1.0,
        enable_lower_bound_pruning=False,
    )
    kwargs["enable_worker_symmetry"] = True
    symmetric = DPSolver(**kwargs).solve()[0]
    kwargs["enable_worker_symmetry"] = False
    exhaustive = DPSolver(**kwargs).solve()[0]
    assert math.isclose(symmetric, exhaustive, rel_tol=1e-9, abs_tol=1e-9)
