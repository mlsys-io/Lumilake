"""Keyed seeds bound at issue in the per-row RepeatOp controller."""

import asyncio
from typing import Any

import pytest

from lumilake_server.data_specs import (
    ColumnPlanEntry,
    PlanKind,
    PythonData,
    PythonMode,
)
from lumilake_server.parser import parse_yaml_payload
from lumilake_server.parser.constructs import ChatDoc
from lumilake_server.parser.keyed_seed import keyed_seed
from lumilake_server.runtime.row_repeat import RowRepeatController, RowRepeatError
from lumilake_server.runtime.row_repeat_plan import RowRepeatPlan
from lumilake_server.runtime.row_serve import _chat_body
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepMessage,
    StepOutcome,
    StepResult,
    StepUsage,
)
from lumilake_server.runtime.runtime_graph import RuntimeGraph, merge_runtime_graphs
from lumilake_server.runtime.runtime_ops import RuntimeOp


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def now(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class _Sink:
    def __init__(self) -> None:
        self.submitted: list[ChatStep | PythonStep] = []
        self.cancelled: list[StepKey] = []
        self._results: asyncio.Queue[StepResult] = asyncio.Queue()

    def submit(self, step: ChatStep | PythonStep) -> None:
        self.submitted.append(step)

    async def next_result(self) -> StepResult:
        return await self._results.get()

    def cancel(self, key: StepKey) -> None:
        self.cancelled.append(key)

    async def close(self) -> None:
        return None

    def pythons(self) -> list[PythonStep]:
        return [step for step in self.submitted if isinstance(step, PythonStep)]

    def chats(self) -> list[ChatStep]:
        return [step for step in self.submitted if isinstance(step, ChatStep)]

    def last_python(self, position: int, step_id: str) -> PythonStep:
        for step in reversed(self.pythons()):
            if step.key.position == position and step.key.step_id == step_id:
                return step
        raise AssertionError(f"no python step for {position} {step_id}")


def _decide_code() -> str:
    return (
        "def decide(row, seed):\n"
        "    user = dict(row[0])\n"
        "    user['seed'] = seed\n"
        "    user['accepted'] = True\n"
        "    return user\n"
    )


def _route_doc(seed: int = 20261104) -> dict[str, Any]:
    body = [
        {
            "id": "Route",
            "op": "RouterOp",
            "inputs": ["$in"],
            "path": "route",
            "default_branch": "no",
            "rules": [{"branch": "yes", "match": "equals", "value": "yes"}],
        },
        {
            "id": "Decide",
            "op": "LambdaOp",
            "inputs": ["Route.yes"],
            "mode": "row",
            "seed": {"key": {"node": "Route.yes", "path": "items.output.node_id"}},
            "fn_name": "decide",
            "code": _decide_code(),
        },
        {
            "id": "Finish",
            "op": "LambdaOp",
            "inputs": ["Decide", "Route.no"],
            "mode": "list",
            "fn_name": "finish",
            "code": (
                "def finish(items):\n"
                "    decided, other = items\n"
                "    rows = []\n"
                "    for row in decided:\n"
                "        rows.append(row)\n"
                "    for row in other:\n"
                "        merged = dict(row)\n"
                "        merged['accepted'] = True\n"
                "        rows.append(merged)\n"
                "    return rows\n"
            ),
        },
    ]
    return {
        "name": "rows",
        "seed": seed,
        "inputs": {"Rows": []},
        "ops": [
            {
                "id": "Create",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": "Finish",
                "body": body,
            }
        ],
        "outputs": [{"name": "rows", "ref": "Create"}],
    }


def _plan_for(doc: dict[str, Any]) -> RowRepeatPlan:
    graph = parse_yaml_payload(doc)["rows"]
    (plan,) = graph.row_repeats.values()
    return plan


def _chat_doc_of(plan: RowRepeatPlan, authored_id: str) -> ChatDoc:
    step = next(step for step in plan.steps if step.authored_id == authored_id)
    if not isinstance(step.op, ChatDoc):
        raise AssertionError(f"step {authored_id} is not a chat")
    return step.op


def _ok(
    controller: RowRepeatController,
    key: StepKey,
    value: list[Any],
    usage: StepUsage | None = None,
) -> list[int]:
    return controller.on_result(
        StepResult(key, StepOutcome.SUCCEEDED, value, usage, None)
    )


def test_seeded_route_reader_is_admitted_and_empty_branch_settles_without_issue() -> (
    None
):
    plan = _plan_for(_route_doc())
    ids = {step.authored_id: step.step_id for step in plan.steps}
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _Clock(), {})
    controller.admit([{"node_id": 172, "route": "yes"}])
    selectors = {
        step.key.step_id: step for step in sink.pythons() if step.key.position == 0
    }
    assert set(selectors) == {
        ids["Route.yes"],
        ids["Route.no"],
    }
    _ok(controller, selectors[ids["Route.yes"]].key, [])
    _ok(
        controller,
        selectors[ids["Route.no"]].key,
        [{"node_id": 172, "route": "no"}],
    )
    # The empty branch selects nobody: no seeded Python step and no credit.
    seeded = [step for step in sink.pythons() if step.key.step_id == ids["Decide"]]
    assert seeded == []
    finishes = [step for step in sink.pythons() if step.key.step_id == ids["Finish"]]
    assert len(finishes) == 1
    assert controller.outstanding_calls == 1
    _ok(controller, finishes[0].key, [{"node_id": 172, "accepted": True}])
    assert controller.output == [{"node_id": 172, "accepted": True}]


def test_seeded_route_reader_issues_one_attempt_with_derived_seed() -> None:
    plan = _plan_for(_route_doc())
    ids = {step.authored_id: step.step_id for step in plan.steps}
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _Clock(), {})
    controller.admit([{"node_id": 172, "route": "yes"}])
    selectors = {
        step.key.step_id: step for step in sink.pythons() if step.key.position == 0
    }
    _ok(
        controller,
        selectors[ids["Route.yes"]].key,
        [{"node_id": 172, "route": "yes"}],
    )
    _ok(controller, selectors[ids["Route.no"]].key, [])
    seeded = [step for step in sink.pythons() if step.key.step_id == ids["Decide"]]
    assert len(seeded) == 1
    assert seeded[0].seed == 1029829618
    assert seeded[0].key.step_id == ids["Decide"]
    seeded_row = {"node_id": 172, "accepted": True, "seed": seeded[0].seed}
    _ok(controller, seeded[0].key, [seeded_row])
    finishes = [step for step in sink.pythons() if step.key.step_id == ids["Finish"]]
    assert len(finishes) == 1
    _ok(controller, finishes[0].key, [seeded_row])
    assert controller.output == [seeded_row]


def test_seeded_route_reader_fails_on_a_changed_route_key() -> None:
    plan = _plan_for(_route_doc())
    ids = {step.authored_id: step.step_id for step in plan.steps}
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _Clock(), {})
    controller.admit([{"node_id": 172, "route": "yes"}])
    selectors = {
        step.key.step_id: step for step in sink.pythons() if step.key.position == 0
    }
    _ok(
        controller,
        selectors[ids["Route.yes"]].key,
        [{"node_id": 999, "route": "yes"}],
    )
    with pytest.raises(RowRepeatError, match="does not match the admission key"):
        _ok(controller, selectors[ids["Route.no"]].key, [])
    assert controller.failed
    seeded = [step for step in sink.pythons() if step.key.step_id == ids["Decide"]]
    assert seeded == []


def test_ordinary_row_reader_on_a_branch_is_still_refused() -> None:
    doc = _route_doc()
    body = doc["ops"][0]["body"]
    decide = body[1]
    decide.pop("seed")
    decide["code"] = "def decide(row):\n    return row\n"
    with pytest.raises(RowRepeatError, match="router branch reader must be"):
        RowRepeatController(_plan_for(doc), _Sink(), _Clock(), {})


def _keyed_chat_doc(
    config: dict[str, Any] | None = None, **extra: Any
) -> dict[str, Any]:
    chat: dict[str, Any] = {
        "id": "Say",
        "op": "LLMChatOp",
        "inputs": ["$in"],
        "messages": [{"role": "user", "content": "{p}"}],
        "rowwise_template": "P:{p}",
        "rowwise_columns": [{"label": "p", "node": "$in", "path": "items.output.text"}],
        "rowwise_seed": {"key": {"node": "$in", "path": "items.output.node_id"}},
        "config": config or {"model": "m"},
    }
    chat.update(extra)
    return {
        "name": "rows",
        "seed": 11,
        "inputs": {"Rows": []},
        "ops": [
            {
                "id": "Create",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": "Step",
                "body": [
                    chat,
                    {
                        "id": "Step",
                        "op": "LambdaOp",
                        "inputs": ["$in", "Say"],
                        "mode": "list",
                        "fn_name": "finish",
                        "code": (
                            "def finish(items):\n"
                            "    row = dict(items[0][0])\n"
                            "    row['accepted'] = True\n"
                            "    return [row]\n"
                        ),
                    },
                ],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Create"}],
    }


@pytest.mark.parametrize(
    "extras",
    [
        {"n": 2},
        {"num_beams": 2},
        {"use_beam_search": True},
    ],
)
def test_keyed_chat_refuses_multi_sample_and_beam_extras(
    extras: dict[str, Any],
) -> None:
    doc = _keyed_chat_doc(config={"model": "m", "extra_sampling_params": extras})
    with pytest.raises(ValueError):
        parse_yaml_payload(doc)


@pytest.mark.parametrize(
    ("extras", "message"),
    [
        ({"n": 2}, "needs n 1"),
        ({"num_beams": 2}, "num_beams"),
        ({"use_beam_search": True}, "beam search"),
    ],
)
def test_controller_refuses_a_restored_keyed_chat_with_effective_sampling(
    extras: dict[str, Any], message: str
) -> None:
    plan = _plan_for(_keyed_chat_doc())
    step = next(step for step in plan.steps if step.authored_id == "Say")
    chat = _chat_doc_of(plan, "Say")
    config = chat.config.model_copy(update={"extra_sampling_params": dict(extras)})
    broken = plan.model_copy(
        update={
            "steps": tuple(
                (
                    step.model_copy(
                        update={"op": chat.model_copy(update={"config": config})}
                    )
                    if item.step_id == step.step_id
                    else item
                )
                for item in plan.steps
            )
        }
    )
    with pytest.raises(RowRepeatError, match=message):
        RowRepeatController(broken, _Sink(), _Clock(), {})


def test_keyed_chat_with_one_sample_sends_seed_zero_in_request_body() -> None:
    plan = _plan_for(_keyed_chat_doc(config={"model": "m", "n": 1}))
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _Clock(), {})
    controller.admit([{"node_id": 0, "text": "hi"}])
    chat = sink.chats()
    assert len(chat) == 1
    assert chat[0].seed == keyed_seed(11, chat[0].key.step_id, 1, [0, 1])
    body = _chat_body(
        _chat_doc_of(plan, "Say").config,
        (StepMessage(role="user", content="P:hi"),),
        chat[0].seed,
    )
    assert body["seed"] == chat[0].seed
    assert "n" not in body or body["n"] == 1


def _chain_doc(chat: bool) -> dict[str, Any]:
    reader: dict[str, Any] = (
        {
            "id": "Decide",
            "op": "LambdaOp",
            "inputs": ["Prep"],
            "mode": "row",
            "seed": {"key": {"node": "Prep", "path": "items.output.node_id"}},
            "fn_name": "decide",
            "code": _decide_code(),
        }
        if not chat
        else {
            "id": "Say",
            "op": "LLMChatOp",
            "inputs": ["Prep"],
            "messages": [{"role": "user", "content": "{p}"}],
            "rowwise_template": "P:{p}",
            "rowwise_columns": [
                {"label": "p", "node": "Prep", "path": "items.output.text"}
            ],
            "rowwise_seed": {"key": {"node": "Prep", "path": "items.output.node_id"}},
            "config": {"model": "m"},
        }
    )
    return {
        "name": "rows",
        "seed": 20261104,
        "inputs": {"Rows": []},
        "ops": [
            {
                "id": "Create",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": reader["id"],
                "body": [
                    {
                        "id": "Prep",
                        "op": "LambdaOp",
                        "inputs": ["$in"],
                        "mode": "list",
                        "fn_name": "prep",
                        "code": (
                            "def prep(items):\n"
                            "    row = dict(items[0][0])\n"
                            "    row['text'] = 't'\n"
                            "    return [row]\n"
                        ),
                    },
                    reader,
                ],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Create"}],
    }


@pytest.mark.parametrize("chat", [False, True])
def test_restored_keyed_reader_refuses_a_carry_port_substitute(chat: bool) -> None:
    plan = _plan_for(_chain_doc(chat))
    reader = next(step for step in plan.steps if step.authored_id in {"Decide", "Say"})
    broken_slot = reader.inputs[0].model_copy(update={"name": "carry"})
    broken = plan.model_copy(
        update={
            "steps": tuple(
                (
                    step.model_copy(update={"inputs": (broken_slot,)})
                    if step.step_id == reader.step_id
                    else step
                )
                for step in plan.steps
            )
        }
    )
    with pytest.raises(ValueError, match="slot reads port 'carry'"):
        RowRepeatPlan.model_validate(broken.model_dump())


def test_restored_keyed_reader_refuses_a_swapped_prior_source() -> None:
    doc = _chain_doc(False)
    body = doc["ops"][0]["body"]
    body.insert(
        1,
        {
            "id": "Other",
            "op": "LambdaOp",
            "inputs": ["$in"],
            "mode": "list",
            "fn_name": "other",
            "code": "def other(items):\n    return items[0]\n",
        },
    )
    # Other must reach the output; route it through Prep so Decide stays keyed.
    prepared = body[0]
    prepared["inputs"] = ["$in", "Other"]
    prepared["code"] = (
        "def prep(items):\n"
        "    row = dict(items[1][0])\n"
        "    row['text'] = 't'\n"
        "    return [row]\n"
    )
    plan = _plan_for(doc)
    ids = {step.authored_id: step.step_id for step in plan.steps}
    reader = next(step for step in plan.steps if step.authored_id == "Decide")
    assert reader.inputs[0].name == ids["Prep"]
    swapped = plan.model_copy(
        update={
            "steps": tuple(
                (
                    step.model_copy(
                        update={
                            "inputs": (
                                step.inputs[0].model_copy(
                                    update={"name": ids["Other"]}
                                ),
                            ),
                            "dependencies": (ids["Other"],),
                        }
                    )
                    if step.step_id == reader.step_id
                    else step
                )
                for step in plan.steps
            )
        }
    )
    with pytest.raises(ValueError, match="slot reads port"):
        RowRepeatPlan.model_validate(swapped.model_dump())


def test_restored_keyed_reader_refuses_a_missing_dependency() -> None:
    plan = _plan_for(_chain_doc(False))
    reader = next(step for step in plan.steps if step.authored_id == "Decide")
    missing = plan.model_copy(
        update={
            "steps": tuple(
                (
                    step.model_copy(update={"dependencies": ()})
                    if step.step_id == reader.step_id
                    else step
                )
                for step in plan.steps
            )
        }
    )
    with pytest.raises(ValueError, match="without a dependency"):
        RowRepeatPlan.model_validate(missing.model_dump())


def test_keyed_plan_survives_prefix_merge_and_restore() -> None:
    plan = _plan_for(_chain_doc(False))

    def node(node_id: str, deps: tuple[str, ...] = ()) -> RuntimeOp:
        return RuntimeOp(
            node_id=node_id,
            task_type="python",
            backend="python",
            model="",
            data_spec=PythonData(
                mode=PythonMode.LIST,
                fn_name="g",
                code="def g(items):\n    return items",
                plan=[ColumnPlanEntry(kind=PlanKind.LITERAL, values=[1])],
            ),
            dependencies=deps,
        )

    node_map = {
        plan.input_id: node(plan.input_id),
        plan.gather_id: node(plan.gather_id, (plan.input_id,)),
    }
    graph = RuntimeGraph(
        nodes=node_map,
        node_order=list(node_map),
        output_node_map={plan.gather_id: "rows"},
        row_repeats={plan.plan_id: plan},
    )
    prefixed = graph.with_node_prefix("grp")
    restored = RuntimeGraph.model_validate(prefixed.serialize())
    prefixed_plan = restored.row_repeats[plan.plan_id]
    assert prefixed_plan.job_seed == plan.job_seed
    assert [step.step_id for step in prefixed_plan.steps] == [
        step.step_id for step in plan.steps
    ]
    merged, _ = merge_runtime_graphs({"g1": prefixed})
    merged_plan = next(iter(merged.row_repeats.values()))
    assert merged_plan.job_seed == plan.job_seed
    assert (
        RowRepeatPlan.model_validate(merged_plan.model_dump()).job_seed == plan.job_seed
    )


def _creation_doc(seed: int | None = 20261104) -> dict[str, Any]:
    """Workflow ``rows``, repeat ``Create``, body step ``Decide``."""
    doc = _chain_doc(False)
    if seed is None:
        doc.pop("seed")
    else:
        doc["seed"] = seed
    return doc


def _creation_plan(seed: int | None = 20261104) -> RowRepeatPlan:
    return _plan_for(_creation_doc(seed))


def _drive_one(
    plan: RowRepeatPlan, rows: list[Any], *, active: int | None = None
) -> dict[int, int]:
    if active is not None:
        plan = plan.model_copy(update={"active_attempts": active})
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _Clock(), {})
    controller.admit(rows)
    seen: set[StepKey] = set()
    for _ in range(200):
        if controller.completed:
            break
        pending = [step for step in sink.pythons() if step.key not in seen]
        if not pending:
            raise AssertionError("controller waiting with no pending step")
        step = pending[0]
        seen.add(step.key)
        cell = step.inputs[0][0]
        if not isinstance(cell, dict):
            raise AssertionError("carry cell is not a row object")
        row: dict[str, Any] = dict(cell)
        row["text"] = "t"
        if step.seed is not None:
            row["seed"] = step.seed
            row["accepted"] = True
        _ok(controller, step.key, [row])
    assert controller.completed, controller.committed
    return {
        step.key.position: step.seed for step in sink.pythons() if step.seed is not None
    }


def test_creation_private_id_and_seed_vectors() -> None:
    plan = _creation_plan()
    ids = {step.authored_id: step.step_id for step in plan.steps}
    assert ids["Decide"] == "rowstep_repeat_rows_Create_6872_Decide_4021"
    assert plan.job_seed == 20261104
    # Admission 1, iteration 1, integer key 172.
    assert _drive_one(plan, [{"node_id": 172}]) == {0: 1029829618}
    # String key "172" on the first invocation.
    assert _drive_one(plan, [{"node_id": "172"}]) == {0: 443562276}
    # Key zero.
    zero = _drive_one(plan, [{"node_id": 0}])
    assert zero == {0: keyed_seed(20261104, ids["Decide"], 1, [0, 1])}


def test_creation_admission_and_iteration_counters_are_distinct() -> None:
    plan = _creation_plan()
    ids = {step.authored_id: step.step_id for step in plan.steps}
    # Admission 1 draws iteration 1's seed; its Prep settles, Decide issues and
    # reports no stop, so iteration 2 issues a new seed. The second admission
    # after an expiry restarts iteration at 1 with the next admission ordinal.
    clock = _Clock()
    sink = _Sink()
    controller = RowRepeatController(plan, sink, clock, {})
    controller.admit([{"node_id": 172}])
    first_prep = sink.last_python(0, ids["Prep"])
    _ok(controller, first_prep.key, [{"node_id": 172, "text": "t", "accepted": False}])
    first_decide = sink.last_python(0, ids["Decide"])
    assert first_decide.key.attempt == 0 and first_decide.key.iteration == 0
    assert first_decide.seed == 1029829618
    _ok(
        controller, first_decide.key, [{"node_id": 172, "text": "t", "accepted": False}]
    )
    second_prep = [
        step
        for step in sink.pythons()
        if step.key.step_id == ids["Prep"] and step.key.iteration == 1
    ]
    assert len(second_prep) == 1
    _ok(
        controller,
        second_prep[0].key,
        [{"node_id": 172, "text": "t", "accepted": False}],
    )
    second_decide = [
        step
        for step in sink.pythons()
        if step.key.step_id == ids["Decide"] and step.key.iteration == 1
    ]
    assert len(second_decide) == 1
    assert second_decide[0].key.attempt == 0
    assert second_decide[0].seed == 1392010770
    # Expire the attempt at its 40 s deadline: the next admission resets the
    # iteration to 1 and advances the admission ordinal to 2.
    clock.advance(40.0)
    admitted = controller.expire_due()
    assert admitted == [0]
    fresh_prep = [
        step
        for step in sink.pythons()
        if step.key.step_id == ids["Prep"] and step.key.attempt == 1
    ]
    assert len(fresh_prep) == 1
    _ok(
        controller,
        fresh_prep[0].key,
        [{"node_id": 172, "text": "t", "accepted": False}],
    )
    fresh_decide = [
        step
        for step in sink.pythons()
        if step.key.step_id == ids["Decide"] and step.key.attempt == 1
    ]
    assert len(fresh_decide) == 1
    assert fresh_decide[0].key.iteration == 0
    assert fresh_decide[0].seed == 77514615


def test_creation_seed_is_stable_across_restore_prefix_merge_and_concurrency() -> None:
    plan = _creation_plan()
    ids = {step.authored_id: step.step_id for step in plan.steps}

    def node(node_id: str, deps: tuple[str, ...] = ()) -> RuntimeOp:
        return RuntimeOp(
            node_id=node_id,
            task_type="python",
            backend="python",
            model="",
            data_spec=PythonData(
                mode=PythonMode.LIST,
                fn_name="g",
                code="def g(items):\n    return items",
                plan=[ColumnPlanEntry(kind=PlanKind.LITERAL, values=[1])],
            ),
            dependencies=deps,
        )

    node_map = {
        plan.input_id: node(plan.input_id),
        plan.gather_id: node(plan.gather_id, (plan.input_id,)),
    }
    graph = RuntimeGraph(
        nodes=node_map,
        node_order=list(node_map),
        output_node_map={plan.gather_id: "rows"},
        row_repeats={plan.plan_id: plan},
    )
    restored = RowRepeatPlan.model_validate_json(plan.model_dump_json())
    prefixed = graph.with_node_prefix("grp").row_repeats[plan.plan_id]
    merged, _ = merge_runtime_graphs({"g1": graph})
    merged_plan = next(iter(merged.row_repeats.values()))
    expected = keyed_seed(20261104, ids["Decide"], 1, [172, 1])
    assert expected == 1029829618
    for candidate in (restored, prefixed, merged_plan):
        assert _drive_one(candidate, [{"node_id": 172}]) == {0: expected}
    # Reordered inputs and different concurrency give the same seed per key.
    both = _drive_one(plan, [{"node_id": 172}, {"node_id": 5}])
    flipped = _drive_one(plan, [{"node_id": 5}, {"node_id": 172}])
    assert both[0] == flipped[1]
    assert both[1] == flipped[0]
    for active in (1, 2, 64):
        assert _drive_one(plan, [{"node_id": 172}], active=active) == {0: expected}


def _expiry_doc() -> dict[str, Any]:
    return {
        "name": "rows",
        "seed": 20261104,
        "inputs": {"Rows": []},
        "ops": [
            {
                "id": "Create",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 40],
                "output": "Decide",
                "body": [
                    {
                        "id": "Decide",
                        "op": "LambdaOp",
                        "inputs": ["$in"],
                        "mode": "row",
                        "seed": {
                            "key": {"node": "$in", "path": "items.output.node_id"}
                        },
                        "fn_name": "eligibility",
                        "code": (
                            "def eligibility(row, seed):\n"
                            "    import random\n"
                            "    user = dict(row[0])\n"
                            "    if 'eligible' in user:\n"
                            "        return user\n"
                            "    user['seed'] = seed\n"
                            "    draw = random.Random(seed).random()\n"
                            "    user['eligible'] = draw > 0.9\n"
                            "    user['accepted'] = True\n"
                            "    return user\n"
                        ),
                    },
                ],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Create"}],
    }


def _run_python_step(op: Any, step: PythonStep) -> list[Any]:
    namespace: dict[str, Any] = {}
    exec(compile(op.code, step.key.step_id, "exec"), namespace)
    fn = namespace[op.fn_name]
    if op.mode is PythonMode.ROW:
        if step.seed is None:
            raise AssertionError("a seeded row step must carry its seed")
        return [fn((cell,), step.seed) for cell in step.inputs[0]]
    result: Any = fn(tuple(step.inputs))
    if not isinstance(result, list):
        raise AssertionError("a list step must return a list")
    return result


def test_real_expiry_readmits_at_tail_and_late_results_do_not_redraw() -> None:
    plan = _plan_for(_expiry_doc())
    plan = plan.model_copy(update={"active_attempts": 1, "outstanding_cap": 4})
    ops = {step.step_id: step.op for step in plan.steps}
    ids = {step.authored_id: step.step_id for step in plan.steps}
    assert ids["Decide"] == "rowstep_repeat_rows_Create_6872_Decide_4021"
    clock = _Clock()
    sink = _Sink()
    controller = RowRepeatController(plan, sink, clock, {})
    controller.admit(
        [
            {"node_id": 172, "message_list": []},
            {"node_id": 5, "message_list": []},
        ]
    )
    first = sink.last_python(0, ids["Decide"])
    assert first.seed == 1029829618
    assert first.key.attempt == 0 and first.key.iteration == 0
    # Expire at the first 40 s deadline; the position re-enters at the tail.
    clock.advance(40.0)
    assert controller.expire_due() == [1]
    row1 = sink.last_python(1, ids["Decide"])
    assert row1.seed == keyed_seed(20261104, ids["Decide"], 1, [5, 1])
    assert row1.key.attempt == 0
    # Expire position 1 at its deadline; position 0 returns as admission 2.
    clock.advance(40.0)
    assert controller.expire_due() == [0]
    second = sink.last_python(0, ids["Decide"])
    assert second.key.attempt == 1
    assert second.key.iteration == 0
    assert second.seed == 77514615
    assert second.seed != first.seed
    # Settle the expired attempt 0 call late, once: charged, no commit, no draw.
    draws = len(sink.pythons())
    _ok(
        controller,
        first.key,
        [{"node_id": 172, "accepted": True}],
        StepUsage(prompt_tokens=7, completion_tokens=3),
    )
    assert controller.usage.prompt_tokens == 7
    assert controller.usage.completion_tokens == 3
    assert controller.charged_calls == 1
    assert all(row is None for row in controller.committed)
    assert len(sink.pythons()) == draws
    assert controller.failed is False
    # Complete admission 2 (position 0) for real.
    _ok(controller, second.key, _run_python_step(ops[ids["Decide"]], second))
    assert controller.committed[0] is not None
    assert controller.completed is False
    # Position 1 was expired and comes back as admission 2.
    third = sink.last_python(1, ids["Decide"])
    assert third.key.attempt == 1
    assert third.seed == keyed_seed(20261104, ids["Decide"], 1, [5, 2])
    # Settle expired position 1 attempt 0 late: still no commit and no draw.
    _ok(
        controller,
        row1.key,
        [{"node_id": 5, "accepted": True}],
        StepUsage(prompt_tokens=1, completion_tokens=1),
    )
    assert controller.committed[1] is None
    assert len(sink.pythons()) == draws + 1
    _ok(controller, third.key, _run_python_step(ops[ids["Decide"]], third))
    assert controller.completed is True
    output = controller.output
    assert output is not None
    assert [row["node_id"] for row in output] == [172, 5]
    assert output[0]["seed"] == 77514615
    assert output[1]["seed"] == keyed_seed(20261104, ids["Decide"], 1, [5, 2])
    # Two expired calls settled late with usage; both were charged once.
    assert controller.charged_calls == 2
    assert controller.usage.prompt_tokens == 8
    assert controller.usage.completion_tokens == 4
    assert len(sink.pythons()) == 4


def test_a_duplicate_late_result_fails_closed_without_a_new_draw() -> None:
    plan = _plan_for(_expiry_doc()).model_copy(
        update={"active_attempts": 1, "outstanding_cap": 4}
    )
    ids = {step.authored_id: step.step_id for step in plan.steps}
    clock = _Clock()
    sink = _Sink()
    controller = RowRepeatController(plan, sink, clock, {})
    controller.admit([{"node_id": 172, "message_list": []}])
    first = sink.last_python(0, ids["Decide"])
    clock.advance(40.0)
    assert controller.expire_due() == [0]
    _ok(controller, first.key, [{"node_id": 172, "accepted": True}])
    draws = len(sink.pythons())
    with pytest.raises(RowRepeatError, match="duplicate result"):
        _ok(controller, first.key, [{"node_id": 172, "accepted": True}])
    assert controller.failed is True
    assert len(sink.pythons()) == draws
    assert controller.committed == [None]


def test_keyed_chat_refuses_multiple_rows_from_its_source() -> None:
    doc = _keyed_chat_doc()
    doc["ops"][0]["body"].insert(
        0,
        {
            "id": "Two",
            "op": "LambdaOp",
            "inputs": ["$in"],
            "mode": "list",
            "fn_name": "two",
            "code": (
                "def two(items):\n"
                "    row = dict(items[0][0])\n"
                "    return [row, dict(row)]\n"
            ),
        },
    )
    chat = doc["ops"][0]["body"][1]
    chat["inputs"] = ["Two"]
    chat["rowwise_columns"] = [
        {"label": "p", "node": "Two", "path": "items.output.text"}
    ]
    chat["rowwise_seed"] = {"key": {"node": "Two", "path": "items.output.node_id"}}
    step = doc["ops"][0]["body"][2]
    step["inputs"] = ["$in", "Say"]
    plan = _plan_for(doc)
    ids = {s.authored_id: s.step_id for s in plan.steps}
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _Clock(), {})
    controller.admit([{"node_id": 172, "text": "hi"}])
    two = next(s for s in sink.pythons() if s.key.step_id == ids["Two"])
    with pytest.raises(RowRepeatError, match="keyed chat needs one row, got 2"):
        _ok(
            controller,
            two.key,
            [
                {"node_id": 172, "text": "hi"},
                {"node_id": "173", "text": "hi"},
            ],
        )
    assert controller.failed
    assert sink.chats() == []


def test_seeded_python_refuses_multiple_cells_from_its_source() -> None:
    body = [
        {
            "id": "Two",
            "op": "LambdaOp",
            "inputs": ["$in"],
            "mode": "list",
            "fn_name": "two",
            "code": (
                "def two(items):\n"
                "    row = dict(items[0][0])\n"
                "    return [row, dict(row)]\n"
            ),
        },
        {
            "id": "Decide",
            "op": "LambdaOp",
            "inputs": ["Two"],
            "mode": "row",
            "seed": {"key": {"node": "Two", "path": "items.output.node_id"}},
            "fn_name": "decide",
            "code": _decide_code(),
        },
    ]
    doc = {
        "name": "rows",
        "seed": 20261104,
        "inputs": {"Rows": []},
        "ops": [
            {
                "id": "Create",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": "Decide",
                "body": body,
            }
        ],
        "outputs": [{"name": "rows", "ref": "Create"}],
    }
    plan = _plan_for(doc)
    ids = {s.authored_id: s.step_id for s in plan.steps}
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _Clock(), {})
    controller.admit([{"node_id": 172}])
    two = next(s for s in sink.pythons() if s.key.step_id == ids["Two"])
    with pytest.raises(RowRepeatError, match="keyed seed needs one row, got 2"):
        _ok(
            controller,
            two.key,
            [{"node_id": 172}, {"node_id": 172}],
        )
    assert controller.failed
    assert [s for s in sink.pythons() if s.key.step_id == ids["Decide"]] == []


def test_rejection_without_expiry_keeps_one_eligibility_draw() -> None:
    doc = _expiry_doc()
    decide = doc["ops"][0]["body"][0]
    decide["code"] = (
        "def eligibility(row, seed):\n"
        "    import random\n"
        "    user = dict(row[0])\n"
        "    if 'eligible' in user:\n"
        "        user['accepted'] = True\n"
        "        return user\n"
        "    user['seed'] = seed\n"
        "    user['draws'] = 1\n"
        "    user['eligible'] = random.Random(seed).random() > 0.9\n"
        "    user['accepted'] = False\n"
        "    return user\n"
    )
    plan = _plan_for(doc)
    ops = {step.step_id: step.op for step in plan.steps}
    ids = {step.authored_id: step.step_id for step in plan.steps}
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _Clock(), {})
    controller.admit([{"node_id": 172}])
    first = sink.last_python(0, ids["Decide"])
    assert first.key.attempt == 0 and first.key.iteration == 0
    assert first.seed == 1029829618
    rejected = _run_python_step(ops[ids["Decide"]], first)[0]
    assert rejected["accepted"] is False
    assert rejected["draws"] == 1
    _ok(controller, first.key, [rejected])
    assert controller.committed == [None]
    # The same admission continues on its next logical iteration with that
    # iteration's seed; the carried marker keeps the eligibility draw at one.
    second = sink.last_python(0, ids["Decide"])
    assert second.key.attempt == 0 and second.key.iteration == 1
    assert second.key != first.key
    assert second.seed == 1392010770
    assert second.seed != first.seed
    assert len(sink.pythons()) == 2
    _ok(controller, second.key, _run_python_step(ops[ids["Decide"]], second))
    assert controller.completed is True
    output = controller.output
    assert output is not None and len(output) == 1
    first_row = output[0]
    assert isinstance(first_row, dict)
    assert first_row["draws"] == 1
    assert first_row["seed"] == 1029829618
    assert first_row["accepted"] is True


def test_one_row_expiring_twice_draws_three_times_and_no_fourth() -> None:
    plan = _plan_for(_expiry_doc())
    ops = {step.step_id: step.op for step in plan.steps}
    ids = {step.authored_id: step.step_id for step in plan.steps}
    clock = _Clock()
    sink = _Sink()
    controller = RowRepeatController(plan, sink, clock, {})
    controller.admit([{"node_id": 172}])
    first = sink.last_python(0, ids["Decide"])
    assert first.key.attempt == 0 and first.seed == 1029829618
    clock.advance(40.0)
    assert controller.expire_due() == [0]
    second = sink.last_python(0, ids["Decide"])
    assert second.key.attempt == 1 and second.key.iteration == 0
    assert second.seed == 77514615
    clock.advance(40.0)
    assert controller.expire_due() == [0]
    third = sink.last_python(0, ids["Decide"])
    assert third.key.attempt == 2 and third.key.iteration == 0
    assert third.seed == keyed_seed(20261104, ids["Decide"], 1, [172, 3])
    assert len(sink.pythons()) == 3
    # Both expired calls settle late once: charged, no commit, no new draw.
    _ok(
        controller,
        first.key,
        [{"node_id": 172, "accepted": True}],
        StepUsage(prompt_tokens=5, completion_tokens=2),
    )
    _ok(
        controller,
        second.key,
        [{"node_id": 172, "accepted": True}],
        StepUsage(prompt_tokens=3, completion_tokens=1),
    )
    assert controller.committed == [None]
    assert controller.charged_calls == 2
    assert controller.usage.prompt_tokens == 8
    assert controller.usage.completion_tokens == 3
    assert len(sink.pythons()) == 3
    _ok(controller, third.key, _run_python_step(ops[ids["Decide"]], third))
    assert controller.completed is True
    output = controller.output
    assert output is not None and len(output) == 1
    last_row = output[0]
    assert isinstance(last_row, dict)
    assert last_row["seed"] == third.seed
    assert len(sink.pythons()) == 3


def _chat_chain_doc() -> dict[str, Any]:
    doc = _keyed_chat_doc()
    body = doc["ops"][0]["body"]
    prep = {
        "id": "Prep",
        "op": "LambdaOp",
        "inputs": ["$in"],
        "mode": "list",
        "fn_name": "prep",
        "code": (
            "def prep(items):\n"
            "    row = dict(items[0][0])\n"
            "    row['text'] = 't'\n"
            "    return [row]\n"
        ),
    }
    chat = body[0]
    chat["inputs"] = ["Prep"]
    chat["rowwise_columns"] = [
        {"label": "p", "node": "Prep", "path": "items.output.text"}
    ]
    chat["rowwise_seed"] = {"key": {"node": "Prep", "path": "items.output.node_id"}}
    step = body[1]
    step["inputs"] = ["$in", "Say"]
    body.insert(0, prep)
    return doc


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"node_id": 999, "text": "t"}, "does not match the admission key"),
        ({"node_id": None, "text": "t"}, "null key"),
        ({"text": "t"}, "has no key"),
    ],
)
@pytest.mark.parametrize("chat", [False, True])
def test_keyed_reader_refuses_a_changed_null_or_missing_source_key(
    chat: bool, row: dict[str, Any], message: str
) -> None:
    plan = _plan_for(_chat_chain_doc() if chat else _chain_doc(False))
    ids = {step.authored_id: step.step_id for step in plan.steps}
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _Clock(), {})
    controller.admit([{"node_id": 172}])
    prep = sink.last_python(0, ids["Prep"])
    with pytest.raises(RowRepeatError, match=message):
        _ok(controller, prep.key, [row])
    assert controller.failed
    assert sink.chats() == []
    assert [step for step in sink.pythons() if step.seed is not None] == []


def test_keyed_chat_refuses_a_seed_beside_rowwise_messages() -> None:
    doc = _keyed_chat_doc()
    chat = doc["ops"][0]["body"][0]
    chat.pop("rowwise_template")
    chat.pop("rowwise_columns")
    chat["rowwise_messages"] = {"node": "$in", "path": "items.output.messages"}
    with pytest.raises(ValueError, match="rowwise_template"):
        parse_yaml_payload(doc)


def test_keyed_step_refuses_shared_pairing_at_planning() -> None:
    doc = _keyed_chat_doc()
    doc["ops"][0]["body"][0]["rowwise_seed"]["pairing"] = "shared"
    with pytest.raises(ValueError, match="pair uniquely per row"):
        parse_yaml_payload(doc)


def test_keyed_step_refuses_another_node_as_its_key_source() -> None:
    doc = _creation_doc()
    decide = doc["ops"][0]["body"][-1]
    decide["seed"] = {"key": {"node": "$in", "path": "items.output.node_id"}}
    with pytest.raises(ValueError, match="which is not listed"):
        parse_yaml_payload(doc)


def test_keyed_step_refuses_an_invariant_as_its_key_source() -> None:
    doc = _creation_doc()
    body = doc["ops"][0]["body"]
    body.insert(
        0,
        {
            "id": "Topics",
            "op": "LambdaOp",
            "inputs": ["$in"],
            "mode": "list",
            "fn_name": "topic",
            "code": "def topic(items):\n    return items[0]\n",
        },
    )
    decide = body[-1]
    decide["inputs"] = ["Prep", "Topics"]
    decide["seed"] = {"key": {"node": "Topics", "path": "items.output.node_id"}}
    with pytest.raises(ValueError, match="exactly one row input, got 2"):
        parse_yaml_payload(doc)


@pytest.mark.parametrize(
    ("key", "admission", "iteration", "expected"),
    [
        (172, 0, 0, 1029829618),
        ("172", 0, 0, 443562276),
        (172, 0, 1, 1392010770),
        (172, 1, 0, 77514615),
    ],
)
def test_controller_draws_each_spec_vector_from_its_counters(
    key: Any, admission: int, iteration: int, expected: int
) -> None:
    plan = _creation_plan()
    ids = {step.authored_id: step.step_id for step in plan.steps}
    assert ids["Decide"] == "rowstep_repeat_rows_Create_6872_Decide_4021"
    clock = _Clock()
    sink = _Sink()
    controller = RowRepeatController(plan, sink, clock, {})
    settled: set[StepKey] = set()

    def settle_lists() -> None:
        for step in sink.pythons():
            if step.seed is None and step.key not in settled:
                settled.add(step.key)
                _ok(controller, step.key, [{"node_id": key, "text": "t"}])

    def decide_at(attempt: int, round_index: int) -> PythonStep:
        settle_lists()
        step = sink.last_python(0, ids["Decide"])
        assert step.key.attempt == attempt and step.key.iteration == round_index
        return step

    controller.admit([{"node_id": key}])
    first = decide_at(0, 0)
    if iteration == 1:
        assert first.seed == 1029829618
        settled.add(first.key)
        _ok(
            controller,
            first.key,
            [{"node_id": key, "text": "t", "accepted": False}],
        )
        last = decide_at(0, 1)
        assert last.seed == expected
        settled.add(last.key)
        _ok(controller, last.key, [{"node_id": key, "text": "t", "accepted": True}])
        assert controller.completed is True
        return
    if admission == 0:
        assert first.seed == expected
        settled.add(first.key)
        _ok(controller, first.key, [{"node_id": key, "text": "t", "accepted": True}])
        assert controller.completed is True
        return
    assert first.seed == 1029829618
    clock.advance(40.0)
    assert controller.expire_due() == [0]
    second = decide_at(1, 0)
    assert second.key != first.key
    assert second.seed == expected
    assert len([item for item in sink.pythons() if item.seed is not None]) == 2
