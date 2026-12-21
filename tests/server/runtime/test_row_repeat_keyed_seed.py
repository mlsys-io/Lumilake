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
    config = step.op.config.model_copy(update={"extra_sampling_params": dict(extras)})
    broken = plan.model_copy(
        update={
            "steps": tuple(
                (
                    step.model_copy(
                        update={"op": step.op.model_copy(update={"config": config})}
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
    step = next(step for step in plan.steps if step.authored_id == "Say")
    body = _chat_body(
        step.op.config,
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
