"""Routes and the lowered singleton join inside one row body."""

import asyncio
import json
import re
from typing import Any

import pytest

from lumilake_server.parser.constructs import LambdaDoc, RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime.join_step import SINGLETON_JOIN_FN, join_singleton_code
from lumilake_server.runtime.row_repeat import RowRepeatController, RowRepeatError
from lumilake_server.runtime.row_repeat_plan import (
    RowRepeatPlan,
    plan_from_repeat,
)
from lumilake_server.runtime.row_steps import (
    ChatStep,
    PythonStep,
    StepKey,
    StepOutcome,
    StepResult,
    StepUsage,
)


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.value = start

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

    def chats(self) -> list[ChatStep]:
        return [step for step in self.submitted if isinstance(step, ChatStep)]

    def python_of(self, position: int, step_id: str) -> list[PythonStep]:
        return [
            step
            for step in self.submitted
            if isinstance(step, PythonStep)
            and step.key.position == position
            and step.key.step_id == step_id
        ]

    def last_key(self, position: int, step_id: str) -> StepKey:
        for step in reversed(self.submitted):
            if step.key.position == position and step.key.step_id == step_id:
                return step.key
        raise AssertionError(f"no submitted step for {position} {step_id}")


_FUNCTIONS = {
    "norm": (
        "def norm(items):\n"
        "    row = dict(items[0][0])\n"
        "    row['route'] = row.get('routes', ['test'])[min(int(row.get('turn', 0)),"
        " len(row.get('routes', ['test'])) - 1)]\n"
        "    row['text'] = f\"{row.get('q', '')}#{row.get('turn', 0)}\"\n"
        "    return [row]\n"
    ),
    "finish": (
        "def finish(items):\n"
        "    row = dict(items[1][0])\n"
        "    row['turn'] = int(row.get('turn', 0)) + 1\n"
        "    row['finished'] = row.get('route') == 'diagnose' or row['turn'] >= 3\n"
        "    return [row]\n"
    ),
}


def _chat(chat_id: str, branch: str) -> dict[str, Any]:
    return {
        "id": chat_id,
        "op": "LLMChatOp",
        "inputs": [f"Route.{branch}"],
        "messages": [{"role": "user", "content": branch}],
        "rowwise_template": "{text}",
        "rowwise_columns": [
            {"label": "text", "node": f"Route.{branch}", "path": "items.output.text"}
        ],
        "config": {"model": "m"},
    }


def _body() -> list[dict[str, Any]]:
    return [
        {
            "id": "Norm",
            "op": "LambdaOp",
            "inputs": ["$in"],
            "mode": "list",
            "fn_name": "norm",
            "uses": ["norm"],
        },
        {
            "id": "Route",
            "op": "RouterOp",
            "inputs": ["Norm"],
            "path": "route",
            "default_branch": "patient",
            "rules": [
                {"branch": "diagnose", "match": "equals", "value": "diagnose"},
                {"branch": "test", "match": "equals", "value": "test"},
            ],
        },
        _chat("PatientTurn", "patient"),
        _chat("TestTurn", "test"),
        _chat("Moderator", "diagnose"),
        {
            "id": "Merge",
            "op": "JoinOp",
            "inputs": [
                "Norm",
                "Route.patient",
                "PatientTurn",
                "Route.test",
                "TestTurn",
                "Route.diagnose",
                "Moderator",
            ],
            "by": "case_id",
            "attach": {
                "patient_reply": "PatientTurn",
                "test_reply": "TestTurn",
                "diagnose_reply": "Moderator",
            },
            "on_missing": "null_fill",
        },
        {
            "id": "Finish",
            "op": "LambdaOp",
            "inputs": ["$in", "Merge"],
            "mode": "list",
            "fn_name": "finish",
            "uses": ["finish"],
        },
    ]


def _document(body: list[dict[str, Any]], max_iter: int = 3) -> dict[str, Any]:
    return {
        "name": "t",
        "inputs": {"Rows": []},
        "functions": _FUNCTIONS,
        "ops": [
            {
                "id": "Live",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "case_id",
                "until": "finished",
                "max_iter": max_iter,
                "attempt_seconds": [40, 80],
                "output": body[-1]["id"],
                "body": body,
            }
        ],
        "outputs": [{"name": "rows", "ref": "Live"}],
    }


def _plan(body: list[dict[str, Any]], max_iter: int = 3) -> RowRepeatPlan:
    workflow = read_workflow(_document(body, max_iter))
    (repeat,) = [op for op in workflow.ops if isinstance(op, RowRepeatOp)]
    return plan_from_repeat(
        repeat,
        plan_id="llm_t_Live_1",
        input_id="input_t_Rows_2",
        gather_id="gather_t_Live_3",
        invariant_nodes={},
    )


def _ids(plan: RowRepeatPlan) -> dict[str, str]:
    return {step.authored_id: step.step_id for step in plan.steps}


def _ops(plan: RowRepeatPlan) -> dict[str, Any]:
    return {step.step_id: step.op for step in plan.steps}


def _python(plan: RowRepeatPlan, step: PythonStep) -> list[Any]:
    op = _ops(plan)[step.key.step_id]
    if not isinstance(op, LambdaDoc):
        raise AssertionError(f"step {step.key.step_id} is not a LambdaOp")
    namespace: dict[str, Any] = {"json": json, "re": re}
    for _ in range(1):
        pass
    exec(compile(op.code, step.key.step_id, "exec"), namespace)
    value = namespace[op.fn_name](tuple(step.inputs))
    if not isinstance(value, list):
        raise AssertionError("LambdaOp did not return a list")
    return list(value)


def _ok(
    controller: RowRepeatController,
    key: StepKey,
    value: list[Any],
    usage: StepUsage | None = None,
) -> list[int]:
    return controller.on_result(
        StepResult(key, StepOutcome.SUCCEEDED, value, usage, None)
    )


def _drain(
    plan: RowRepeatPlan,
    sink: _Sink,
    controller: RowRepeatController,
    chat_reply: Any = None,
    limit: int = 500,
) -> list[tuple[str, tuple[tuple[str, str], ...], int | None]]:
    """Answer submitted steps in order until the controller completes."""
    calls: list[tuple[str, tuple[tuple[str, str], ...], int | None]] = []
    seen: set[StepKey] = set()
    for _ in range(limit):
        if controller.completed:
            return calls
        step = None
        for candidate in sink.submitted:
            if candidate.key not in seen:
                step = candidate
                break
        if step is None:
            raise AssertionError("controller is waiting with no pending step")
        seen.add(step.key)
        if isinstance(step, PythonStep):
            value = _python(plan, step)
            controller.on_result(
                StepResult(step.key, StepOutcome.SUCCEEDED, value, None, None)
            )
        else:
            messages = tuple((m.role, m.content) for m in step.messages)
            calls.append((step.key.step_id, messages, step.seed))
            reply = (
                chat_reply(step, messages)
                if callable(chat_reply)
                else f"reply:{messages[-1][1]}"
            )
            controller.on_result(
                StepResult(
                    step.key,
                    StepOutcome.SUCCEEDED,
                    [reply],
                    StepUsage(prompt_tokens=1, completion_tokens=1),
                    None,
                )
            )
    raise AssertionError("controller did not complete")


def test_plan_lowers_one_singleton_join_and_records_route_chats() -> None:
    plan = _plan(_body())
    ids = _ids(plan)
    merge = next(step for step in plan.steps if step.authored_id == "Merge")
    assert isinstance(merge.op, LambdaDoc)
    assert merge.op.mode.value == "list"
    assert merge.op.fn_name == SINGLETON_JOIN_FN
    assert [slot.name for slot in merge.inputs] == [
        ids["Norm"],
        ids["Route.patient"],
        ids["PatientTurn"],
        ids["Route.test"],
        ids["TestTurn"],
        ids["Route.diagnose"],
        ids["Moderator"],
    ]
    assert merge.dependencies == tuple(slot.name for slot in merge.inputs)
    assert {chat.step_id for chat in plan.route_chats} == {
        ids["PatientTurn"],
        ids["TestTurn"],
        ids["Moderator"],
    }
    assert {chat.branch for chat in plan.route_chats} == {
        "patient",
        "test",
        "diagnose",
    }
    by_step = {chat.step_id: chat for chat in plan.route_chats}
    assert by_step[ids["PatientTurn"]].branch_port == ids["Route.patient"]
    assert by_step[ids["PatientTurn"]].router_id == "Route"
    assert {attach.field for attach in plan.joins} == {
        "patient_reply",
        "test_reply",
        "diagnose_reply",
    }
    payload = plan.model_dump_json()
    assert RowRepeatPlan.model_validate_json(payload) == plan


def test_only_the_selected_branch_chat_is_called_and_missing_fields_stay_absent() -> (
    None
):
    plan = _plan(_body(), max_iter=2)
    ids = _ids(plan)
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _FakeClock(), {})
    controller.admit([{"case_id": "a", "q": "one", "routes": ["test", "diagnose"]}])
    calls = _drain(plan, sink, controller)
    assert [step_id for step_id, _, _ in calls] == [
        ids["TestTurn"],
        ids["Moderator"],
    ]
    rows = controller.output
    assert rows is not None and len(rows) == 1
    row = rows[0]
    assert isinstance(row, dict)
    assert row["test_reply"] == "reply:one#0"
    assert row["diagnose_reply"] == "reply:one#1"
    assert "patient_reply" not in row
    assert row["finished"] is True
    # Each iteration issues every selector once; an empty branch chat is
    # never issued.
    for selector in ("Route.patient", "Route.test", "Route.diagnose"):
        assert len(sink.python_of(0, ids[selector])) == 2
    assert controller.outstanding_calls == 0


def test_reverse_selector_completion_waits_for_the_whole_partition() -> None:
    plan = _plan(_body(), max_iter=1)
    ids = _ids(plan)
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _FakeClock(), {})
    controller.admit([{"case_id": "a", "q": "one", "routes": ["diagnose"]}])
    norm = sink.last_key(0, ids["Norm"])
    _ok(controller, norm, _python(plan, sink.python_of(0, ids["Norm"])[0]))
    for selector in ("Route.patient", "Route.test", "Route.diagnose"):
        assert len(sink.python_of(0, ids[selector])) == 1
    keys = {
        name: sink.last_key(0, ids[name])
        for name in ("Route.patient", "Route.test", "Route.diagnose")
    }
    row = {"case_id": "a", "route": "diagnose", "text": "one#0"}
    # diagnose and test selectors settle first; no chat is sent while patient
    # is pending.
    _ok(controller, keys["Route.test"], [])
    _ok(controller, keys["Route.diagnose"], [row])
    assert sink.chats() == []
    _ok(controller, keys["Route.patient"], [])
    chats = sink.chats()
    assert [chat.key.step_id for chat in chats] == [ids["Moderator"]]
    _ok(controller, chats[0].key, ["Yes"])
    merge = sink.python_of(0, ids["Merge"])
    assert len(merge) == 1
    out = _python(plan, merge[0])
    assert len(out) == 1 and out[0]["diagnose_reply"] == "Yes"
    assert "patient_reply" not in out[0] and "test_reply" not in out[0]


def test_invalid_partition_fails_before_any_branch_chat() -> None:
    plan = _plan(_body(), max_iter=1)
    ids = _ids(plan)
    bad_partitions: tuple[dict[str, list[Any]], ...] = (
        {"Route.patient": [], "Route.test": [], "Route.diagnose": []},
        {"Route.patient": [{"case_id": "a"}], "Route.test": [{"case_id": "a"}]},
        {
            "Route.patient": [{"case_id": "a"}, {"case_id": "a"}],
            "Route.test": [],
            "Route.diagnose": [],
        },
    )
    for selected in bad_partitions:
        sink = _Sink()
        controller = RowRepeatController(plan, sink, _FakeClock(), {})
        controller.admit([{"case_id": "a", "q": "one"}])
        _ok(
            controller,
            sink.last_key(0, ids["Norm"]),
            [{"case_id": "a", "route": "patient", "text": "one#0"}],
        )
        with pytest.raises(RowRepeatError, match="router partition|branch holds 2"):
            for name, value in selected.items():
                _ok(controller, sink.last_key(0, ids[name]), value)
        assert sink.chats() == []
        assert controller.failed


def test_marker_and_failed_selector_fail_before_branch_chat() -> None:
    plan = _plan(_body(), max_iter=1)
    ids = _ids(plan)
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _FakeClock(), {})
    controller.admit([{"case_id": "a", "q": "one"}])
    _ok(
        controller,
        sink.last_key(0, ids["Norm"]),
        [{"case_id": "a", "route": "patient", "text": "one#0"}],
    )
    marker = {"_fail": {"op": "Route.patient", "reason": "no route"}}
    with pytest.raises(RowRepeatError, match="failure marker"):
        _ok(
            controller,
            sink.last_key(0, ids["Route.patient"]),
            [marker],
        )
    assert sink.chats() == []
    sink2 = _Sink()
    controller2 = RowRepeatController(plan, sink2, _FakeClock(), {})
    controller2.admit([{"case_id": "a", "q": "one"}])
    _ok(
        controller2,
        sink2.last_key(0, ids["Norm"]),
        [{"case_id": "a", "route": "patient", "text": "one#0"}],
    )
    key = sink2.last_key(0, ids["Route.test"])
    with pytest.raises(RowRepeatError, match="failed"):
        controller2.on_result(
            StepResult(key, StepOutcome.FAILED, [], None, "path error")
        )


def test_two_interleaved_cases_and_one_credit() -> None:
    plan = _plan(_body(), max_iter=2)
    plan = plan.model_copy(update={"outstanding_cap": 1})
    ids = _ids(plan)
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _FakeClock(), {})
    controller.admit(
        [
            {"case_id": "a", "q": "A", "routes": ["diagnose"]},
            {"case_id": "b", "q": "B", "routes": ["test", "diagnose"]},
        ]
    )
    assert controller.outstanding_calls == 1
    calls = _drain(plan, sink, controller)
    assert sorted(step_id for step_id, _, _ in calls) == sorted(
        [ids["Moderator"], ids["TestTurn"], ids["Moderator"]]
    )
    output = controller.output
    assert output is not None and len(output) == 2
    rows: dict[str, dict[str, Any]] = {}
    for row in output:
        assert isinstance(row, dict)
        rows[str(row["case_id"])] = row
    assert rows["a"]["diagnose_reply"] == "reply:A#0"
    assert "patient_reply" not in rows["a"]
    assert "test_reply" not in rows["a"]
    assert rows["b"]["test_reply"] == "reply:B#0"
    assert rows["b"]["diagnose_reply"] == "reply:B#1"
    assert "patient_reply" not in rows["b"]
    assert controller.outstanding_calls == 0


def test_route_change_across_iterations_and_replay() -> None:
    plan = _plan(_body(), max_iter=3)
    ids = _ids(plan)
    calls: list[str] = []

    def reply(step: ChatStep, messages: Any) -> str:
        calls.append(step.key.step_id)
        return f"reply:{messages[-1][1]}"

    sink = _Sink()
    controller = RowRepeatController(plan, sink, _FakeClock(), {})
    controller.admit([{"case_id": "a", "q": "Q", "routes": ["test", "diagnose"]}])
    _drain(plan, sink, controller, chat_reply=reply)
    assert calls == [ids["TestTurn"], ids["Moderator"]]
    rows = controller.output
    assert rows is not None and len(rows) == 1
    row = rows[0]
    assert isinstance(row, dict)
    assert row["finished"] is True
    assert row["test_reply"] == "reply:Q#0"
    assert row["diagnose_reply"] == "reply:Q#1"
    assert "patient_reply" not in row
    # The same rebuilt plan replays deterministically with fresh keys.
    replay_plan = _plan(_body(), max_iter=3)
    replay_sink = _Sink()
    replay = RowRepeatController(replay_plan, replay_sink, _FakeClock(), {})
    replay.admit([{"case_id": "a", "q": "Q", "routes": ["test", "diagnose"]}])
    _drain(replay_plan, replay_sink, replay, chat_reply=reply)
    assert replay.output == controller.output


def test_expiry_with_in_flight_chat_charges_late_usage_once() -> None:
    plan = _plan(_body(), max_iter=1)
    plan = plan.model_copy(update={"attempt_seconds": (10.0, 20.0)})
    ids = _ids(plan)
    clock = _FakeClock()
    sink = _Sink()
    controller = RowRepeatController(plan, sink, clock, {})
    controller.admit([{"case_id": "a", "q": "one", "routes": ["test"]}])
    _ok(
        controller,
        sink.last_key(0, ids["Norm"]),
        [{"case_id": "a", "route": "test", "text": "one#0"}],
    )
    _ok(controller, sink.last_key(0, ids["Route.patient"]), [])
    _ok(
        controller,
        sink.last_key(0, ids["Route.test"]),
        [{"case_id": "a", "route": "test", "text": "one#0"}],
    )
    _ok(controller, sink.last_key(0, ids["Route.diagnose"]), [])
    first_chat = sink.chats()[0]
    assert first_chat.key.attempt == 0
    clock.advance(11.0)
    controller.expire_due()
    # The expired chat is late work; the redrawn attempt submitted its Norm.
    assert controller.outstanding_calls == 2
    assert controller.usage.prompt_tokens == 0
    new_norm = sink.last_key(0, ids["Norm"])
    assert new_norm.attempt == 1
    _ok(controller, new_norm, [{"case_id": "a", "route": "test", "text": "one#0"}])
    # Late completion of the expired attempt is charged once and fenced.
    _ok(
        controller,
        first_chat.key,
        ["late"],
        StepUsage(prompt_tokens=7, completion_tokens=3),
    )
    assert controller.usage.prompt_tokens == 7
    assert controller.usage.completion_tokens == 3
    assert controller.outstanding_calls == 3
    # The redrawn attempt starts over on the original row with fresh keys.
    assert first_chat.key.step_id == ids["TestTurn"]
    for key in (ids["Route.patient"], ids["Route.test"], ids["Route.diagnose"]):
        value = (
            [{"case_id": "a", "route": "test", "text": "one#0"}]
            if key == ids["Route.test"]
            else []
        )
        _ok(controller, sink.last_key(0, key), value)
    chats = [c for c in sink.chats() if c.key.attempt == 1]
    assert len(chats) == 1 and chats[0].key.step_id == ids["TestTurn"]
    _ok(
        controller,
        chats[0].key,
        ["fresh"],
        StepUsage(prompt_tokens=1, completion_tokens=1),
    )
    merge = [s for s in sink.python_of(0, ids["Merge"]) if s.key.attempt == 1]
    assert len(merge) == 1
    out = _python(plan, merge[0])
    assert out[0]["test_reply"] == "fresh"


def test_cancel_with_selector_in_flight_sends_no_branch_chat() -> None:
    plan = _plan(_body(), max_iter=1)
    ids = _ids(plan)
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _FakeClock(), {})
    controller.admit([{"case_id": "a", "q": "one", "routes": ["test"]}])
    _ok(
        controller,
        sink.last_key(0, ids["Norm"]),
        [{"case_id": "a", "route": "test", "text": "one#0"}],
    )
    outstanding = controller.cancel()
    assert len(outstanding) == 3
    assert all(key.step_id in ids.values() for key in outstanding)
    # Every cancelled selector delivers a result and is drained; no chat is sent.
    settled = {sink.last_key(0, ids["Norm"])}
    for key in list(sink.submitted):
        if isinstance(key, PythonStep) and key.key not in settled:
            controller.on_result(
                StepResult(key.key, StepOutcome.SUCCEEDED, [], None, None)
            )
    assert sink.chats() == []
    assert controller.drained
    assert controller.output is None


def test_selected_chat_failure_fails_the_repeat() -> None:
    plan = _plan(_body(), max_iter=1)
    ids = _ids(plan)
    sink = _Sink()
    controller = RowRepeatController(plan, sink, _FakeClock(), {})
    controller.admit([{"case_id": "a", "q": "one", "routes": ["diagnose"]}])
    _ok(
        controller,
        sink.last_key(0, ids["Norm"]),
        [{"case_id": "a", "route": "diagnose", "text": "one#0"}],
    )
    _ok(controller, sink.last_key(0, ids["Route.patient"]), [])
    _ok(controller, sink.last_key(0, ids["Route.test"]), [])
    _ok(
        controller,
        sink.last_key(0, ids["Route.diagnose"]),
        [{"case_id": "a", "route": "diagnose", "text": "one#0"}],
    )
    chat = sink.chats()[0]
    with pytest.raises(RowRepeatError, match="failed"):
        controller.on_result(
            StepResult(chat.key, StepOutcome.FAILED, [], None, "model error")
        )
    assert controller.failed
    assert sink.python_of(0, ids["Merge"]) == []


def test_join_code_fails_on_wrong_counts_missing_key_and_conflict() -> None:
    code = join_singleton_code(
        "Merge",
        "case_id",
        ["Base", "Other", "Reply"],
        ["Base", "Other"],
        [("reply", "Reply", "Base")],
    )
    namespace: dict[str, Any] = {"json": json}
    exec(compile(code, "join", "exec"), namespace)  # noqa: S102
    fn = namespace[SINGLETON_JOIN_FN]
    base = [{"case_id": "a", "x": 1}]
    assert fn((base, [], ["r"])) == [{"case_id": "a", "x": 1, "reply": "r"}]
    with pytest.raises(ValueError, match="singleton"):
        fn(([], [], ["r"]))
    with pytest.raises(ValueError, match="zero or one"):
        fn((base, [{"case_id": "a", "x": 1}, {"case_id": "a", "x": 1}], ["r"]))
    with pytest.raises(ValueError, match="key field"):
        fn(([{"x": 1}], [], ["r"]))
    with pytest.raises(ValueError, match="conflicts"):
        fn((base, [{"case_id": "a", "x": 2}], ["r"]))
    with pytest.raises(ValueError, match="paired with"):
        fn((base, [], []))
    with pytest.raises(ValueError, match="conflicts"):
        fn(([{"case_id": "a", "reply": "old"}], [], ["new"]))
    # A list-valued reply cell attaches whole.
    assert fn((base, [], [["Yes"]])) == [{"case_id": "a", "x": 1, "reply": ["Yes"]}]


def test_join_step_with_a_hyphenated_id_compiles_with_the_fixed_name() -> None:
    def rename(body: list[dict[str, Any]]) -> None:
        for entry in body:
            if entry["id"] == "Merge":
                entry["id"] = "Merge-Rows"
            if entry["id"] == "Finish":
                entry["inputs"] = ["$in", "Merge-Rows"]

    plan = _plan(_body_with(rename))
    merge = next(step for step in plan.steps if step.authored_id == "Merge-Rows")
    assert isinstance(merge.op, LambdaDoc)
    assert merge.op.fn_name == SINGLETON_JOIN_FN
    namespace: dict[str, Any] = {"json": json}
    exec(compile(merge.op.code, "join", "exec"), namespace)  # noqa: S102
    assert callable(namespace[SINGLETON_JOIN_FN])


def test_join_refusals_at_planning() -> None:
    def with_body(mutate: Any) -> None:
        body = _body()
        mutate(body)
        with pytest.raises(ValueError):
            _plan(body)

    def error_branch(body: list[dict[str, Any]]) -> None:
        for entry in body:
            if entry["id"] == "Route":
                entry["error_branch"] = True

    with pytest.raises(ValueError, match="error branch"):
        _plan(_body_with(error_branch))

    def many_how(body: list[dict[str, Any]]) -> None:
        for entry in body:
            if entry["id"] == "Merge":
                entry["how"] = "inner"

    with pytest.raises(ValueError, match="how 'inner'"):
        _plan(_body_with(many_how))

    def row_key(body: list[dict[str, Any]]) -> None:
        for entry in body:
            if entry["id"] == "Merge":
                entry["cardinality"] = "one_to_many"
                entry["row_key"] = ["case_id"]

    with pytest.raises(ValueError, match="cardinality"):
        _plan(_body_with(row_key))

    def independent(body: list[dict[str, Any]]) -> None:
        for entry in body:
            if entry["id"] == "Merge":
                entry["inputs"] = ["Norm", "PatientTurn"]
                entry["attach"] = {"patient_reply": "PatientTurn"}

    with pytest.raises(ValueError, match="not one of the listed row columns"):
        _plan(_body_with(independent))

    def indirect(body: list[dict[str, Any]]) -> None:
        for entry in body:
            if entry["id"] == "Moderator":
                entry["rowwise_columns"] = [
                    {
                        "label": "text",
                        "node": "Route.diagnose",
                        "path": "items.output.text",
                    },
                    {"label": "q", "node": "Norm", "path": "items.output.q"},
                ]
                entry["inputs"] = ["Route.diagnose", "Norm"]

    with pytest.raises(ValueError, match="ambiguous"):
        _plan(_body_with(indirect))

    def lambda_attach(body: list[dict[str, Any]]) -> None:
        body.insert(
            1,
            {
                "id": "Echo",
                "op": "LambdaOp",
                "inputs": ["Norm"],
                "mode": "list",
                "fn_name": "echo",
                "code": "def echo(items):\n    return items[0]\n",
            },
        )
        for entry in body:
            if entry["id"] == "Merge":
                entry["inputs"] = ["Norm", "Route.patient", "PatientTurn", "Echo"]
                entry["attach"] = {"patient_reply": "PatientTurn", "copy": "Echo"}

    with pytest.raises(ValueError, match="not a direct rowwise chat"):
        _plan(_body_with(lambda_attach))


def _body_with(mutate: Any) -> list[dict[str, Any]]:
    body = _body()
    mutate(body)
    return body


def test_plan_load_rejects_chats_reading_another_branch() -> None:
    plan = _plan(_body(), max_iter=1)
    ids = _ids(plan)
    chat = next(c for c in plan.route_chats if c.branch == "patient")
    broken = plan.model_copy(
        update={
            "route_chats": tuple(
                (
                    c.model_copy(update={"branch_port": ids["Route.test"]})
                    if c.step_id == chat.step_id
                    else c
                )
                for c in plan.route_chats
            )
        }
    )
    with pytest.raises(ValueError, match="route chat step"):
        RowRepeatPlan.model_validate(broken.model_dump())
