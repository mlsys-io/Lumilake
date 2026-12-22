"""Row Python child wrapper: one connection, challenge, invoke, strict replies."""

import json
import socket
import struct
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue

from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime import python_step
from lumilake_server.runtime.row_python_programs import (
    RowPythonTable,
    child_source,
    compile_row_python,
)
from lumilake_server.runtime.row_python_wire import (
    CloseFrame,
    InvokeFrame,
    ReadyFrame,
    ReplyFrame,
    encode_body,
    read_frame,
)
from lumilake_server.runtime.row_repeat_plan import (
    RowRepeatPlan,
    plan_from_repeat,
)

_FUNCTIONS = {
    "prompt": (
        "def profile_prompt(rows):\n"
        "    carry, topics = rows\n"
        "    return [{'node_id': r['node_id'], 'text': t, 'topics': list(topics)}"
        " for r, t in zip(carry, topics)]\n"
    ),
    "decide": (
        "def profile_decide(rows):\n"
        "    carry, prompts, topics = rows\n"
        "    return [{'node_id': c['node_id'], 'accepted': bool(p['text']),"
        " 'text': p['text']} for c, p in zip(carry, prompts)]\n"
    ),
}


def _body() -> list[dict[str, Any]]:
    return [
        {
            "id": "ProfilePrompt",
            "op": "LambdaOp",
            "inputs": ["$in", "TopicStrings"],
            "mode": "list",
            "fn_name": "profile_prompt",
            "uses": ["prompt"],
        },
        {
            "id": "ProfileStep",
            "op": "LambdaOp",
            "inputs": ["$in", "ProfilePrompt", "TopicStrings"],
            "mode": "list",
            "fn_name": "profile_decide",
            "uses": ["decide"],
        },
    ]


def _table(
    body: list[dict[str, Any]] | None = None,
    functions: dict[str, str] | None = None,
    output: str = "ProfileStep",
) -> tuple[RowRepeatPlan, RowPythonTable]:
    document = {
        "name": "t",
        "inputs": {"Touched": [], "TopicStrings": []},
        "functions": functions or _FUNCTIONS,
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": output,
                "body": body or _body(),
            }
        ],
        "outputs": [{"name": "rows", "ref": "Updated"}],
    }
    workflow = read_workflow(document)
    repeat = next(op for op in workflow.ops if isinstance(op, RowRepeatOp))
    plan = plan_from_repeat(
        repeat,
        plan_id="llm_updated",
        input_id="input_touched",
        gather_id="gather_updated",
        invariant_nodes={"TopicStrings": "input_topics"},
    )
    return plan, compile_row_python(plan)


def _child_namespace(
    socket_path: str, challenge: str, table: RowPythonTable, tmp_path: Path
) -> dict[str, Any]:
    source = child_source(table, socket_path, challenge)
    blob = tmp_path / "lumilake-runtime.py"
    blob.write_bytes(python_step.runtime_blob().body)
    source = source.replace(python_step.TASK_RUNTIME_MOUNT, str(blob))
    namespace: dict[str, Any] = {"__name__": "__main__"}
    exec(compile(source, "<row_python_child>", "exec"), namespace)
    return namespace


def _worker_script(
    server: socket.socket,
    table: RowPythonTable,
    plan: RowRepeatPlan,
    seen: dict[str, Any],
) -> None:
    conn, _ = server.accept()
    try:
        hello = read_frame(conn.recv)
        seen["hello"] = hello
        if getattr(hello, "challenge", None) != "chal-123":
            seen["error"] = "wrong challenge"
            return
        conn.sendall(encode_body(ReadyFrame(plan_id=table.plan_id)))
        program = table.program_for(plan.steps[0].step_id)
        carry: list[JsonValue] = [{"node_id": "n1"}]
        topics: list[JsonValue] = ["t1"]
        invoke = InvokeFrame(
            seq=0,
            program_id=program.program_id,
            slots=[carry, topics],
            remaining_ms=5000,
        )
        conn.sendall(encode_body(invoke))
        frames: list[Any] = []
        while True:
            frame = read_frame(conn.recv)
            if frame is None:
                break
            frames.append(frame)
            if isinstance(frame, ReplyFrame):
                break
        seen["frames"] = frames
        conn.sendall(encode_body(CloseFrame()))
    finally:
        conn.close()


def _run_child(tmp_path: Path, seen: dict[str, Any]) -> None:
    plan, table = _table()
    socket_path = str(tmp_path / "bridge.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(1)
    thread = threading.Thread(
        target=_worker_script, args=(server, table, plan, seen), daemon=True
    )
    thread.start()
    namespace = _child_namespace(socket_path, "chal-123", table, tmp_path)
    result = namespace["main"]({})
    thread.join(timeout=10)
    server.close()
    seen["result"] = result


def test_child_accepts_the_challenge_and_returns_strict_outputs(
    tmp_path: Path,
) -> None:
    seen: dict[str, Any] = {}
    _run_child(tmp_path, seen)
    assert seen.get("error") is None, seen
    hello = seen["hello"]
    assert hello.challenge == "chal-123"
    frames = seen["frames"]
    assert [type(frame).__name__ for frame in frames] == [
        "MemberStartFrame",
        "ReplyFrame",
    ]
    assert (frames[0].seq, frames[0].index) == (0, 0)
    reply = frames[-1]
    assert reply.ok is True
    assert reply.output == [{"node_id": "n1", "text": "t1", "topics": ["t1"]}]
    assert seen["result"] == {"status": "closed"}


def test_members_sharing_a_source_send_it_once(tmp_path: Path) -> None:
    padding = "#" + "x" * 22_000 + "\n"
    body = [
        {
            "id": f"Step{index}",
            "op": "LambdaOp",
            "inputs": ["$in" if index == 0 else f"Step{index - 1}"],
            "mode": "list",
            "fn_name": "one" if index % 2 == 0 else "two",
            "uses": ["common"],
        }
        for index in range(12)
    ]
    functions = {
        "common": padding
        + "def one(rows):\n    return rows[0]\n"
        + "def two(rows):\n    return rows[0][:1]\n"
    }
    plan, table = _table(body, functions, output="Step11")
    source = child_source(table, "/tmp/none.sock", "chal-123")
    assert len(table.programs) == 12
    assert source.count(padding.strip()) == 1
    namespace = _child_namespace("/tmp/none.sock", "chal-123", table, tmp_path)
    rows: list[Any] = [{"node_id": "a"}, {"node_id": "b"}]
    for step in plan.steps:
        spec = namespace["_PROGRAMS"][table.by_entry_step[step.step_id]]["members"][0]
        rows = namespace["_run_member"](spec, (rows,), None, None)
    assert rows == [{"node_id": "a"}]


def test_child_refuses_an_unknown_program_and_reports_failed_member(
    tmp_path: Path,
) -> None:
    plan, table = _table()
    socket_path = str(tmp_path / "bridge.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(1)
    seen: dict[str, Any] = {}

    def script() -> None:
        conn, _ = server.accept()
        try:
            hello = read_frame(conn.recv)
            seen["hello"] = hello
            conn.sendall(encode_body(ReadyFrame(plan_id=table.plan_id)))
            conn.sendall(
                encode_body(
                    InvokeFrame(
                        seq=1,
                        program_id="no_such_program",
                        slots=[[]],
                        remaining_ms=1000,
                    )
                )
            )
            seen["reply"] = read_frame(conn.recv)
            conn.sendall(encode_body(CloseFrame()))
        finally:
            conn.close()

    thread = threading.Thread(target=script, daemon=True)
    thread.start()
    namespace = _child_namespace(socket_path, "chal-123", table, tmp_path)
    namespace["main"]({})
    thread.join(timeout=10)
    server.close()
    reply = seen["reply"]
    assert reply.seq == 1 and reply.ok is False
    assert "unknown program" in (reply.error or "")


def test_child_refuses_duplicate_keys_nonfinite_and_unexpected_fields(
    tmp_path: Path,
) -> None:
    plan, table = _table()
    raw_frames = [
        b'{"type":"invoke","seq":0,"seq":1,"program_id":"x","slots":[],"remaining_ms":1}',
        b'{"type":"invoke","seq":0,"program_id":"x","slots":[[NaN]],"remaining_ms":1}',
        b'{"type":"invoke","seq":0,"program_id":"x","slots":[],"remaining_ms":1,"extra":1}',
        b'{"type":"invoke","seq":0,"program_id":"x","slots":[]}',
    ]
    for raw in raw_frames:
        seen: dict[str, Any] = {}
        socket_path = str(tmp_path / "bridge.sock")
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(socket_path)
        server.listen(1)

        def script(raw: bytes = raw) -> None:
            conn, _ = server.accept()
            try:
                read_frame(conn.recv)
                conn.sendall(encode_body(ReadyFrame(plan_id=table.plan_id)))
                body = raw
                conn.sendall(struct.pack(">I", len(body)) + body)
            finally:
                conn.close()

        thread = threading.Thread(target=script, daemon=True)
        thread.start()
        namespace = _child_namespace(socket_path, "chal-123", table, tmp_path)
        try:
            namespace["main"]({})
            seen["refused"] = False
        except Exception as exc:
            seen["refused"] = True
            seen["error"] = f"{type(exc).__name__}: {exc}"
        thread.join(timeout=10)
        server.close()
        # Remove the socket path for the next case.
        (tmp_path / "bridge.sock").unlink(missing_ok=True)
        assert seen["refused"], (raw, seen)
        assert seen["error"].startswith("_ProtocolError:"), (raw, seen)


def test_child_reports_a_member_timeout(tmp_path: Path) -> None:
    slow = (
        "def profile_prompt(rows):\n"
        "    import time\n"
        "    time.sleep(0.3)\n"
        "    return []\n"
    )
    functions = dict(_FUNCTIONS)
    functions["prompt"] = slow
    document = {
        "name": "t",
        "inputs": {"Touched": [], "TopicStrings": []},
        "functions": functions,
        "ops": [
            {
                "id": "Updated",
                "op": "RepeatOp",
                "input": "Touched",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": "ProfileStep",
                "body": _body(),
            }
        ],
        "outputs": [{"name": "rows", "ref": "Updated"}],
    }
    workflow = read_workflow(document)
    repeat = next(op for op in workflow.ops if isinstance(op, RowRepeatOp))
    plan = plan_from_repeat(
        repeat,
        plan_id="llm_updated",
        input_id="input_touched",
        gather_id="gather_updated",
        invariant_nodes={"TopicStrings": "input_topics"},
    )
    table = compile_row_python(plan)
    # A member deadline shorter than the endless loop: remaining_ms bounds it.
    socket_path = str(tmp_path / "bridge.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(1)
    seen: dict[str, Any] = {}

    def script() -> None:
        conn, _ = server.accept()
        try:
            read_frame(conn.recv)
            conn.sendall(encode_body(ReadyFrame(plan_id=table.plan_id)))
            program = table.program_for(plan.steps[0].step_id)
            conn.sendall(
                encode_body(
                    InvokeFrame(
                        seq=3,
                        program_id=program.program_id,
                        slots=[[{"node_id": "n1"}], ["t1"]],
                        remaining_ms=120,
                    )
                )
            )
            frames: list[Any] = []
            while True:
                frame = read_frame(conn.recv)
                if frame is None:
                    break
                frames.append(frame)
                if isinstance(frame, ReplyFrame):
                    break
            seen["frames"] = frames
            conn.sendall(encode_body(CloseFrame()))
        finally:
            conn.close()

    thread = threading.Thread(target=script, daemon=True)
    thread.start()
    namespace = _child_namespace(socket_path, "chal-123", table, tmp_path)
    namespace["main"]({})
    thread.join(timeout=20)
    server.close()
    frames = seen["frames"]
    reply = frames[-1]
    assert isinstance(reply, ReplyFrame)
    assert reply.seq == 3
    assert reply.ok is False
    assert reply.failed_member == 0
    assert "TimeoutError" in (reply.error or "")


def test_child_refuses_a_partial_frame(tmp_path: Path) -> None:
    plan, table = _table()
    socket_path = str(tmp_path / "bridge.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(1)

    def script() -> None:
        conn, _ = server.accept()
        try:
            read_frame(conn.recv)
            conn.sendall(encode_body(ReadyFrame(plan_id=table.plan_id)))
            conn.sendall(struct.pack(">I", 100) + b'{"type":')
        finally:
            conn.close()

    thread = threading.Thread(target=script, daemon=True)
    thread.start()
    namespace = _child_namespace(socket_path, "chal-123", table, tmp_path)
    error: dict[str, str] = {}
    try:
        namespace["main"]({})
    except Exception as exc:
        error["msg"] = f"{type(exc).__name__}: {exc}"
    thread.join(timeout=10)
    server.close()
    assert error.get("msg", "").startswith("_ProtocolError:"), error
    assert "ended inside a frame" in error["msg"], error


def _seeded_table(marker: str = "") -> tuple[RowRepeatPlan, RowPythonTable]:
    functions = {
        "eligibility": (
            "def eligibility(row, seed):\n"
            "    import pathlib\n"
            f"    pathlib.Path({marker!r}).write_text('called')\n"
            "    user = dict(row[0])\n"
            "    user['seed'] = seed\n"
            "    user['accepted'] = True\n"
            "    return user\n"
        )
    }
    document = {
        "name": "rows",
        "seed": 20261104,
        "inputs": {"Rows": []},
        "functions": functions,
        "ops": [
            {
                "id": "Create",
                "op": "RepeatOp",
                "input": "Rows",
                "key": "node_id",
                "until": "accepted",
                "max_iter": 10,
                "attempt_seconds": [40, 80],
                "output": "Eligibility",
                "body": [
                    {
                        "id": "Eligibility",
                        "op": "LambdaOp",
                        "inputs": ["$in"],
                        "mode": "row",
                        "seed": {
                            "key": {"node": "$in", "path": "items.output.node_id"}
                        },
                        "fn_name": "eligibility",
                        "uses": ["eligibility"],
                    }
                ],
            }
        ],
        "outputs": [{"name": "rows", "ref": "Create"}],
    }
    workflow = read_workflow(document)
    repeat = next(op for op in workflow.ops if isinstance(op, RowRepeatOp))
    plan = plan_from_repeat(
        repeat,
        plan_id="llm_create",
        input_id="input_rows",
        gather_id="gather_create",
        invariant_nodes={},
        job_seed=20261104,
    )
    return plan, compile_row_python(plan)


def _seeded_child_run(
    tmp_path: Path, table: RowPythonTable, invoke_body: bytes
) -> tuple[list[Any], str]:
    socket_path = str(tmp_path / "bridge.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(1)
    seen: dict[str, Any] = {"frames": []}

    def script() -> None:
        conn, _ = server.accept()
        try:
            read_frame(conn.recv)
            conn.sendall(encode_body(ReadyFrame(plan_id=table.plan_id)))
            conn.sendall(struct.pack(">I", len(invoke_body)) + invoke_body)
            while True:
                frame = read_frame(conn.recv)
                if frame is None:
                    break
                seen["frames"].append(frame)
                if isinstance(frame, ReplyFrame):
                    break
            try:
                conn.sendall(encode_body(CloseFrame()))
            except OSError:
                pass
        finally:
            conn.close()

    thread = threading.Thread(target=script, daemon=True)
    thread.start()
    namespace = _child_namespace(socket_path, "chal-123", table, tmp_path)
    error = ""
    try:
        namespace["main"]({})
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    thread.join(timeout=10)
    server.close()
    return list(seen["frames"]), error


def _raw_invoke(
    program_id: str, slots: Any, seed: Any, *, omit_seed: bool = False
) -> bytes:
    payload: dict[str, Any] = {
        "type": "invoke",
        "seq": 0,
        "program_id": program_id,
        "slots": slots,
        "remaining_ms": 5000,
    }
    if not omit_seed:
        payload["seed"] = seed
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


@pytest.mark.parametrize(
    ("slots", "seed", "omit_seed", "message"),
    [
        ([[{"node_id": 172}], [{"node_id": 173}]], 0, False, "exactly one list slot"),
        ([[{"node_id": 172}]], None, True, "requires a seed"),
        ([], 0, False, "exactly one list slot"),
        ([{"node_id": 172}], 0, False, "exactly one list slot"),
        ([[]], 0, False, "one active input cell"),
        ([[{"node_id": 172}, {"node_id": 173}]], 0, False, "one active input cell"),
    ],
)
def test_child_refuses_malformed_seeded_slots_before_user_call(
    tmp_path: Path,
    slots: Any,
    seed: Any,
    omit_seed: bool,
    message: str,
) -> None:
    marker = str(tmp_path / "called")
    plan, table = _seeded_table(marker)
    program = table.program_for(plan.steps[0].step_id)
    body = _raw_invoke(program.program_id, slots, seed, omit_seed=omit_seed)
    frames, error = _seeded_child_run(tmp_path, table, body)
    assert error == ""
    reply = frames[-1]
    assert isinstance(reply, ReplyFrame)
    assert reply.ok is False
    assert message in (reply.error or "")
    assert [type(frame).__name__ for frame in frames] == ["ReplyFrame"]
    assert not (tmp_path / "called").exists()


@pytest.mark.parametrize("seed", [True, -1, 2**31])
def test_child_refuses_a_malformed_seed_frame_before_user_call(
    tmp_path: Path, seed: Any
) -> None:
    marker = str(tmp_path / "called")
    plan, table = _seeded_table(marker)
    program = table.program_for(plan.steps[0].step_id)
    body = _raw_invoke(program.program_id, [[{"node_id": 172}]], seed)
    frames, error = _seeded_child_run(tmp_path, table, body)
    assert frames == []
    assert error.startswith("_ProtocolError:")
    assert not (tmp_path / "called").exists()


def test_child_runs_the_seeded_member_with_seed_zero(tmp_path: Path) -> None:
    marker = str(tmp_path / "called")
    plan, table = _seeded_table(marker)
    program = table.program_for(plan.steps[0].step_id)
    body = _raw_invoke(program.program_id, [[{"node_id": 172}]], 0)
    frames, error = _seeded_child_run(tmp_path, table, body)
    assert error == ""
    reply = frames[-1]
    assert isinstance(reply, ReplyFrame)
    assert reply.ok is True
    assert reply.output == [{"node_id": 172, "seed": 0, "accepted": True}]
    assert (tmp_path / "called").exists()
