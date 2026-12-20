"""Row Python child wrapper: one connection, challenge, invoke, strict replies."""

import socket
import threading
from pathlib import Path
from typing import Any

from pydantic import JsonValue

from lumilake_server.parser.constructs import RowRepeatOp
from lumilake_server.parser.yaml_workflow import read_workflow
from lumilake_server.runtime import python_step
from lumilake_server.runtime.row_python_programs import (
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
from lumilake_server.runtime.row_repeat_plan import plan_from_repeat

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


def _table():
    document = {
        "name": "t",
        "inputs": {"Touched": [], "TopicStrings": []},
        "functions": _FUNCTIONS,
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
    return plan, compile_row_python(plan)


def _child_namespace(
    socket_path: str, challenge: str, table: Any, tmp_path: Path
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
    table: Any,
    plan: Any,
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
    # ProfilePrompt and ProfileStep are one chain program: two ordered member
    # starts, then the exit output.
    assert [type(frame).__name__ for frame in frames] == [
        "MemberStartFrame",
        "MemberStartFrame",
        "ReplyFrame",
    ]
    assert [(f.seq, f.index) for f in frames[:2]] == [(0, 0), (0, 1)]
    reply = frames[-1]
    assert reply.ok is True
    assert reply.output == [{"node_id": "n1", "accepted": True, "text": "t1"}]
    assert seen["result"] == {"status": "closed"}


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
