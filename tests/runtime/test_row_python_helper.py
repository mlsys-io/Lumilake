"""CPU host helper: fresh socket inode, one-use challenge, cleanup on exit."""

import os
import socket
import threading
from pathlib import Path
from typing import Any

import pytest

from lumilake_server.runtime.row_python_helper import (
    SOCKET_NAME,
    HostIpcHelper,
    RowHelperError,
    challenge_digest,
    new_challenge,
)
from lumilake_server.runtime.row_python_wire import HelloFrame, encode_body


def _hello(challenge: str) -> bytes:
    return encode_body(HelloFrame(challenge=challenge, pid=1, uid=os.getuid()))


def _connect(path: str, challenge: str) -> socket.socket:
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(3)
    client.connect(path)
    client.sendall(_hello(challenge))
    return client


def test_stage_keeps_the_directory_inode_and_rotates_the_socket(tmp_path: Path) -> None:
    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    with HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid()) as helper:
        sock_path = helper.stage()
        assert sock_path == root / SOCKET_NAME
        first_inode = root.stat().st_ino
        assert (root / SOCKET_NAME).is_socket()
        assert os.stat(root / SOCKET_NAME).st_mode & 0o777 == 0o666
        helper.check_socket_permissions()
        door = helper.door()
        assert door.container_socket == "/mnt/ll-row/bridge.sock"
        helper.close()
        assert not (root / SOCKET_NAME).exists()
        assert (root / ".keep").is_file()
    # A worker-side mirror pins the directory inode; the next session must see
    # its socket through that same directory.
    pinned = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for _ in range(2):
            with HostIpcHelper(
                str(root), "/mnt/ll-row", expected_uid=os.getuid()
            ) as helper:
                helper.stage()
                assert root.stat().st_ino == first_inode
                assert SOCKET_NAME in os.listdir(pinned)
                assert set(os.listdir(pinned)) == {".keep", SOCKET_NAME}
                helper.close()
            assert SOCKET_NAME not in os.listdir(pinned)
            assert set(os.listdir(pinned)) == {".keep"}
    finally:
        os.close(pinned)


def test_one_connection_with_the_right_challenge_then_closed(tmp_path: Path) -> None:
    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    challenge = new_challenge()
    assert len(challenge) == 64
    assert challenge_digest(challenge) != challenge
    helper = HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid())
    path = str(helper.stage())
    accepted: dict[str, Any] = {}

    def accept() -> None:
        accepted["conn"] = helper.accept_one(challenge, timeout_s=5)

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    client = _connect(path, challenge)
    thread.join(timeout=5)
    assert "conn" in accepted
    srv = accepted["conn"]
    # The socket path is unlinked on the first connection: a second client fails.
    second = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    second.settimeout(1)
    with pytest.raises(OSError):
        second.connect(path)
    second.close()
    with pytest.raises(RowHelperError, match="one connection"):
        helper.accept_one(challenge, timeout_s=1)
    client.close()
    srv.close()
    helper.close()
    assert not (root / SOCKET_NAME).exists()
    assert root.is_dir()


def test_mismatched_challenge_is_refused_and_the_door_is_spent(tmp_path: Path) -> None:
    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    helper = HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid())
    path = str(helper.stage())
    err: dict[str, str] = {}

    def accept() -> None:
        try:
            helper.accept_one("right-challenge", timeout_s=5)
        except RowHelperError as exc:
            err["msg"] = str(exc)

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    client = _connect(path, "wrong-challenge")
    thread.join(timeout=5)
    client.close()
    assert "mismatched" in err.get("msg", ""), err
    assert not (root / SOCKET_NAME).exists()
    helper.close()


def test_absent_or_mismatched_bind_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    with HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid()) as helper:
        helper.stage()
        helper.check_socket_permissions()
        # Simulate an absent bind: socket vanishes under the helper.
        (root / SOCKET_NAME).unlink()
        with pytest.raises(RowHelperError, match="missing"):
            helper.check_socket_permissions()
    with HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid()) as helper:
        helper.stage()
        os.chmod(root / SOCKET_NAME, 0o600)
        with pytest.raises(RowHelperError, match="not writable"):
            helper.check_socket_permissions()
    with pytest.raises(RowHelperError, match="staged"):
        HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid()).door()


def test_stale_entries_at_the_host_path_are_removed(tmp_path: Path) -> None:
    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    root.mkdir()
    (root / "stale-file").write_text("x")
    (root / "stale-dir").mkdir()
    old_inode = root.stat().st_ino
    with HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid()) as helper:
        helper.stage()
        assert root.stat().st_ino == old_inode
        assert not (root / "stale-file").exists()
        assert not (root / "stale-dir").exists()
        assert (root / SOCKET_NAME).is_socket()
        assert (root / ".keep").is_file()


def test_relative_or_root_roots_are_refused(tmp_path: Path) -> None:
    with pytest.raises(RowHelperError, match="absolute"):
        HostIpcHelper("run/ll-row", "/mnt/ll-row", expected_uid=os.getuid())
    with pytest.raises(RowHelperError, match="absolute"):
        HostIpcHelper("/run/ll-row", "mnt/ll-row", expected_uid=os.getuid())
    with pytest.raises(RowHelperError, match="non-root"):
        HostIpcHelper("/", "/mnt/ll-row", expected_uid=os.getuid())
    with pytest.raises(RowHelperError, match="parent directory is missing"):
        HostIpcHelper(
            str(tmp_path / "absent" / "current"),
            "/mnt/ll-row",
            expected_uid=os.getuid(),
        )


def test_a_second_helper_cannot_stage_over_a_live_one(tmp_path: Path) -> None:
    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    with HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid()) as first:
        first.stage()
        with pytest.raises(RowHelperError, match="holds the IPC lock"):
            HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid())
        assert (root / SOCKET_NAME).is_socket()
    # Once the first helper closes, the lock is free for a fresh session.
    with HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid()) as again:
        again.stage()
        assert (root / SOCKET_NAME).is_socket()


def test_a_peer_with_the_wrong_uid_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    expected = os.getuid() + 1
    helper = HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=expected)
    path = str(helper.stage())
    err: dict[str, str] = {}

    def accept() -> None:
        try:
            helper.accept_one("chal", timeout_s=5)
        except RowHelperError as exc:
            err["msg"] = str(exc)

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    client = _connect(path, "chal")
    thread.join(timeout=5)
    client.close()
    assert "not the dropped uid" in err.get("msg", ""), err
    helper.close()


def test_a_gate_stage_failure_releases_the_lock(tmp_path: Path) -> None:
    from lumilake_server.runtime.row_python import RowPythonPlacement
    from lumilake_server.runtime.row_python_sink import LocalHostGate

    root = tmp_path / "r" / "c"
    root.parent.mkdir(parents=True)
    root.write_text("not a directory")
    placement = RowPythonPlacement(
        worker_id="wkr-row",
        ipc_host_root=str(root),
        ipc_container_root="/mnt/ll-row",
    )
    gate = LocalHostGate(placement, expected_uid=os.getuid())
    with pytest.raises(RowHelperError):
        gate.stage()
    gate.close()
    root.unlink()
    root.mkdir()
    with HostIpcHelper(str(root), "/mnt/ll-row", expected_uid=os.getuid()) as helper:
        helper.stage()
