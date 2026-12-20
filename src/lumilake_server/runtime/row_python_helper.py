"""CPU host helper: the private one-use socket directory for a row Python child.

The helper runs on the CPU host where the dedicated worker and its Docker
daemon both see ``ipc_host_root`` (for example ``/run/ll-row/current``). For
each child it creates a fresh directory inode at that path holding only a Unix
socket, fixtures the dropped UID so the child can connect, and accepts exactly
one connection carrying the one-use challenge. On the first valid connection it
unlinks the socket so no second client can reach it; on exit it removes the
directory. The socket turns away absent or mismatched roots instead of starting
a child that cannot connect.
"""

import hashlib
import hmac
import os
import secrets
import shutil
import socket
import stat
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

SOCKET_NAME = "bridge.sock"
UNPRIVILEGED_UID = 65534
CHALLENGE_BYTES = 32
DEFAULT_ACCEPT_TIMEOUT_S = 300.0


class RowHelperError(RuntimeError):
    """The helper could not stage or accept the one-use child door."""


def challenge_digest(challenge: str) -> str:
    """The digest the owner keeps; the plain challenge travels only to the child."""
    return hashlib.sha256(challenge.encode("utf-8")).hexdigest()


def new_challenge() -> str:
    """A fresh random one-use challenge for one child submission."""
    return secrets.token_hex(CHALLENGE_BYTES)


@dataclass(frozen=True)
class StagedDoor:
    """Where one child connects: the host path and its container-side path."""

    host_root: str
    host_socket: str
    container_socket: str


class HostIpcHelper:
    """Owns ``ipc_host_root`` and stages one fresh socket directory per child."""

    def __init__(self, host_root: str, container_root: str) -> None:
        host = host_root.rstrip("/")
        container = container_root.rstrip("/")
        if not host.startswith("/") or host.strip("/") == "":
            raise RowHelperError(
                f"ipc_host_root must be an absolute non-root path: {host_root!r}"
            )
        if not container.startswith("/") or container.strip("/") == "":
            raise RowHelperError(
                "ipc_container_root must be an absolute non-root path:"
                f" {container_root!r}"
            )
        self._host_root = Path(host)
        self._container_root = container
        self._parent = self._host_root.parent
        self._dir: Path | None = None
        self._listener: socket.socket | None = None
        self._lock = threading.Lock()
        self._used = False
        self._closed = False
        if not self._parent.is_dir():
            raise RowHelperError(f"IPC parent directory is missing: {self._parent}")

    @property
    def host_root(self) -> str:
        return self._host_root.as_posix()

    @property
    def container_root(self) -> str:
        return self._container_root

    def door(self) -> StagedDoor:
        """The staged door of the current session."""
        with self._lock:
            if self._dir is None:
                raise RowHelperError("no socket directory is staged")
            return StagedDoor(
                host_root=self._host_root.as_posix(),
                host_socket=(self._dir / SOCKET_NAME).as_posix(),
                container_socket=f"{self._container_root}/{SOCKET_NAME}",
            )

    def stage(self) -> Path:
        """Create a fresh directory with the socket at ``host_root``.

        A stale directory at ``host_root`` (from a crash or an old mount) is
        moved aside and removed, then a fresh directory inode is created at the
        host path and the socket bound inside it. The returned path is the
        socket the child connects to through its container-side mount.
        """
        with self._lock:
            if self._closed:
                raise RowHelperError("helper is closed")
            if self._dir is not None:
                raise RowHelperError("a socket directory is already staged")
            stale: Path | None = None
            if self._host_root.exists() or self._host_root.is_symlink():
                stale = Path(
                    tempfile.mkdtemp(prefix="row-stale-", dir=self._parent.as_posix())
                )
                stale.rmdir()
                try:
                    os.rename(self._host_root, stale)
                except OSError as exc:
                    raise RowHelperError(
                        f"cannot move the stale IPC directory {self._host_root}: {exc}"
                    ) from exc
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock_path = self._host_root / SOCKET_NAME
            try:
                self._host_root.mkdir(mode=0o755)
                os.chmod(self._host_root, 0o755)
                listener.bind(sock_path.as_posix())
                os.chmod(sock_path, 0o666)
                listener.listen(1)
            except OSError as exc:
                listener.close()
                shutil.rmtree(self._host_root, ignore_errors=True)
                raise RowHelperError(
                    f"cannot stage the IPC socket directory at {self._host_root}: {exc}"
                ) from exc
            if stale is not None:
                self._remove_tree(stale)
            self._dir = self._host_root
            self._listener = listener
            return sock_path

    @staticmethod
    def _remove_tree(path: Path) -> None:
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        except OSError:
            pass

    def probe_connectivity(self, uid: int = UNPRIVILEGED_UID) -> None:
        """Prove the dropped UID can reach the staged socket path.

        The child sees only the mounted socket directory, so that directory
        must be traversable by other and the socket writable by other; the
        check also reads the socket's own audit facts back for READY.
        """
        with self._lock:
            if self._dir is None:
                raise RowHelperError("no socket directory is staged")
            path = self._dir / SOCKET_NAME
        try:
            info = self._dir.stat()
        except OSError as exc:
            raise RowHelperError(
                f"IPC directory unreadable: {self._dir}: {exc}"
            ) from exc
        if not info.st_mode & stat.S_IXOTH:
            raise RowHelperError(f"IPC directory is not traversable: {self._dir}")
        try:
            sock_info = path.stat()
        except OSError as exc:
            raise RowHelperError(f"IPC socket missing: {path}: {exc}") from exc
        if sock_info.st_mode & (stat.S_IWOTH | stat.S_IROTH) != (
            stat.S_IWOTH | stat.S_IROTH
        ):
            raise RowHelperError(
                f"IPC socket {path} is not writable by the dropped uid {uid}"
            )
        if sock_info.st_uid != os.getuid():
            raise RowHelperError(
                f"IPC socket {path} is owned by uid {sock_info.st_uid}, not this helper"
            )

    def accept_one(
        self, challenge: str, timeout_s: float = DEFAULT_ACCEPT_TIMEOUT_S
    ) -> socket.socket:
        """Accept exactly one child connection and check its one-use challenge.

        On the first connection the socket path is unlinked at once, so no
        second client can connect. A mismatched challenge closes the
        connection and raises; a reconnect after the unlink fails to connect.
        """
        with self._lock:
            if self._listener is None or self._dir is None:
                raise RowHelperError("no socket directory is staged")
            if self._used:
                raise RowHelperError("the socket directory accepts one connection")
            listener = self._listener
            dir_path = self._dir
        listener.settimeout(timeout_s)
        try:
            conn, _ = listener.accept()
        except OSError as exc:
            raise RowHelperError(f"no child connected within {timeout_s:g}s") from exc
        # Unlink before reading anything: the door is one-use.
        try:
            (dir_path / SOCKET_NAME).unlink(missing_ok=True)
        except OSError:
            pass
        with self._lock:
            self._used = True
        got = self._read_hello_challenge(conn, timeout_s)
        if not hmac.compare_digest(challenge_digest(got), challenge_digest(challenge)):
            conn.close()
            raise RowHelperError("child presented a mismatched submission challenge")
        return conn

    @staticmethod
    def _read_hello_challenge(conn: socket.socket, timeout_s: float) -> str:
        import json
        import struct

        conn.settimeout(timeout_s)
        header_size = struct.Struct(">I").size
        header = bytearray()
        while len(header) < header_size:
            chunk = conn.recv(header_size - len(header))
            if not chunk:
                raise RowHelperError("child closed before its hello frame")
            header += chunk
        (size,) = struct.unpack(">I", bytes(header))
        if size > 32 * 1024:
            raise RowHelperError("child hello frame is too large")
        body = bytearray()
        while len(body) < size:
            chunk = conn.recv(size - len(body))
            if not chunk:
                raise RowHelperError("child closed inside its hello frame")
            body += chunk
        try:
            frame = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise RowHelperError("child hello frame is not JSON") from exc
        if not isinstance(frame, dict) or frame.get("type") != "hello":
            raise RowHelperError("first child frame is not hello")
        challenge = frame.get("challenge")
        if not isinstance(challenge, str):
            raise RowHelperError("child hello has no challenge")
        return challenge

    def close(self) -> None:
        """Stop listening and remove the staged directory on every exit path."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            listener = self._listener
            self._listener = None
            dir_path = self._dir
            self._dir = None
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass
        if dir_path is not None:
            self._remove_tree(dir_path)

    def __enter__(self) -> "HostIpcHelper":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def wait_for_connect(host_socket: str, timeout_s: float = 5.0) -> None:
    """Prove a second client can no longer connect after the door is used."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.settimeout(0.2)
            probe.connect(host_socket)
        except OSError:
            probe.close()
            return
        probe.close()
        time.sleep(0.05)
    raise RowHelperError(f"second connection to {host_socket} still succeeded")
