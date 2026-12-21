"""CPU host helper: the private one-use socket directory for a row Python child.

The helper runs on the CPU host where the dedicated worker and its Docker
daemon both see ``ipc_host_root`` (for example ``/run/ll-row/current``). The
directory is stable because FlowMesh pins a read-only bind of it into the
worker container at worker start; each child rotates only the socket file
inside it, fixtures the dropped UID so the child can connect, and accepts
exactly one connection carrying the one-use challenge. On the first valid
connection it unlinks the socket so no second client can reach it; on exit it
removes the socket and keeps the directory. The socket turns away absent or
mismatched roots instead of starting a child that cannot connect.
"""

import fcntl
import hashlib
import hmac
import os
import secrets
import shutil
import socket
import stat
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from lumilake_server.runtime.row_python_wire import HelloFrame, RowWireError, read_frame

SOCKET_NAME = "bridge.sock"
KEEP_NAME = ".keep"
UNPRIVILEGED_UID = 65534
CHALLENGE_BYTES = 32
DEFAULT_ACCEPT_TIMEOUT_S = 300.0


class RowHelperError(RuntimeError):
    """The helper could not stage or accept the one-use child door."""


def peer_credential(conn: socket.socket) -> tuple[int, int, int]:
    """The ``(pid, uid, gid)`` of the connecting Unix peer."""
    raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    return struct.unpack("3i", raw)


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
    """Owns ``ipc_host_root`` and rotates one fresh socket in it per child."""

    def __init__(
        self,
        host_root: str,
        container_root: str,
        expected_uid: int = UNPRIVILEGED_UID,
    ) -> None:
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
        self._expected_uid = expected_uid
        self._dir: Path | None = None
        self._listener: socket.socket | None = None
        self._lock = threading.Lock()
        self._used = False
        self._closed = False
        self._lock_fd: int | None = None
        if not self._parent.is_dir():
            raise RowHelperError(f"IPC parent directory is missing: {self._parent}")
        lock_path = self._parent / f".{self._host_root.name}.lock"
        try:
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise RowHelperError(
                f"cannot open the IPC lock {lock_path}: {exc}"
            ) from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise RowHelperError(
                f"another row Python helper holds the IPC lock {lock_path}"
            ) from exc
        self._lock_fd = fd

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
        """Create the stable directory and bind a fresh socket inside it.

        ``host_root`` is kept as the same directory inode because the worker's
        shared read-only mirror pins it at worker start. Stale entries from a
        crash are removed except the keep file, so the directory stays
        non-empty for FlowMesh's mount check; then a fresh socket is bound at
        ``bridge.sock`` and the returned path is the socket the child connects
        to through its container-side mount.
        """
        with self._lock:
            if self._closed:
                raise RowHelperError("helper is closed")
            if self._dir is not None:
                raise RowHelperError("a socket directory is already staged")
            root = self._host_root
            if root.is_symlink() or (root.exists() and not root.is_dir()):
                raise RowHelperError(f"IPC host root is not a directory: {root}")
            sock_path = root / SOCKET_NAME
            try:
                root.mkdir(mode=0o755, parents=False, exist_ok=True)
                os.chmod(root, 0o755)
                for entry in root.iterdir():
                    if entry.name == KEEP_NAME and entry.is_file():
                        continue
                    if entry.is_dir() and not entry.is_symlink():
                        shutil.rmtree(entry, ignore_errors=True)
                    else:
                        entry.unlink(missing_ok=True)
                keep = root / KEEP_NAME
                if not keep.exists():
                    keep.touch()
                    os.chmod(keep, 0o644)
            except OSError as exc:
                raise RowHelperError(
                    f"cannot prepare the IPC socket directory at {root}: {exc}"
                ) from exc
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock_path.unlink(missing_ok=True)
                listener.bind(sock_path.as_posix())
                os.chmod(sock_path, 0o666)
                listener.listen(1)
            except OSError as exc:
                listener.close()
                raise RowHelperError(
                    f"cannot stage the IPC socket directory at {root}: {exc}"
                ) from exc
            self._dir = root
            self._listener = listener
            return sock_path

    def check_socket_permissions(self) -> None:
        """Check the staged socket lets the dropped uid traverse and connect.

        The child sees only the mounted socket directory, so that directory
        must be traversable by other and the socket writable by other; the
        check also reads the socket's own audit facts back for READY. The
        connecting child proves its uid through ``SO_PEERCRED`` in
        :meth:`accept_one`.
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
                f"IPC socket {path} is not writable by the dropped uid"
                f" {self._expected_uid}"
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
        second client can connect. The peer must run as the dropped uid, and
        its first frame must be a strict ``hello`` carrying the one-use
        challenge. A mismatch closes the connection and raises; a reconnect
        after the unlink fails to connect.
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
        try:
            _, peer_uid, _ = peer_credential(conn)
            if peer_uid != self._expected_uid:
                raise RowHelperError(
                    f"child connected as uid {peer_uid}, not the dropped uid"
                    f" {self._expected_uid}"
                )
            conn.settimeout(timeout_s)
            try:
                frame = read_frame(conn.recv)
            except RowWireError as exc:
                raise RowHelperError(f"child hello frame is invalid: {exc}") from exc
            if frame is None:
                raise RowHelperError("child closed before its hello frame")
            if not isinstance(frame, HelloFrame):
                raise RowHelperError("first child frame is not hello")
            if not hmac.compare_digest(
                challenge_digest(frame.challenge), challenge_digest(challenge)
            ):
                raise RowHelperError(
                    "child presented a mismatched submission challenge"
                )
        except BaseException:
            conn.close()
            raise
        return conn

    def close(self) -> None:
        """Stop listening, remove the staged socket and release the lock."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            listener = self._listener
            self._listener = None
            dir_path = self._dir
            self._dir = None
            lock_fd = self._lock_fd
            self._lock_fd = None
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass
        if dir_path is not None:
            try:
                (dir_path / SOCKET_NAME).unlink(missing_ok=True)
            except OSError:
                pass
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
