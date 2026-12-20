"""Framed, bounded wire between the row Python child and its worker-side helper.

Every frame is a four-byte big-endian length followed by strict UTF-8 JSON
(no duplicate keys, no NaN or Infinity, no trailing bytes). The length is
validated before any allocation and each message class has its own byte bound:
requests 256 KiB, replies 128 KiB, control 32 KiB. Any oversize, malformed,
duplicate-key, nonfinite or partial frame raises :class:`RowWireError`.
"""

import json
import struct
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

MAX_REQUEST_BYTES = 256 * 1024
MAX_REPLY_BYTES = 128 * 1024
MAX_CONTROL_BYTES = 32 * 1024
MAX_FRAME_BYTES = MAX_REQUEST_BYTES
_HEADER = struct.Struct(">I")


class RowWireError(ValueError):
    """A frame broke the length bound, framing or strict JSON rules."""


class _Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )


class HelloFrame(_Strict):
    """Child to worker: the one-use submission challenge and child boot facts."""

    type: Literal["hello"] = "hello"
    challenge: str = Field(min_length=1, max_length=256)
    pid: int = Field(ge=1)
    uid: int = Field(ge=0)


class ReadyFrame(_Strict):
    """Worker to child: the binding was accepted; the plan program table is bound."""

    type: Literal["ready"] = "ready"
    plan_id: str = Field(min_length=1, max_length=256)


class InvokeFrame(_Strict):
    """Worker to child: one Python step with its program, slots and budget."""

    type: Literal["invoke"] = "invoke"
    seq: int = Field(ge=0)
    program_id: str = Field(min_length=1, max_length=256)
    slots: list[list[JsonValue]]
    seed: int | None = None
    remaining_ms: int = Field(ge=0)


class MemberStartFrame(_Strict):
    """Child to worker: member ``index`` of the invoked program started."""

    type: Literal["member_start"] = "member_start"
    seq: int = Field(ge=0)
    index: int = Field(ge=0)
    step_id: str = Field(min_length=1, max_length=256)


class ReplyFrame(_Strict):
    """Child to worker: strict outputs, or the failed member index and error."""

    type: Literal["reply"] = "reply"
    seq: int = Field(ge=0)
    ok: bool
    output: JsonValue | None = None
    failed_member: int | None = Field(default=None, ge=0)
    error: str | None = Field(default=None, max_length=4096)


class CancelFrame(_Strict):
    """Worker to child: drop queued work for this sequence and stop at the boundary."""

    type: Literal["cancel"] = "cancel"
    seq: int = Field(ge=0)


class CloseFrame(_Strict):
    """Worker to child: drain, exit cleanly and close the socket."""

    type: Literal["close"] = "close"


type ControlFrame = HelloFrame | ReadyFrame | CancelFrame | CloseFrame
type DataFrame = InvokeFrame | MemberStartFrame | ReplyFrame

_FRAME_ADAPTER: TypeAdapter[Any] = TypeAdapter(
    Annotated[
        HelloFrame
        | ReadyFrame
        | InvokeFrame
        | MemberStartFrame
        | ReplyFrame
        | CancelFrame
        | CloseFrame,
        Field(discriminator="type"),
    ]
)

_CONTROL_TYPES = frozenset({"hello", "ready", "cancel", "close"})


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise RowWireError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _reject_constant(token: str) -> Any:
    raise RowWireError(f"nonfinite JSON value {token!r}")


def _strict_loads(body: bytes) -> Any:
    try:
        text = body.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise RowWireError("frame is not strict UTF-8") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise RowWireError(f"frame is not JSON: {exc}") from exc


def encode_frame(frame: _Strict, limit: int = MAX_FRAME_BYTES) -> bytes:
    """One length-prefixed frame, refusing a body above ``limit`` bytes."""
    payload = json.dumps(
        frame.model_dump(mode="json"),
        allow_nan=False,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    if len(payload) > limit:
        raise RowWireError(f"frame of {len(payload)} bytes exceeds the {limit} limit")
    return _HEADER.pack(len(payload)) + payload


def decode_body(body: bytes, limit: int = MAX_FRAME_BYTES) -> _Strict:
    """Validate one frame body against its size bound and typed shape."""
    if len(body) > limit:
        raise RowWireError(f"body of {len(body)} bytes exceeds the {limit} limit")
    raw = _strict_loads(body)
    if not isinstance(raw, dict):
        raise RowWireError("frame body is not a JSON object")
    kind = raw.get("type")
    if not isinstance(kind, str):
        raise RowWireError("frame lacks a type")
    bound = MAX_CONTROL_BYTES if kind in _CONTROL_TYPES else None
    if bound is not None and len(body) > bound:
        raise RowWireError(f"{kind} frame of {len(body)} bytes exceeds {bound}")
    return _FRAME_ADAPTER.validate_python(raw)


def limit_for(frame_type: str) -> int:
    """The byte bound for an outgoing frame of ``frame_type``."""
    if frame_type in _CONTROL_TYPES:
        return MAX_CONTROL_BYTES
    if frame_type == "reply":
        return MAX_REPLY_BYTES
    return MAX_REQUEST_BYTES


def encode_body(frame: _Strict) -> bytes:
    """The framed bytes for ``frame`` using its class's own bound."""
    return encode_frame(frame, limit_for(str(frame.model_dump(mode="json")["type"])))


def read_exact(read: Any, size: int) -> bytes | None:
    """Read ``size`` bytes through ``read(n)``; ``None`` at a clean end of stream."""
    data = bytearray()
    while len(data) < size:
        chunk = read(size - len(data))
        if not chunk:
            if not data:
                return None
            raise RowWireError("stream ended inside a frame")
        data += chunk
    return bytes(data)


def read_frame(read: Any) -> _Strict | None:
    """The next decoded frame from a byte stream, or ``None`` at clean EOF."""
    header = read_exact(read, _HEADER.size)
    if header is None:
        return None
    (size,) = _HEADER.unpack(header)
    if size > MAX_FRAME_BYTES:
        raise RowWireError(
            f"frame of {size} bytes exceeds the {MAX_FRAME_BYTES} byte limit"
        )
    if size == 0:
        raise RowWireError("empty frame")
    body = read_exact(read, size)
    if body is None:
        raise RowWireError("stream ended before a frame body")
    return decode_body(body)
