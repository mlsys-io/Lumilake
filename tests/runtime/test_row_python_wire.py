"""Row Python child wire: framing, strict JSON, bounds and typed frames."""

import io
import json
import struct

import pytest
from pydantic import JsonValue

from lumilake_server.runtime.row_python_wire import (
    MAX_CONTROL_BYTES,
    MAX_REPLY_BYTES,
    MAX_REQUEST_BYTES,
    CancelFrame,
    CloseFrame,
    HelloFrame,
    InvokeFrame,
    MemberStartFrame,
    ReadyFrame,
    ReplyFrame,
    RowWireError,
    encode_body,
    encode_frame,
    limit_for,
    read_frame,
)


def _stream(*bodies: bytes) -> io.BytesIO:
    return io.BytesIO(b"".join(struct.pack(">I", len(b)) + b for b in bodies))


def test_round_trip_each_frame_type() -> None:
    frames = [
        HelloFrame(challenge="c" * 32, pid=7, uid=65534),
        ReadyFrame(plan_id="llm_updated"),
        InvokeFrame(
            seq=0,
            program_id="Updated:rowstep_a",
            slots=[[{"k": 1}], ["x"]],
            seed=5,
            remaining_ms=1000,
        ),
        MemberStartFrame(seq=0, index=0, step_id="rowstep_a"),
        ReplyFrame(seq=0, ok=True, output={"items": [1]}),
        ReplyFrame(seq=1, ok=False, failed_member=0, error="ValueError: bad"),
        CancelFrame(seq=2),
        CloseFrame(),
    ]
    stream = _stream(*(encode_body(frame)[4:] for frame in frames))
    for expected in frames:
        got = read_frame(stream.read)
        assert got == expected


def test_length_prefix_is_big_endian_and_checked_before_allocation() -> None:
    encoded = encode_body(CloseFrame())
    size = struct.unpack(">I", encoded[:4])[0]
    assert size == len(encoded) - 4
    huge = struct.pack(">I", MAX_REQUEST_BYTES + 1)
    with pytest.raises(RowWireError, match="exceeds"):
        read_frame(io.BytesIO(huge).read)


def test_oversize_bodies_are_refused_per_class() -> None:
    assert limit_for("invoke") == MAX_REQUEST_BYTES
    assert limit_for("reply") == MAX_REPLY_BYTES
    assert limit_for("cancel") == MAX_CONTROL_BYTES
    assert limit_for("hello") == MAX_CONTROL_BYTES
    big_slots: list[list[JsonValue]] = [["x" * MAX_REQUEST_BYTES]]
    with pytest.raises(RowWireError, match="exceeds"):
        encode_body(InvokeFrame(seq=0, program_id="p", slots=big_slots, remaining_ms=1))
    with pytest.raises(RowWireError, match="exceeds"):
        encode_body(ReplyFrame(seq=0, ok=True, output="y" * MAX_REPLY_BYTES))
    # A hand-built cancel body above the control bound is refused on decode.
    body = json.dumps(
        {"type": "cancel", "seq": 1, "pad": "x" * MAX_CONTROL_BYTES}
    ).encode()
    with pytest.raises(RowWireError, match="cancel"):
        read_frame(io.BytesIO(struct.pack(">I", len(body)) + body).read)


def test_duplicate_keys_nonfinite_extra_fields_and_partial_frames_are_refused() -> None:
    dup = b'{"type":"cancel","seq":1,"seq":2}'
    with pytest.raises(RowWireError, match="duplicate"):
        read_frame(io.BytesIO(struct.pack(">I", len(dup)) + dup).read)
    nan = b'{"type":"reply","seq":0,"ok":true,"output":NaN}'
    with pytest.raises(RowWireError, match="nonfinite"):
        read_frame(io.BytesIO(struct.pack(">I", len(nan)) + nan).read)
    extra = b'{"type":"cancel","seq":1,"extra":1}'
    with pytest.raises(ValueError):
        read_frame(io.BytesIO(struct.pack(">I", len(extra)) + extra).read)
    partial = struct.pack(">I", 50) + b'{"type":"cancel"'
    with pytest.raises(RowWireError, match="ended inside"):
        read_frame(io.BytesIO(partial).read)
    bad_utf8 = b'{"type":"cancel","seq":1,"x":"\xff"}'
    with pytest.raises(RowWireError, match="UTF-8"):
        read_frame(io.BytesIO(struct.pack(">I", len(bad_utf8)) + bad_utf8).read)
    with pytest.raises(RowWireError, match="empty frame"):
        read_frame(io.BytesIO(struct.pack(">I", 0)).read)
    # Clean end of stream is None.
    assert read_frame(io.BytesIO(b"").read) is None


def test_encode_frame_respects_explicit_limit() -> None:
    with pytest.raises(RowWireError, match="exceeds"):
        encode_frame(ReadyFrame(plan_id="p"), limit=10)
