"""The wire protocol between the host (PyGPGPU) and the board agent on a Zynq.

A Zynq-7020 board runs the kernel bitstream in its FPGA fabric (PL). The host cannot
"burn and launch" it the way an XRT PCIe card is handled: the board is its own computer
(ARM PS running Linux), so a small agent process on the board owns the AXI-Lite control
registers and the DDR scratch the kernel reads/writes, and the host talks to it over
TCP (the board's Ethernet port).

One message is a 4-byte big-endian header length, that many bytes of UTF-8 JSON, then a
4-byte big-endian payload length and that many raw bytes (the array data). Both sides
exchange messages with the same framing, so a test can drive a fake agent over a real
socketpair.

The payload is streamed in blocks (`STREAM_CHUNK_BYTES`, 8 MiB) rather than assembled
into one `bytes` object: a launch's arrays can be hundreds of MiB, and the host and the
board agent both hand each block straight to its destination (the socket / DDR) instead
of allocating a second copy of the whole payload. The framing is unchanged, so a small
message is still one header frame followed by its payload.
"""
from __future__ import annotations

import json
import socket
import struct
from typing import Callable, Dict, Iterable, List, Tuple, Union

_HEADER = struct.Struct(">I")
_PAYLOAD = struct.Struct(">I")
MAX_HEADER_BYTES = 1 << 20
# The payload length field is a 32-bit unsigned count; the payload is streamed in
# blocks, so there is no single in-memory buffer that would bound it further.
MAX_PAYLOAD_BYTES = 0xFFFFFFFF
# The block size both sides stream a payload in (8 MiB).
STREAM_CHUNK_BYTES = 8 << 20


class ProtocolError(RuntimeError):
    """A message on the wire was malformed or an unexpected reply arrived."""


def send_all(sock:socket.socket, data:Union[bytes, memoryview])->None:
    """Send every byte of `data` (or of a memoryview) over the socket."""
    view = memoryview(data)
    while view:
        sent = sock.send(view)
        if sent <= 0:
            raise ConnectionError("the Zynq connection closed while sending")
        view = view[sent:]


# Kept as the internal spelling the module used before `send_all` was published.
_send_all = send_all


def _recv_exact(sock:socket.socket, size:int)->bytes:
    chunks:List[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(min(remaining, 1 << 20))
        if not chunk:
            raise ConnectionError("the Zynq connection closed while receiving")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_header(sock:socket.socket, header:Dict[str, object], payload_size:int)->None:
    """Send one message's header frame and payload length, without the payload."""
    body:bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(body) > MAX_HEADER_BYTES:
        raise ProtocolError(f"message header is too large ({len(body)} bytes)")
    if payload_size < 0 or payload_size > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"message payload is too large ({payload_size} bytes)")
    _send_all(sock, _HEADER.pack(len(body)) + body + _PAYLOAD.pack(payload_size))


def send_payload(sock:socket.socket, chunks:Iterable[Union[bytes, memoryview]],
                 total_size:int)->None:
    """Stream a payload's chunks (each sliced to `STREAM_CHUNK_BYTES`)."""
    sent_total = 0
    for chunk in chunks:
        view = memoryview(chunk)
        while view:
            block = view[:STREAM_CHUNK_BYTES]
            _send_all(sock, block)
            sent_total += len(block)
            view = view[len(block):]
    if sent_total != total_size:
        raise ProtocolError(
            f"payload length mismatch: header announced {total_size} bytes, "
            f"sent {sent_total}")


def send_message(sock:socket.socket, header:Dict[str, object],
                 payload:Union[bytes, memoryview] = b"") -> None:
    """Send one whole message: JSON header + raw payload."""
    send_header(sock, header, len(payload))
    if payload:
        send_payload(sock, [payload], len(payload))


def recv_header(sock:socket.socket)->Tuple[Dict[str, object], int]:
    """Read one message's header frame and announced payload length."""
    header_size:int = _HEADER.unpack(_recv_exact(sock, _HEADER.size))[0]
    if header_size > MAX_HEADER_BYTES:
        raise ProtocolError(f"message header is too large ({header_size} bytes)")
    body:bytes = _recv_exact(sock, header_size)
    try:
        header:object = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ProtocolError(f"message header is not JSON: {error}") from None
    if not isinstance(header, dict):
        raise ProtocolError("message header must be a JSON object")
    payload_size:int = _PAYLOAD.unpack(_recv_exact(sock, _PAYLOAD.size))[0]
    if payload_size > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"message payload is too large ({payload_size} bytes)")
    return header, payload_size


def recv_payload(sock:socket.socket, size:int,
                 sink:Callable[[bytes, int], None],
                 chunk_size:int = STREAM_CHUNK_BYTES)->None:
    """Read `size` payload bytes in blocks, handing `(block, offset)` to `sink`.

    A failure mid-way reports the byte offset it stopped at, so the caller can name the
    array and offset a transfer failed on.
    """
    remaining:int = size
    offset:int = 0
    block_size:int = max(1, min(int(chunk_size), STREAM_CHUNK_BYTES))
    while remaining > 0:
        chunk:bytes = sock.recv(min(remaining, block_size))
        if not chunk:
            raise ProtocolError(
                f"the Zynq connection closed while receiving payload at byte offset "
                f"{offset} of {size}")
        sink(chunk, offset)
        offset += len(chunk)
        remaining -= len(chunk)


def recv_payload_bytes(sock:socket.socket, size:int)->bytes:
    """Read one whole payload (for the small control messages and tests)."""
    if not size:
        return b""
    chunks:List[bytes] = []
    recv_payload(sock, size, lambda chunk, _offset: chunks.append(chunk))
    return b"".join(chunks)


def recv_message(sock:socket.socket)->Tuple[Dict[str, object], bytes]:
    """Receive one message and return `(header, payload)`."""
    header, payload_size = recv_header(sock)
    payload:bytes = recv_payload_bytes(sock, payload_size)
    return header, payload


__all__ = [
    "ProtocolError", "send_message", "recv_message", "send_header", "send_payload",
    "send_all", "recv_header", "recv_payload", "recv_payload_bytes",
    "MAX_HEADER_BYTES", "MAX_PAYLOAD_BYTES", "STREAM_CHUNK_BYTES",
]
