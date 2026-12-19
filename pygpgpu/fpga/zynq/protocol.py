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
"""
from __future__ import annotations

import json
import socket
import struct
from typing import Dict, List, Tuple

_HEADER = struct.Struct(">I")
_PAYLOAD = struct.Struct(">I")
MAX_HEADER_BYTES = 1 << 20
MAX_PAYLOAD_BYTES = 1 << 30


class ProtocolError(RuntimeError):
    """A message on the wire was malformed or an unexpected reply arrived."""


def _send_all(sock:socket.socket, data:bytes)->None:
    view = memoryview(data)
    while view:
        sent = sock.send(view)
        if sent <= 0:
            raise ConnectionError("the Zynq connection closed while sending")
        view = view[sent:]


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


def send_message(sock:socket.socket, header:Dict[str, object], payload:bytes = b"")->None:
    """Send one message: JSON header + raw payload."""
    body:bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(body) > MAX_HEADER_BYTES:
        raise ProtocolError(f"message header is too large ({len(body)} bytes)")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"message payload is too large ({len(payload)} bytes)")
    _send_all(sock, _HEADER.pack(len(body)) + body + _PAYLOAD.pack(len(payload)) + payload)


def recv_message(sock:socket.socket)->Tuple[Dict[str, object], bytes]:
    """Receive one message and return `(header, payload)`."""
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
    payload:bytes = _recv_exact(sock, payload_size) if payload_size else b""
    return header, payload


__all__ = [
    "ProtocolError", "send_message", "recv_message",
    "MAX_HEADER_BYTES", "MAX_PAYLOAD_BYTES",
]
