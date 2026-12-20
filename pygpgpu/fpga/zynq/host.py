"""The host-side client that talks to a Zynq board agent over TCP.

`ZynqClient` is what the fpga backend's `Runtime` uses when the device was attached to a
board with `device.connect("host:port")`, instead of the XRT PCIe path. It converts one
launch's arguments to the wire protocol:

* a pointer argument (a numpy array) becomes a ``ptr`` descriptor (`offset`, `nbytes`,
  `write_back`) plus a payload slice streamed to the board in 8 MiB blocks;
* a scalar becomes a ``scalar`` descriptor (`value`, `bits`, taken from the declared C
  type);
* the reply payload is the concatenation of the write-back arrays' bytes, streamed back
  in blocks and copied into the caller's arrays in place as they arrive.

The full protocol lives in ``protocol.py``; the board side is ``agent.py``. A transfer
that fails mid-way reports the array and byte offset it failed on, so a large payload
does not surface as an anonymous connection reset.
"""
from __future__ import annotations

import socket
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .protocol import (
    ProtocolError,
    recv_header,
    recv_payload,
    send_header,
    send_message,
    send_payload,
)

# C scalar type (whitespace removed) -> bit width of the parameter.
_SCALAR_BITS:Dict[str, int] = {
    "bool": 8, "char": 8, "signedchar": 8, "unsignedchar": 8, "uchar": 8,
    "short": 16, "unsignedshort": 16, "ushort": 16,
    "int": 32, "unsignedint": 32, "uint": 32, "signedint": 32,
    "long": 64, "unsignedlong": 64, "ulong": 64,
    "longlong": 64, "unsignedlonglong": 64, "ulonglong": 64,
    "float": 32, "double": 64,
}


class ZynqClientError(RuntimeError):
    """The board agent refused a request or could not be reached."""


def _number(value:object)->float:
    """Narrow a scalar argument (python/numpy integer or float) to a python number."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    raise ZynqClientError(f"scalar argument {value!r} is not a number")


def _scalar_bits(c_type:str)->int:
    """The bit width of a declared C scalar type (`int` -> 32, `float` -> 32, ...)."""
    key:str = c_type.replace(" ", "").replace("const", "").lower()
    return _SCALAR_BITS.get(key, 32)


def _dtype_for(bits:int, is_float:bool)->np.dtype:
    if is_float:
        return np.dtype("<f4" if bits <= 32 else "<f8")
    return np.dtype({8: "<i1", 16: "<i2", 32: "<i4", 64: "<i8"}[bits])


class ZynqClient:
    """One TCP connection to a Zynq board agent (re-opened on demand)."""

    def __init__(self, host:str, port:int, timeout:float = 30.0)->None:
        self.host:str = host
        self.port:int = port
        self.timeout:float = timeout
        self._sock:Optional[socket.socket] = None
        self._kernels:Optional[List[str]] = None
        self._kernel_digests:Dict[str, str] = {}
        self._agent_version:Optional[str] = None

    # ---- connection -------------------------------------------------------

    def _connect(self)->socket.socket:
        if self._sock is None:
            try:
                sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            except OSError as error:
                raise ZynqClientError(
                    f"cannot reach the Zynq board agent at {self.host}:{self.port}: {error}") from None
            sock.settimeout(self.timeout)
            self._sock = sock
        return self._sock

    def close(self)->None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
            self._kernels = None
            self._kernel_digests = {}
            self._agent_version = None

    def _request(self, header:Dict[str, object], payload:bytes = b""
                 )->Tuple[Dict[str, object], bytes]:
        sock:socket.socket = self._connect()
        try:
            send_message(sock, header, payload)
            reply, out = self._recv_reply(sock)
        except (OSError, ProtocolError) as error:
            self.close()
            raise ZynqClientError(f"Zynq board request failed: {error}") from None
        if not reply.get("ok", False):
            raise ZynqClientError(f"Zynq board refused {header.get('op')!r}: "
                                  f"{reply.get('error', 'no reason given')}")
        return reply, out

    @staticmethod
    def _recv_reply(sock:socket.socket)->Tuple[Dict[str, object], bytes]:
        reply, payload_size = recv_header(sock)
        chunks:List[bytes] = []
        if payload_size:
            recv_payload(sock, payload_size,
                         lambda chunk, _offset: chunks.append(chunk))
        return reply, b"".join(chunks)

    # ---- protocol operations ----------------------------------------------

    def hello(self)->Dict[str, object]:
        reply, _ = self._request({"op": "hello"})
        kernels:object = reply.get("kernels", [])
        self._kernels = [str(name) for name in kernels] if isinstance(kernels, list) else []
        digests:object = reply.get("kernel_digests", {})
        self._kernel_digests = ({str(name): str(digest)
                                 for name, digest in digests.items()}
                                if isinstance(digests, dict) else {})
        version:object = reply.get("agent_version")
        self._agent_version = str(version) if isinstance(version, str) and version else None
        return reply

    @property
    def agent_version(self)->Optional[str]:
        """The digest the board's agent reported in its last `hello` (None if it has none)."""
        return self._agent_version

    def kernels(self)->List[str]:
        if self._kernels is None:
            self.hello()
        return list(self._kernels or [])

    def kernel_digests(self)->Dict[str, str]:
        """The `.xo` digest the agent reported per kernel (empty for an older agent)."""
        if self._kernels is None:
            self.hello()
        return dict(self._kernel_digests)

    def reachable(self)->bool:
        try:
            self.hello()
            return True
        except ZynqClientError:
            return False

    def launch(self, kernel:str, args:Sequence[object],
               layout:Optional[Dict[str, object]] = None)->None:
        """Send one launch; copy the write-back arrays back into the caller's arrays.

        `layout` is the kernel's argument table (`Kernel.args`: parameter name -> VarInfo
        with `type_str` and `kernel_flags`) in signature order; without it every argument
        is classified by its runtime type (ndarray -> pointer, anything else -> scalar).

        The payload is streamed: the header frame is sent first, then each array's bytes
        as a memoryview in 8 MiB blocks, never joined into one `bytes` object. The
        read-back reply is streamed the same way straight into the caller's arrays.
        """
        descriptors:List[Dict[str, object]] = []
        arrays:List[np.ndarray] = []
        payload_size:int = 0
        write_back:List[Tuple[str, np.ndarray, int]] = []
        infos:List[object] = list(layout.values()) if layout else []
        for index, value in enumerate(args):
            info:object = infos[index] if index < len(infos) else None
            type_str:str = str(getattr(info, "type_str", "") or "")
            is_pointer:bool = ("*" in type_str) if type_str else isinstance(value, np.ndarray)
            name:str = str(getattr(info, "name", "") or f"arg{index}")
            if is_pointer:
                original:np.ndarray = value if isinstance(value, np.ndarray) else np.asarray(value)
                array:np.ndarray = np.ascontiguousarray(original)
                nbytes:int = int(array.nbytes)
                needs_read_back:bool = bool(getattr(info, "need_read_back", True)) \
                    if info is not None else True
                descriptors.append({
                    "kind": "ptr", "offset": payload_size, "nbytes": nbytes,
                    "dtype": str(array.dtype), "write_back": needs_read_back,
                    "name": name,
                })
                arrays.append(array)
                payload_size += nbytes
                if needs_read_back:
                    write_back.append((name, original, nbytes))
            else:
                bits:int = _scalar_bits(type_str)
                is_float:bool = type_str.replace(" ", "").lower() in ("float", "double")
                if is_float:
                    packed:bytes = struct.pack("<f" if bits <= 32 else "<d", float(_number(value)))
                    scalar_value:int = int.from_bytes(packed, "little")
                else:
                    scalar_value = int(_number(value)) & ((1 << bits) - 1)
                descriptors.append({"kind": "scalar", "value": scalar_value, "bits": bits})
        sock:socket.socket = self._connect()
        try:
            send_header(sock, {"op": "launch", "kernel": kernel, "args": descriptors},
                        payload_size)
            for array in arrays:
                raw = memoryview(array).cast("B")
                if len(raw):
                    send_payload(sock, [raw], len(raw))
            reply, returned_size = recv_header(sock)
            self._read_back(sock, reply, returned_size, write_back)
        except (OSError, ProtocolError) as error:
            self.close()
            raise ZynqClientError(f"Zynq board launch failed: {error}") from None
        if not reply.get("ok", False):
            raise ZynqClientError(f"Zynq board refused 'launch': "
                                  f"{reply.get('error', 'no reason given')}")
        return None

    @staticmethod
    def _read_back(sock:socket.socket, reply:Dict[str, object], returned_size:int,
                   write_back:List[Tuple[str, np.ndarray, int]]) -> None:
        """Stream the write-back reply straight into the caller's arrays, in blocks."""
        if not bool(reply.get("ok", False)) or returned_size == 0:
            # An error reply carries a short/empty payload: drain it so the socket
            # framing stays aligned for the next request on the same connection.
            if returned_size:
                recv_payload(sock, returned_size, lambda _c, _o: None)
            return
        expected:int = sum(nbytes for _name, _array, nbytes in write_back)
        if returned_size != expected:
            recv_payload(sock, returned_size, lambda _c, _o: None)
            raise ProtocolError(
                f"the Zynq board returned {returned_size} write-back bytes, expected "
                f"{expected}")
        state:Dict[str, int] = {"index": 0, "offset": 0}
        # A non-contiguous caller array cannot be filled in place through a flat view,
        # so it collects its bytes and is assigned once at the end; a contiguous array
        # is filled straight from each block.
        staged:Dict[int, bytearray] = {}

        def sink(chunk:bytes, _payload_offset:int)->None:
            view = memoryview(chunk)
            while view:
                index:int = state["index"]
                if index >= len(write_back):
                    raise ProtocolError(
                        f"the Zynq board returned more write-back bytes than expected "
                        f"(after array '{write_back[-1][0] if write_back else ''}')")
                name, array, nbytes = write_back[index]
                remaining:int = nbytes - state["offset"]
                take:int = min(len(view), remaining)
                if array.flags.c_contiguous:
                    flat = array.reshape(-1).view(np.uint8)
                    flat[state["offset"]:state["offset"] + take] = np.frombuffer(
                        view[:take], dtype=np.uint8)
                else:
                    buffer = staged.setdefault(index, bytearray())
                    buffer.extend(view[:take])
                state["offset"] += take
                view = view[take:]
                if state["offset"] == nbytes:
                    if index in staged:
                        array[...] = np.frombuffer(
                            bytes(staged.pop(index)), dtype=array.dtype).reshape(array.shape)
                    state["index"] += 1
                    state["offset"] = 0

        try:
            recv_payload(sock, returned_size, sink)
        except ProtocolError as error:
            current:str = (write_back[state["index"]][0]
                           if state["index"] < len(write_back) else "the write-back")
            raise ProtocolError(
                f"write-back transfer failed for array '{current}' at byte offset "
                f"{state['offset']}: {error}") from None


def parse_target(value:str)->Optional[Tuple[str, int]]:
    """Parse a `host:port` target string (what `device.connect()` takes); None when empty."""
    text:str = (value or "").strip()
    if not text:
        return None
    host, sep, port_text = text.rpartition(":")
    if not sep or not host or not port_text.strip().isdigit():
        raise ValueError(
            f"the board address must be spelled host:port (for example "
            f"192.168.1.50:9000), got {value!r}")
    return host.strip(), int(port_text)


__all__ = ["ZynqClient", "ZynqClientError", "parse_target"]
