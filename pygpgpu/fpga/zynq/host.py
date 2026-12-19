"""The host-side client that talks to a Zynq board agent over TCP.

`ZynqClient` is what the fpga backend's `Runtime` uses when the device was attached to a
board with `device.connect("host:port")`, instead of the XRT PCIe path. It converts one
launch's arguments to
the wire protocol:

* a pointer argument (a numpy array) becomes a payload slice plus a ``ptr`` descriptor
  (`offset`, `nbytes`, `write_back`);
* a scalar becomes a ``scalar`` descriptor (`value`, `bits`, taken from the declared C
  type);
* the reply payload is the concatenation of the write-back arrays' bytes, which the
  client copies back into the caller's arrays in place.

The full protocol lives in ``protocol.py``; the board side is ``agent.py``.
"""
from __future__ import annotations

import socket
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .protocol import ProtocolError, recv_message, send_message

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
            self._agent_version = None

    def _request(self, header:Dict[str, object], payload:bytes = b""
                 )->Tuple[Dict[str, object], bytes]:
        sock:socket.socket = self._connect()
        try:
            send_message(sock, header, payload)
            reply, out = recv_message(sock)
        except (OSError, ProtocolError) as error:
            self.close()
            raise ZynqClientError(f"Zynq board request failed: {error}") from None
        if not reply.get("ok", False):
            raise ZynqClientError(f"Zynq board refused {header.get('op')!r}: "
                                  f"{reply.get('error', 'no reason given')}")
        return reply, out

    # ---- protocol operations ----------------------------------------------

    def hello(self)->Dict[str, object]:
        reply, _ = self._request({"op": "hello"})
        kernels:object = reply.get("kernels", [])
        self._kernels = [str(name) for name in kernels] if isinstance(kernels, list) else []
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
        """
        descriptors:List[Dict[str, object]] = []
        payload_parts:List[bytes] = []
        payload_size:int = 0
        write_back:List[Tuple[np.ndarray, int]] = []
        infos:List[object] = list(layout.values()) if layout else []
        for index, value in enumerate(args):
            info:object = infos[index] if index < len(infos) else None
            type_str:str = str(getattr(info, "type_str", "") or "")
            is_pointer:bool = ("*" in type_str) if type_str else isinstance(value, np.ndarray)
            if is_pointer:
                array:np.ndarray = np.ascontiguousarray(value)
                raw:bytes = array.tobytes()
                needs_read_back:bool = bool(getattr(info, "need_read_back", True)) \
                    if info is not None else True
                descriptors.append({
                    "kind": "ptr", "offset": payload_size, "nbytes": len(raw),
                    "dtype": str(array.dtype), "write_back": needs_read_back,
                })
                payload_parts.append(raw)
                payload_size += len(raw)
                if needs_read_back:
                    write_back.append((array, len(raw)))
            else:
                bits:int = _scalar_bits(type_str)
                is_float:bool = type_str.replace(" ", "").lower() in ("float", "double")
                if is_float:
                    packed:bytes = struct.pack("<f" if bits <= 32 else "<d", float(_number(value)))
                    scalar_value:int = int.from_bytes(packed, "little")
                else:
                    scalar_value = int(_number(value)) & ((1 << bits) - 1)
                descriptors.append({"kind": "scalar", "value": scalar_value, "bits": bits})
        _reply, returned = self._request(
            {"op": "launch", "kernel": kernel, "args": descriptors}, b"".join(payload_parts))
        cursor:int = 0
        for array, nbytes in write_back:
            chunk:bytes = returned[cursor:cursor + nbytes]
            cursor += nbytes
            if len(chunk) == nbytes and nbytes:
                view:np.ndarray = np.frombuffer(chunk, dtype=array.dtype)
                array[...] = view.reshape(array.shape)
        return None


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
