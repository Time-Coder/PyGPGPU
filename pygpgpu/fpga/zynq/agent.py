"""The board-side agent for a Zynq: AXI-Lite control + DDR scratch, spoken over TCP.

Runs on the Zynq-7020's Linux (ARM PS). The FPGA fabric (PL) holds the HLS kernel:

* the kernel's ``s_axilite`` bundles are mapped into the PS address space
  (``control`` at one base, ``control_r`` -- the pointer base-address registers -- at
  another);
* the kernel's ``m_axi`` ports reach PS DDR through an AXI port (HP0), so a buffer is
  just bytes in a DDR scratch region at a physical address the agent knows.

For one ``launch`` message the agent

1. copies each pointer argument's payload into the DDR scratch region (a contiguous
   placement, one after another);
2. writes each pointer argument's 64-bit DDR address into its ``control_r`` register
   (low word, high word);
3. writes each scalar argument into its ``control`` data register;
4. writes ``AP_CTRL`` with ap_start (bit 0, preserving the auto-restart bit 7) and polls
   ``AP_CTRL`` until ap_done (bit 1) is set;
5. sends back the bytes of the arguments flagged ``write_back``, in argument order.

The agent itself is a plain socket server; the memory access is through an ``Mmio``
object so tests can run the whole protocol against an in-memory fake with no Zynq.
"""
from __future__ import annotations

import mmap
import socket
import struct
import threading
import time
from typing import Dict, List, Optional, Tuple

from .protocol import ProtocolError, recv_message, send_message
from .register_map import RegisterMap

_WORD = struct.Struct("<I")
_AP_START = 0x01
_AP_DONE = 0x02
_AP_AUTO_RESTART = 0x80


class LaunchError(RuntimeError):
    """The kernel start or wait failed on the board."""


def _as_int(value:object, default:int = 0)->int:
    """Narrow a JSON-decoded value to an int (the descriptor fields arrive untyped)."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return default
    return default


def _as_float(value:object, default:float = 0.0)->float:
    """Narrow a JSON-decoded value to a float."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


class Mmio:
    """32-bit word access to an MMIO region (overridden by tests with a fake)."""

    def read32(self, offset:int)->int:  # pragma: no cover - interface
        raise NotImplementedError

    def write32(self, offset:int, value:int)->None:  # pragma: no cover - interface
        raise NotImplementedError

    def write_bytes(self, offset:int, data:bytes)->None:  # pragma: no cover
        raise NotImplementedError

    def read_bytes(self, offset:int, size:int)->bytes:  # pragma: no cover
        raise NotImplementedError


class DevMemIo(Mmio):
    """An MMIO region viewed through ``/dev/mem`` (the Zynq Linux path)."""

    def __init__(self, path:str, base:int, size:int)->None:
        self._file = open(path, "r+b")  # noqa: SIM115 - kept open for the mapping's life
        self._map = mmap.mmap(self._file.fileno(), size, offset=base)
        self._size = size

    def _check(self, offset:int, size:int)->None:
        if offset < 0 or offset + size > self._size:
            raise ValueError(f"offset {offset:#x}+{size} outside the {self._size:#x}-byte region")

    def read32(self, offset:int)->int:
        self._check(offset, 4)
        return _WORD.unpack_from(self._map, offset)[0]

    def write32(self, offset:int, value:int)->None:
        self._check(offset, 4)
        self._map[offset:offset + 4] = _WORD.pack(value & 0xFFFFFFFF)

    def write_bytes(self, offset:int, data:bytes)->None:
        self._check(offset, len(data))
        self._map[offset:offset + len(data)] = data

    def read_bytes(self, offset:int, size:int)->bytes:
        self._check(offset, size)
        return bytes(self._map[offset:offset + size])

    def close(self)->None:
        self._map.close()
        self._file.close()


class Board:
    """The board state one agent answers from: the two AXI-Lite windows and scratch DDR."""

    def __init__(self, control:Mmio, control_r:Mmio, ddr:Mmio,
                 map_path:str = "")->None:
        self.control:Mmio = control
        self.control_r:Mmio = control_r
        self.ddr:Mmio = ddr
        self.map_path:str = map_path
        self._maps:Dict[str, tuple] = {}   # kernel -> (mtime_key, RegisterMap)

    def register_map(self, kernel:str)->RegisterMap:
        """The register map for a kernel (read from the `.xo` named by the board config)."""
        from .register_map import read_register_map  # noqa: PLC0415 - lazy
        import os
        import json
        # The build script writes `<map_dir>/<kernel>.json` with `scalar_offsets` and
        # `pointer_offsets` (and `ap_ctrl`); a `.xo` path also works.
        directory:str = self.map_path
        candidate:str = os.path.join(directory, kernel + ".json") if directory else ""
        if candidate and os.path.isfile(candidate):
            # Cached by mtime: a launch reads no file in the steady state.
            key:float = os.path.getmtime(candidate)
            cached = self._maps.get(kernel)
            if cached is not None and cached[0] == key:
                return cached[1]
            with open(candidate, "r", encoding="utf-8") as handle:
                data:object = json.load(handle)
            if isinstance(data, dict):
                loaded_map:RegisterMap = RegisterMap(
                    bundles=data.get("bundles", {}) if isinstance(data.get("bundles"), dict) else {},
                    scalar_offsets=[int(x) for x in data.get("scalar_offsets", [])],
                    pointer_offsets=[int(x) for x in data.get("pointer_offsets", [])])
                self._maps[kernel] = (key, loaded_map)
                return loaded_map
        if directory and os.path.isfile(directory):
            loaded:Optional[RegisterMap] = read_register_map(directory)
            if loaded is not None:
                return loaded
        raise LaunchError(f"no register map for kernel '{kernel}' (looked in {directory!r})")

    def run(self, kernel:str, args:List[Dict[str, object]], payload:bytes,
            timeout:float = 60.0)->bytes:
        """Execute one kernel launch; returns the write-back payload."""
        regs:RegisterMap = self.register_map(kernel)
        scalar_offsets:List[int] = regs.scalar_offsets
        pointer_offsets:List[int] = regs.pointer_offsets
        scalar_index:int = 0
        pointer_index:int = 0
        ddr_cursor:int = 0
        write_backs:List[Tuple[int, int, int]] = []   # (ddr_offset, offset_in_payload, nbytes)
        for descriptor in args:
            kind:object = descriptor.get("kind")
            if kind == "ptr":
                nbytes:int = _as_int(descriptor.get("nbytes", 0))
                payload_offset:int = _as_int(descriptor.get("offset", 0))
                if pointer_index >= len(pointer_offsets):
                    raise LaunchError("more pointer arguments than the register map has")
                register:int = pointer_offsets[pointer_index]
                pointer_index += 1
                if nbytes:
                    self.ddr.write_bytes(ddr_cursor, payload[payload_offset:payload_offset + nbytes])
                self._write64(self.control_r, register, ddr_cursor)
                if bool(descriptor.get("write_back", False)):
                    write_backs.append((ddr_cursor, payload_offset, nbytes))
                ddr_cursor += nbytes
            elif kind == "scalar":
                if scalar_index >= len(scalar_offsets):
                    raise LaunchError("more scalar arguments than the register map has")
                register = scalar_offsets[scalar_index]
                scalar_index += 1
                bits:int = _as_int(descriptor.get("bits", 32), 32)
                self.control.write32(register, _as_int(descriptor.get("value", 0)) & ((1 << bits) - 1))
            else:
                raise LaunchError(f"unknown argument kind {kind!r}")
        ap_ctrl:int = regs.ap_ctrl_offset()
        current:int = self.control.read32(ap_ctrl)
        self.control.write32(ap_ctrl, (current & _AP_AUTO_RESTART) | _AP_START)
        deadline:float = time.monotonic() + float(timeout)
        spins:int = 0
        while True:
            status:int = self.control.read32(ap_ctrl)
            if status & _AP_DONE:
                break
            if time.monotonic() > deadline:
                raise LaunchError(f"kernel '{kernel}' did not finish in {timeout}s")
            # Spin tightly first: a short kernel sets ap_done within microseconds and a
            # sleep here would dominate the launch; back off to a short sleep for long runs.
            spins += 1
            if spins > 2000:
                time.sleep(0.0005)
        chunks:List[bytes] = []
        for ddr_offset, _payload_offset, nbytes in write_backs:
            chunks.append(self.ddr.read_bytes(ddr_offset, nbytes) if nbytes else b"")
        return b"".join(chunks)

    @staticmethod
    def _write64(region:Mmio, offset:int, value:int)->None:
        region.write32(offset, value & 0xFFFFFFFF)
        region.write32(offset + 4, (value >> 32) & 0xFFFFFFFF)


class Agent:
    """The TCP server: one connection, request/reply, `hello` and `launch`."""

    def __init__(self, board:Board, kernels:Optional[List[str]] = None,
                 host:str = "0.0.0.0", port:int = 9000,
                 name:str = "zynq")->None:
        self.board:Board = board
        self.kernels:Optional[List[str]] = kernels
        self.host:str = host
        self.port:int = port
        self.name:str = name
        self._server:Optional[socket.socket] = None
        self._thread:Optional[threading.Thread] = None
        self._stop = threading.Event()

    def _known_kernels(self)->List[str]:
        if self.kernels is not None:
            return list(self.kernels)
        import os
        if os.path.isdir(self.board.map_path):
            return sorted(os.path.splitext(name)[0]
                          for name in os.listdir(self.board.map_path)
                          if name.endswith(".json"))
        return []

    def handle(self, header:Dict[str, object], payload:bytes
               )->Tuple[Dict[str, object], bytes]:
        """Answer one request (the testable half: no sockets involved)."""
        operation:object = header.get("op")
        if operation == "hello":
            from .version import agent_fingerprint
            return {"ok": True, "board": self.name, "kernels": self._known_kernels(),
                    "agent_version": agent_fingerprint()}, b""
        if operation == "launch":
            kernel:str = str(header.get("kernel", ""))
            args:object = header.get("args", [])
            if not isinstance(args, list):
                return {"ok": False, "error": "args must be a list"}, b""
            try:
                out:bytes = self.board.run(kernel, args, payload,
                                           timeout=_as_float(header.get("timeout", 60.0), 60.0))
            except Exception as error:  # noqa: BLE001 - reported to the host
                return {"ok": False, "error": f"{type(error).__name__}: {error}"}, b""
            return {"ok": True}, out
        return {"ok": False, "error": f"unknown op {operation!r}"}, b""

    def serve_client(self, conn:socket.socket)->None:
        with conn:
            while not self._stop.is_set():
                try:
                    header, payload = recv_message(conn)
                except (ConnectionError, OSError):
                    return
                except ProtocolError as error:
                    try:
                        send_message(conn, {"ok": False, "error": str(error)})
                    except OSError:
                        return
                    continue
                reply, out_ = self.handle(header, payload)
                send_message(conn, reply, out_)

    def start(self)->None:
        """Listen on `host:port` and serve connections in a background thread."""
        server:socket.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        server.listen(5)
        self._server = server
        self.port = server.getsockname()[1]

        def _loop()->None:
            server.settimeout(0.2)
            while not self._stop.is_set():
                try:
                    conn, _address = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    return
                threading.Thread(target=self.serve_client, args=(conn,), daemon=True).start()

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self)->None:
        self._stop.set()
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass


__all__ = ["LaunchError", "Mmio", "DevMemIo", "Board", "Agent"]
