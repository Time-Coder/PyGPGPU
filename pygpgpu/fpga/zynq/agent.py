"""The board-side agent for a Zynq: AXI-Lite control + DDR scratch, spoken over TCP.

Runs on the Zynq-7020's Linux (ARM PS). The FPGA fabric (PL) holds the HLS kernel:

* the kernel's ``s_axilite`` bundles are mapped into the PS address space
  (``control`` at one base, ``control_r`` -- the pointer base-address registers -- at
  another);
* the kernel's ``m_axi`` ports reach PS DDR through an AXI port (HP0), so a buffer is
  just bytes in a DDR scratch region at a physical address the agent knows.

For one ``launch`` message the agent

1. streams each pointer argument's payload into the DDR scratch region (a contiguous
   placement, one after another) as the blocks arrive;
2. writes each pointer argument's 64-bit DDR address into its ``control_r`` register
   (low word, high word);
3. writes each scalar argument into its ``control`` data register(s) -- ``ceil(bits/32)``
   consecutive words, low word first, so a 64-bit ``long``/``double`` reaches the
   kernel intact;
4. writes ``AP_CTRL`` with ap_start (bit 0, preserving the auto-restart bit 7) and polls
   ``AP_CTRL`` until ap_done (bit 1) is set;
5. streams back the bytes of the arguments flagged ``write_back``, in argument order,
   in 8 MiB blocks.

The agent itself is a plain socket server; the memory access is through an ``Mmio``
object so tests can run the whole protocol against an in-memory fake with no Zynq.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from .mmio import DevMemIo, Mmio, as_float, as_int
from .protocol import (
    ProtocolError,
    STREAM_CHUNK_BYTES,
    recv_header,
    recv_payload_bytes,
    send_all,
    send_header,
)
from .register_map import RegisterMap

_AP_START = 0x01
_AP_DONE = 0x02
_AP_AUTO_RESTART = 0x80

# The short spellings the module used before the MMIO seam moved to mmio.py.
_as_int = as_int
_as_float = as_float


class LaunchError(RuntimeError):
    """The kernel start or wait failed on the board."""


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
        # The build script writes `<map_dir>/<kernel>.json` with `scalar_offsets`,
        # `scalar_words` and `pointer_offsets`; a `.xo` path also works.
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
                scalar_offsets:List[int] = [int(x) for x in data.get("scalar_offsets", [])]
                scalar_words:object = data.get("scalar_words")
                loaded_map:RegisterMap = RegisterMap(
                    bundles=data.get("bundles", {}) if isinstance(data.get("bundles"), dict) else {},
                    scalar_offsets=scalar_offsets,
                    pointer_offsets=[int(x) for x in data.get("pointer_offsets", [])],
                    scalar_words=([int(x) for x in scalar_words]
                                  if isinstance(scalar_words, list)
                                  else [1] * len(scalar_offsets)))
                self._maps[kernel] = (key, loaded_map)
                return loaded_map
        if directory and os.path.isfile(directory):
            loaded:Optional[RegisterMap] = read_register_map(directory)
            if loaded is not None:
                return loaded
        raise LaunchError(f"no register map for kernel '{kernel}' (looked in {directory!r})")

    def kernel_digests(self)->Dict[str, str]:
        """The `.xo` digest recorded per kernel in the map directory's `<kernel>.json`."""
        digests:Dict[str, str] = {}
        directory:str = self.map_path
        if not directory or not os.path.isdir(directory):
            return digests
        for name in sorted(os.listdir(directory)):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(directory, name), "r", encoding="utf-8") as handle:
                    data:object = json.load(handle)
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and isinstance(data.get("xo_digest"), str):
                digests[os.path.splitext(name)[0]] = str(data["xo_digest"])
        return digests

    def _write_scalar(self, register:int, value:int, bits:int, words:int) -> None:
        """Write one scalar into `ceil(bits/32)` consecutive control words, low first."""
        word_count:int = max(1, min(words, -(-max(bits, 1) // 32)))
        masked:int = value & ((1 << (32 * word_count)) - 1)
        for index in range(word_count):
            self.control.write32(register + 4 * index, (masked >> (32 * index)) & 0xFFFFFFFF)

    def _publish_descriptors(self, kernel:str, args:List[Dict[str, object]],
                             regs:RegisterMap)->List[Tuple[int, int, int]]:
        """Write the control/control_r registers from the descriptors; return write-backs.

        A pointer argument is placed in DDR at the payload offset its descriptor carries
        (the host streams the payload as one contiguous placement, so that offset is the
        DDR address), and its 64-bit address goes into the next `control_r` register. A
        scalar goes into its `control` register(s). The write-back entries are
        `(ddr_offset, payload_offset, nbytes)`.
        """
        scalar_offsets:List[int] = regs.scalar_offsets
        scalar_words:List[int] = regs.scalar_words
        pointer_offsets:List[int] = regs.pointer_offsets
        scalar_index:int = 0
        pointer_index:int = 0
        write_backs:List[Tuple[int, int, int]] = []
        for descriptor in args:
            kind:object = descriptor.get("kind")
            if kind == "ptr":
                nbytes:int = _as_int(descriptor.get("nbytes", 0))
                payload_offset:int = _as_int(descriptor.get("offset", 0))
                if pointer_index >= len(pointer_offsets):
                    raise LaunchError("more pointer arguments than the register map has")
                register:int = pointer_offsets[pointer_index]
                pointer_index += 1
                self._write64(self.control_r, register, payload_offset)
                if bool(descriptor.get("write_back", False)):
                    write_backs.append((payload_offset, payload_offset, nbytes))
            elif kind == "scalar":
                if scalar_index >= len(scalar_offsets):
                    raise LaunchError("more scalar arguments than the register map has")
                register = scalar_offsets[scalar_index]
                words:int = scalar_words[scalar_index] if scalar_index < len(scalar_words) else 1
                scalar_index += 1
                bits:int = _as_int(descriptor.get("bits", 32), 32)
                self._write_scalar(register, _as_int(descriptor.get("value", 0)), bits, words)
            else:
                raise LaunchError(f"unknown argument kind {kind!r}")
        return write_backs

    def _run_kernel(self, kernel:str, regs:RegisterMap, timeout:float) -> None:
        """Start the kernel and poll AP_DONE."""
        ap_ctrl:int = regs.ap_ctrl_offset()
        current:int = self.control.read32(ap_ctrl)
        self.control.write32(ap_ctrl, (current & _AP_AUTO_RESTART) | _AP_START)
        deadline:float = time.monotonic() + float(timeout)
        spins:int = 0
        while True:
            status:int = self.control.read32(ap_ctrl)
            if status & _AP_DONE:
                return
            if time.monotonic() > deadline:
                raise LaunchError(f"kernel '{kernel}' did not finish in {timeout}s")
            # Spin tightly first: a short kernel sets ap_done within microseconds and a
            # sleep here would dominate the launch; back off to a short sleep for long runs.
            spins += 1
            if spins > 2000:
                time.sleep(0.0005)

    def run(self, kernel:str, args:List[Dict[str, object]], payload:bytes,
            timeout:float = 60.0)->bytes:
        """Execute one kernel launch against an in-memory payload; returns the write-back."""
        regs:RegisterMap = self.register_map(kernel)
        write_backs:List[Tuple[int, int, int]] = self._publish_descriptors(kernel, args, regs)
        for descriptor in args:
            if descriptor.get("kind") != "ptr":
                continue
            nbytes:int = _as_int(descriptor.get("nbytes", 0))
            payload_offset:int = _as_int(descriptor.get("offset", 0))
            if nbytes:
                self.ddr.write_bytes(payload_offset,
                                     payload[payload_offset:payload_offset + nbytes])
        self._run_kernel(kernel, regs, timeout)
        chunks:List[bytes] = []
        for ddr_offset, _payload_offset, nbytes in write_backs:
            chunks.append(self.ddr.read_bytes(ddr_offset, nbytes) if nbytes else b"")
        return b"".join(chunks)

    def run_stream(self, kernel:str, args:List[Dict[str, object]],
                   read_block:Callable[[int], bytes], timeout:float = 60.0) -> List[Tuple[int, int]]:
        """Execute one kernel launch reading its payload from the socket in blocks.

        The payload is one contiguous placement in DDR starting at offset 0 (the host
        streams every pointer argument in descriptor order), so each block lands at the
        byte offset it arrived at and is never held whole. Returns the write-back
        regions `(ddr_offset, nbytes)` so the caller can stream each one back as it is
        read from DDR.
        """
        regs:RegisterMap = self.register_map(kernel)
        write_backs:List[Tuple[int, int, int]] = self._publish_descriptors(kernel, args, regs)
        total:int = 0
        for descriptor in args:
            if descriptor.get("kind") == "ptr":
                total = max(total, _as_int(descriptor.get("offset", 0))
                            + _as_int(descriptor.get("nbytes", 0)))
        cursor:int = 0
        while cursor < total:
            block:bytes = read_block(min(total - cursor, STREAM_CHUNK_BYTES))
            try:
                self.ddr.write_bytes(cursor, block)
            except Exception as error:  # noqa: BLE001 - name the array and offset
                name:str = self._array_at(args, cursor)
                raise LaunchError(
                    f"DDR write failed for array '{name}' at byte offset {cursor} "
                    f"(block {len(block)} bytes): {error}") from None
            cursor += len(block)
        self._run_kernel(kernel, regs, timeout)
        return [(ddr_offset, nbytes) for ddr_offset, _payload_offset, nbytes in write_backs]

    @staticmethod
    def _array_at(args:List[Dict[str, object]], offset:int)->str:
        """The pointer argument whose payload range covers `offset` (for error messages)."""
        for descriptor in args:
            if descriptor.get("kind") != "ptr":
                continue
            start:int = _as_int(descriptor.get("offset", 0))
            end:int = start + _as_int(descriptor.get("nbytes", 0))
            if start <= offset < end:
                name = descriptor.get("name")
                return str(name) if isinstance(name, str) and name else f"ptr@{start}"
        return f"ptr@{offset}"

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
        if os.path.isdir(self.board.map_path):
            return sorted(os.path.splitext(name)[0]
                          for name in os.listdir(self.board.map_path)
                          if name.endswith(".json"))
        return []

    def _kernel_digests(self)->Dict[str, str]:
        """The `.xo` digest per kernel: from the board's map files, or the test list."""
        digests:Dict[str, str] = {}
        try:
            digests.update(self.board.kernel_digests())
        except Exception:  # noqa: BLE001 - a test board may carry no digest files
            pass
        overrides = getattr(self, "digests", None)
        if isinstance(overrides, dict):
            digests.update({str(k): str(v) for k, v in overrides.items()})
        return digests

    def handle(self, header:Dict[str, object], payload:bytes
               )->Tuple[Dict[str, object], bytes]:
        """Answer one request (the testable half: no sockets involved)."""
        operation:object = header.get("op")
        if operation == "hello":
            from .version import agent_fingerprint
            return {"ok": True, "board": self.name, "kernels": self._known_kernels(),
                    "kernel_digests": self._kernel_digests(),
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

    def _stream_launch(self, conn:socket.socket, header:Dict[str, object],
                       payload_size:int) -> bool:
        """Serve a streamed `launch`; False when the connection cannot continue."""
        kernel:str = str(header.get("kernel", ""))
        args:object = header.get("args", [])
        if not isinstance(args, list):
            send_header(conn, {"ok": False, "error": "args must be a list"}, 0)
            return True
        try:
            remaining:int = payload_size

            def read_block(size:int) -> bytes:
                nonlocal remaining
                block:bytes = conn.recv(min(size, remaining)) if remaining else b""
                if not block:
                    raise ConnectionError(
                        f"the host connection closed while sending the launch payload "
                        f"({remaining} of {payload_size} bytes missing)")
                remaining -= len(block)
                return block

            streamer = getattr(self.board, "run_stream", None)
            if streamer is None:
                # A board double (tests) that only implements the whole-payload `run`:
                # collect the payload in blocks and answer with its byte reply.
                collected:List[bytes] = []
                while remaining > 0:
                    collected.append(read_block(min(remaining, STREAM_CHUNK_BYTES)))
                out:bytes = self.board.run(
                    kernel, args, b"".join(collected),
                    timeout=_as_float(header.get("timeout", 60.0), 60.0))
                send_header(conn, {"ok": True}, len(out))
                if out:
                    send_all(conn, out)
                return True
            write_backs:List[Tuple[int, int]] = streamer(
                kernel, args, read_block,
                timeout=_as_float(header.get("timeout", 60.0), 60.0))
            # Drain any payload bytes the board did not consume (descriptor offsets may
            # skip or reorder regions): the framing must stay aligned.
            while remaining > 0:
                leftover:bytes = read_block(min(remaining, STREAM_CHUNK_BYTES))
                remaining -= len(leftover)
            total:int = sum(nbytes for _offset, nbytes in write_backs)
            send_header(conn, {"ok": True}, total)
            for ddr_offset, nbytes in write_backs:
                sent:int = 0
                while sent < nbytes:
                    size:int = min(STREAM_CHUNK_BYTES, nbytes - sent)
                    send_all(conn, self.board.ddr.read_bytes(ddr_offset + sent, size))
                    sent += size
            return True
        except (ConnectionError, OSError, ProtocolError):
            return False
        except Exception as error:  # noqa: BLE001 - reported to the host
            try:
                send_header(conn, {"ok": False, "error": f"{type(error).__name__}: {error}"}, 0)
            except OSError:
                return False
            return True

    def serve_client(self, conn:socket.socket)->None:
        with conn:
            while not self._stop.is_set():
                try:
                    header, payload_size = recv_header(conn)
                except (ConnectionError, OSError):
                    return
                except ProtocolError as error:
                    try:
                        send_header(conn, {"ok": False, "error": str(error)}, 0)
                    except OSError:
                        return
                    continue
                if header.get("op") == "launch":
                    if not self._stream_launch(conn, header, payload_size):
                        return
                    continue
                payload:bytes = recv_payload_bytes(conn, payload_size)
                reply, out_ = self.handle(header, payload)
                send_header(conn, reply, len(out_))
                if out_:
                    send_all(conn, out_)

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
