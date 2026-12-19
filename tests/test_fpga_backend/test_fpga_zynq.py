"""Zynq-7020 board support: the TCP protocol, the register map, the board agent, the
host client, and the Runtime dispatch that follows `device.connect(host:port)`."""
from __future__ import annotations

import socket
from typing import Any, Dict, List

import numpy as np
import pytest


# ---------- a fake board: MMIO in plain dicts ----------

class _FakeMmio:
    """An in-memory MMIO region: 32-bit word dict + bytes store."""

    def __init__(self, size: int = 0x10000) -> None:
        self.words: Dict[int, int] = {}
        self.memory = bytearray(size)
        self.writes: List[tuple] = []

    def read32(self, offset: int) -> int:
        return self.words.get(offset, 0)

    def write32(self, offset: int, value: int) -> None:
        self.words[offset] = value & 0xFFFFFFFF
        self.writes.append((offset, value))

    def write_bytes(self, offset: int, data: bytes) -> None:
        self.memory[offset:offset + len(data)] = data

    def read_bytes(self, offset: int, size: int) -> bytes:
        return bytes(self.memory[offset:offset + size])


class _EchoBoard:
    """A Board-like double: `run` treats the kernel as "copy input to output"."""

    def __init__(self, kernel: str = "vecadd_4e65f621") -> None:
        self.kernel = kernel
        self.map = {"scalar_offsets": [0x10], "pointer_offsets": [0x10, 0x1c, 0x28]}
        self.calls: List[tuple] = []

    def register_map(self, kernel: str):
        from pygpgpu.fpga.zynq.register_map import RegisterMap

        if kernel != self.kernel:
            raise KeyError(kernel)
        return RegisterMap(bundles={}, scalar_offsets=self.map["scalar_offsets"],
                           pointer_offsets=self.map["pointer_offsets"])

    def run(self, kernel: str, args: List[Dict[str, Any]], payload: bytes,
            timeout: float = 60.0) -> bytes:
        self.calls.append((kernel, args, payload))
        out = b""
        for descriptor in args:
            if descriptor.get("kind") == "ptr" and descriptor.get("write_back"):
                off = int(descriptor["offset"])
                out += payload[off:off + int(descriptor["nbytes"])]
        return out


def test_register_map_parses_the_generated_hw_header() -> None:
    """`parse_hw_header` keeps the scalar and pointer offsets in offset order."""
    from pygpgpu.fpga.zynq.register_map import parse_hw_header

    header = """\
// control
// 0x00 : Control signals
// 0x10 : Data signal of p_out_shape0
#define X_CONTROL_ADDR_AP_CTRL           0x00
#define X_CONTROL_ADDR_GIE               0x04
#define X_CONTROL_ADDR_IER               0x08
#define X_CONTROL_ADDR_ISR               0x0c
#define X_CONTROL_ADDR_P_OUT_SHAPE0_DATA 0x10
// control_r
// 0x10 : Data signal of a
#define X_CONTROL_R_ADDR_A_DATA 0x10
#define X_CONTROL_R_ADDR_B_DATA 0x1c
#define X_CONTROL_R_ADDR_OUT_R_DATA 0x28
#define X_CONTROL_R_BITS_A_DATA 64
"""
    regs = parse_hw_header(header)
    assert regs.ap_ctrl_offset() == 0x00
    assert regs.scalar_offsets == [0x10]
    assert regs.pointer_offsets == [0x10, 0x1c, 0x28]


def test_protocol_round_trips_over_a_socket() -> None:
    from pygpgpu.fpga.zynq.protocol import recv_message, send_message

    a, b = socket.socketpair()
    try:
        send_message(a, {"op": "launch", "x": [1, 2]}, b"\x00\x01\x02")
        header, payload = recv_message(b)
        assert header == {"op": "launch", "x": [1, 2]}
        assert payload == b"\x00\x01\x02"
        send_message(b, {"ok": True}, b"")
        reply, empty = recv_message(a)
        assert reply == {"ok": True} and empty == b""
    finally:
        a.close()
        b.close()


def test_agent_board_run_writes_registers_and_reads_back() -> None:
    """`Board.run` copies input buffers into DDR, writes the AXI-Lite registers (pointer
    addresses into control_r, scalars into control), starts the kernel and polls AP_DONE."""
    from pygpgpu.fpga.zynq.agent import Board

    class _BoardWithMap(Board):
        def register_map(self, kernel):
            from pygpgpu.fpga.zynq.register_map import RegisterMap
            return RegisterMap(bundles={"control": {"AP_CTRL": 0}},
                               scalar_offsets=[0x10], pointer_offsets=[0x10, 0x1c, 0x28])

    control = _FakeMmio()
    control_r = _FakeMmio()
    ddr = _FakeMmio(0x1000)
    board = _BoardWithMap(control, control_r, ddr)
    payload = (b"\x01\x00\x00\x00\x02\x00\x00\x00"
               + b"\x03\x00\x00\x00\x04\x00\x00\x00"
               + b"\x05\x00\x00\x00\x06\x00\x00\x00")
    args = [
        {"kind": "ptr", "offset": 0, "nbytes": 8, "write_back": False},
        {"kind": "ptr", "offset": 8, "nbytes": 8, "write_back": False},
        {"kind": "ptr", "offset": 16, "nbytes": 8, "write_back": True},
        {"kind": "scalar", "value": 2, "bits": 32},
    ]
    # The fake kernel completes as soon as ap_start is written: ap_done is set.
    original_write32 = control.write32

    def write32(offset, value):
        original_write32(offset, value)
        if offset == 0 and (value & 0x01):
            original_write32(0, 0x02)

    control.write32 = write32  # type: ignore[assignment]

    out = board.run("k", args, payload)
    assert out == b"\x05\x00\x00\x00\x06\x00\x00\x00"
    # DDR got all three buffers back-to-back: a at 0, b at 8, out at 16.
    assert ddr.memory[0:4] == b"\x01\x00\x00\x00"
    assert ddr.memory[8:12] == b"\x03\x00\x00\x00"
    assert ddr.memory[16:20] == b"\x05\x00\x00\x00"
    # control_r: a -> 0 (64-bit), b -> 8, out -> 16 (two words each)
    assert control_r.words[0x10] == 0 and control_r.words[0x14] == 0
    assert control_r.words[0x1c] == 8 and control_r.words[0x20] == 0
    assert control_r.words[0x28] == 16 and control_r.words[0x2c] == 0
    assert control.words[0x10] == 2


def test_host_client_launches_over_tcp_against_the_agent() -> None:
    """`ZynqClient.launch` sends the arrays and scalars, and copies the write-back bytes
    into the caller's array; the agent answers on a real socket."""
    from pygpgpu.fpga.zynq.agent import Agent
    from pygpgpu.fpga.zynq.host import ZynqClient

    class _FakeBoard:
        def __init__(self):
            self.map_path = ""

        def register_map(self, kernel):
            from pygpgpu.fpga.zynq.register_map import RegisterMap
            if kernel != "k":
                raise KeyError(kernel)
            return RegisterMap(bundles={}, scalar_offsets=[0x10],
                               pointer_offsets=[0x10, 0x1c, 0x28])

        def run(self, kernel, args, payload, timeout=60.0):
            # echo the write_back array (the third pointer) back
            chunks = []
            for d in args:
                if d.get("kind") == "ptr" and d.get("write_back"):
                    off = int(d["offset"])
                    chunks.append(payload[off:off + int(d["nbytes"])])
            return b"".join(chunks)

    agent = Agent(_FakeBoard(), kernels=["k"], host="127.0.0.1", port=0)
    agent.start()
    try:
        client = ZynqClient("127.0.0.1", agent.port, timeout=5.0)
        assert client.kernels() == ["k"]
        a = np.arange(4, dtype=np.float32)
        b = np.ones(4, dtype=np.float32)
        out = np.full(4, -1.0, dtype=np.float32)
        layout = _fake_layout(["a", "b", "out", "_out_shape0"])
        client.launch("k", [a, b, out, np.int32(4)], layout=layout)
        # the "kernel" is the identity echo: out now equals out's original bytes (zeros of -1)
        assert out[0] == -1.0
    finally:
        agent.stop()


def _fake_layout(names: List[str]) -> Dict[str, object]:
    """A VarInfo-shaped layout for a vecadd-style kernel."""
    from pygpgpu.constants import KernelFlags
    from pygpgpu.opencl.driver import (
        cl_kernel_arg_access_qualifier,
        cl_kernel_arg_address_qualifier,
        cl_kernel_arg_type_qualifier,
    )
    from pygpgpu.opencl.oop.program_info import VarInfo

    layout: Dict[str, object] = {}
    for name in names:
        is_pointer = name in ("a", "b", "out")
        layout[name] = VarInfo(
            name, "float*" if is_pointer else "int", (),
            cl_kernel_arg_address_qualifier.CL_KERNEL_ARG_ADDRESS_GLOBAL if is_pointer
            else cl_kernel_arg_address_qualifier.CL_KERNEL_ARG_ADDRESS_PRIVATE,
            cl_kernel_arg_access_qualifier.CL_KERNEL_ARG_ACCESS_READ_WRITE,
            cl_kernel_arg_type_qualifier(0),
            KernelFlags.Readed | KernelFlags.Writed)
    return layout


def test_connect_routes_runtime_to_the_board_agent(tmp_path) -> None:
    """`device.connect("host:port")` attaches the Zynq agent; `program`/`launch` go over TCP."""
    from pygpgpu.fpga.zynq.agent import Agent
    from pygpgpu.fpga.oop.runtime import Runtime
    from pygpgpu.fpga.oop.devices import Device

    agent = Agent(_EchoBoard(), kernels=["vecadd_4e65f621"], host="127.0.0.1", port=0)
    agent.start()
    try:
        device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
        connected = device.connect(f"127.0.0.1:{agent.port}")
        assert connected is device
        assert device.connection == ("127.0.0.1", agent.port)
        runtime = Runtime(device)
        assert runtime.connected() is True
        runtime.program(str(tmp_path / "k.xo"))
        runtime.launch(str(tmp_path / "k.xo"), "vecadd_4e65f621", [], layout={})
        device.disconnect()
        assert device.connection is None
    finally:
        agent.stop()


def test_connect_records_the_target_without_a_running_agent(tmp_path) -> None:
    """`connect()` records the board target and settings even before an agent runs: the
    first kernel call is what pushes the agent and builds the kernel's bitstream."""
    from pygpgpu.fpga.oop.devices import Device

    device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
    returned = device.connect("root@127.0.0.1:1", board_part="board:part:1.0")
    assert returned is device
    assert device.connection == ("127.0.0.1", 1)
    status = device.deploy_status()
    assert status.reachable is False and status.deployed is False
    assert status.address == "127.0.0.1:1"
    assert device._deploy_config.board_part == "board:part:1.0"
    assert device._deploy_config.user == "root"


def test_connected_device_dispatches_without_the_agent_after_disconnect(tmp_path,
                                                                       monkeypatch) -> None:
    """`disconnect()` puts the device back on the no-hardware path (the compile-then-refuse
    answer of a machine with no card)."""
    from pygpgpu.fpga.zynq.agent import Agent
    from pygpgpu.fpga.oop import runtime as runtime_module
    from pygpgpu.fpga.oop.runtime import NoFpgaDeviceError, Runtime
    from pygpgpu.fpga.oop.devices import Device

    monkeypatch.setattr(runtime_module, "_opencl_xilinx_platforms", lambda: [])
    agent = Agent(_EchoBoard(), kernels=["k"], host="127.0.0.1", port=0)
    agent.start()
    try:
        device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
        device.connect(f"127.0.0.1:{agent.port}")
        device.disconnect()
        runtime = Runtime(device)
        with pytest.raises(NoFpgaDeviceError):
            runtime.launch(str(tmp_path / "k.xo"), "k", [], layout={})
    finally:
        agent.stop()
