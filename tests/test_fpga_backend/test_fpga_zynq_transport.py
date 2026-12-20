"""Track D Zynq transport fixes (D10) and the bitstream TCL wiring (D11)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ._helpers import _compiled_source  # noqa: F401  (kept for shared fixtures)


class _FakeMmio:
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


def test_board_writes_a_64_bit_scalar_into_two_control_words() -> None:
    """A 64-bit scalar occupies two consecutive control registers, low word first."""
    from pygpgpu.fpga.zynq.agent import Board
    from pygpgpu.fpga.zynq.register_map import RegisterMap

    class _Board(Board):
        def register_map(self, kernel: str) -> RegisterMap:
            return RegisterMap(bundles={"control": {"AP_CTRL": 0}},
                               scalar_offsets=[0x10], pointer_offsets=[],
                               scalar_words=[2])

    control = _FakeMmio()
    board = _Board(control, _FakeMmio(), _FakeMmio())
    original = control.write32

    def write32(offset: int, value: int) -> None:
        original(offset, value)
        if offset == 0 and (value & 1):
            original(0, 2)

    control.write32 = write32  # type: ignore[assignment]
    value = 0x1122334455667788
    board.run("k", [{"kind": "scalar", "value": value, "bits": 64}], b"")
    assert control.words[0x10] == 0x55667788
    assert control.words[0x14] == 0x11223344


def test_register_map_merges_a_wide_scalars_words_into_one_slot() -> None:
    from pygpgpu.fpga.zynq.register_map import parse_hw_header

    header = """\
// control
#define X_CONTROL_ADDR_AP_CTRL 0x00
#define X_CONTROL_ADDR_GIE 0x04
#define X_CONTROL_ADDR_IER 0x08
#define X_CONTROL_ADDR_ISR 0x0c
#define X_CONTROL_ADDR_SCALE_DATA 0x10
#define X_CONTROL_ADDR_SCALE_DATA_1 0x14
#define X_CONTROL_ADDR_FLAG_DATA 0x18
// control_r
#define X_CONTROL_R_ADDR_A_DATA 0x10
"""
    regs = parse_hw_header(header)
    assert regs.scalar_offsets == [0x10, 0x18]
    assert regs.scalar_words == [2, 1]


def test_streaming_launch_round_trips_through_ddr() -> None:
    """The client streams the payload and the agent writes DDR as blocks arrive."""
    from pygpgpu.fpga.zynq.agent import Agent, Board
    from pygpgpu.fpga.zynq.host import ZynqClient
    from pygpgpu.fpga.zynq.register_map import RegisterMap

    class _Board(Board):
        def register_map(self, kernel: str) -> RegisterMap:
            return RegisterMap(bundles={"control": {"AP_CTRL": 0}},
                               scalar_offsets=[], pointer_offsets=[0x10, 0x1c])

    control = _FakeMmio()
    ddr = _FakeMmio(0x400000)
    board = _Board(control, _FakeMmio(), ddr)
    original = control.write32

    def write32(offset: int, value: int) -> None:
        original(offset, value)
        if offset == 0 and (value & 1):
            original(0, 2)

    control.write32 = write32  # type: ignore[assignment]
    agent = Agent(board, kernels=["k"], host="127.0.0.1", port=0)
    agent.start()
    try:
        client = ZynqClient("127.0.0.1", agent.port, timeout=5.0)
        payload = np.arange(1024, dtype=np.float32)
        out = np.zeros(1024, dtype=np.float32)
        layout = {"a": _varinfo("a", "float*"), "out": _varinfo("out", "float*")}
        client.launch("k", [payload, out], layout=layout)
        # The board's kernel wrote nothing, so the read-back returns the uploaded `out`
        # bytes (zeros); the streamed payload landed in DDR at the descriptor offsets.
        assert np.array_equal(out, np.zeros(1024, dtype=np.float32))
        assert bytes(ddr.memory[:payload.nbytes]) == payload.tobytes()
    finally:
        agent.stop()


def _varinfo(name: str, type_str: str, flags: object = None) -> object:
    from pygpgpu.constants import KernelFlags
    from pygpgpu.opencl.driver import (
        cl_kernel_arg_access_qualifier,
        cl_kernel_arg_address_qualifier,
        cl_kernel_arg_type_qualifier,
    )
    from pygpgpu.opencl.oop.program_info import VarInfo

    return VarInfo(
        name, type_str, (),
        cl_kernel_arg_address_qualifier.CL_KERNEL_ARG_ADDRESS_GLOBAL
        if "*" in type_str else cl_kernel_arg_address_qualifier.CL_KERNEL_ARG_ADDRESS_PRIVATE,
        cl_kernel_arg_access_qualifier.CL_KERNEL_ARG_ACCESS_READ_WRITE,
        cl_kernel_arg_type_qualifier(0),
        flags if flags is not None else (KernelFlags.Readed | KernelFlags.Writed))


def test_kernel_digest_mismatch_redeploys(tmp_path, monkeypatch) -> None:
    """When the agent serves a kernel under the same C name with a different `.xo`
    digest, the runtime redeploys instead of launching the stale bitstream."""
    from pygpgpu.fpga.oop import runtime as runtime_module
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.zynq import deployment as deploy_module
    from pygpgpu.fpga.zynq.agent import Agent
    from pygpgpu.fpga.zynq.register_map import RegisterMap

    class _Board:
        map_path = ""

        def register_map(self, kernel: str) -> RegisterMap:
            return RegisterMap(bundles={}, scalar_offsets=[], pointer_offsets=[])

        def run(self, kernel, args, payload, timeout=60.0):
            return b""

    agent = Agent(_Board(), kernels=["k"], host="127.0.0.1", port=0)
    agent.digests = {"k": "stale-digest"}  # type: ignore[attr-defined]
    agent.start()
    deployed: List[str] = []

    def fake_ensure(device, kernel_name, xo_path):
        deployed.append(kernel_name)
        agent.digests = {"k": "fresh-digest"}  # type: ignore[attr-defined]

    monkeypatch.setattr(deploy_module, "ensure_kernel", fake_ensure)
    xo = tmp_path / "k.xo"
    xo.write_bytes(b"fresh artifact bytes")
    try:
        device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
        device.connect(f"127.0.0.1:{agent.port}")
        runtime = runtime_module.Runtime(device)
        device._runtime = runtime
        runtime.launch(str(xo), "k", [], layout={})
        assert deployed == ["k"]
    finally:
        agent.stop()


def test_build_cache_key_includes_tcl_digest_and_vivado_version(tmp_path) -> None:
    from pygpgpu.fpga.zynq import build_cache

    outdir = tmp_path / "out"
    outdir.mkdir()
    bit = outdir / "k.bit"
    bit.write_text("bit", encoding="utf-8")
    build_cache.write_build_marker(str(outdir), "k", "xo1", "part", "board", "tcl1",
                                   "2024.1", {"BITSTREAM": str(bit),
                                              "CONTROL_BASE": "0x1",
                                              "CONTROL_R_BASE": "0x2"})
    assert build_cache.cached_build(str(outdir), "k", "xo1", "part", "board",
                                    "tcl1", "2024.1") is not None
    # A TCL edit or a Vivado version change invalidates the cached bitstream.
    assert build_cache.cached_build(str(outdir), "k", "xo1", "part", "board",
                                    "tcl2", "2024.1") is None
    assert build_cache.cached_build(str(outdir), "k", "xo1", "part", "board",
                                    "tcl1", "2024.2") is None


def test_hls_compiler_digest_covers_full_platform_path_and_vpp_version(tmp_path) -> None:
    import os

    from pygpgpu.fpga.oop import toolchain as toolchain_module
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.oop.toolchain import HlsCompiler

    source = tmp_path / "k.cpp"
    source.write_text('HLS_KERNEL_TOP(k)(float* a) {}\n', encoding="utf-8")
    first = Device("p", str(tmp_path / "a" / "p.xpfm"), str(tmp_path))
    second = Device("p", str(tmp_path / "b" / "p.xpfm"), str(tmp_path))
    versions = toolchain_module._VPP_VERSIONS
    versions.clear()
    try:
        digest_a = HlsCompiler(str(source), first)._digest()
        digest_b = HlsCompiler(str(source), second)._digest()
        assert digest_a != digest_b
        vpp = os.path.join(str(tmp_path), "bin", "v++.bat" if os.name == "nt" else "v++")
        versions[vpp] = "2023.1"
        digest_v1 = HlsCompiler(str(source), first)._digest()
        versions[vpp] = "2024.2"
        digest_v2 = HlsCompiler(str(source), first)._digest()
        assert digest_v1 != digest_v2
    finally:
        versions.clear()


def test_build_tcl_wires_interconnects_and_every_m_axi_port() -> None:
    from pygpgpu.fpga.zynq import deployment

    tcl = open(deployment._BUILD_TCL, encoding="utf-8").read()
    assert "axi_interconnect" in tcl
    assert "axi_ctrl" in tcl and "axi_mem" in tcl
    assert "s_axi_control" in tcl and "s_axi_control_r" in tcl
    assert "m_axi_*" in tcl and "foreach" in tcl
    assert "S_AXI_HP0" in tcl
    assert "ADDR_MAP=" in tcl and "M_AXI_PORTS=" in tcl


def test_agent_files_include_every_module_the_board_imports() -> None:
    """The pushed agent file list must cover what `agent.py` imports at module load:
    `mmio.py` moved the MMIO seam out of `agent.py`, and a board that did not receive it
    would fail to start the agent with ImportError."""
    from pygpgpu.fpga.zynq import version

    assert "mmio.py" in version.AGENT_FILES
    assert "protocol.py" in version.AGENT_FILES and "agent.py" in version.AGENT_FILES
    # Every relative import in the agent modules names a file in AGENT_FILES.
    import ast
    import os

    directory = os.path.dirname(os.path.abspath(version.__file__))
    pushed = set(version.AGENT_FILES)
    for name in version.AGENT_FILES:
        tree = ast.parse(open(os.path.join(directory, name), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                module_file = node.module.split(".")[0] + ".py"
                assert module_file in pushed, f"{name} imports {module_file}, not pushed"
