"""The Zynq deployment layer: `device.deploy()` (board-level one-time setup) and the
per-kernel `ensure_kernel` a kernel call triggers when the agent lacks the kernel."""
from __future__ import annotations

import zipfile
from typing import Any, Dict, List

import pytest


def _hw_header() -> str:
    return """\
// control
#define X_CONTROL_ADDR_AP_CTRL 0x00
#define X_CONTROL_ADDR_GIE 0x04
#define X_CONTROL_ADDR_IER 0x08
#define X_CONTROL_ADDR_ISR 0x0c
#define X_CONTROL_ADDR_P_OUT_SHAPE0_DATA 0x10
// control_r
#define X_CONTROL_R_ADDR_A_DATA 0x10
#define X_CONTROL_R_ADDR_B_DATA 0x1c
#define X_CONTROL_R_ADDR_OUT_R_DATA 0x28
"""


def _make_xo(path: Any) -> str:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("drivers/k_v1_0/src/xk_hw.h", _hw_header())
    return str(path)


def test_deploy_pushes_the_agent_and_attaches_the_device(tmp_path, monkeypatch) -> None:
    from pygpgpu.fpga.zynq import deployment as deploy_module
    from pygpgpu.fpga.zynq.agent import Agent
    from pygpgpu.fpga.zynq.register_map import RegisterMap

    class _Board:
        map_path = ""

        def register_map(self, kernel):
            return RegisterMap(bundles={}, scalar_offsets=[0x10], pointer_offsets=[0x10])

        def run(self, kernel, args, payload, timeout=60.0):
            return b""

    agent = Agent(_Board(), kernels=["k"], host="127.0.0.1", port=0)
    agent.start()
    calls: List[List[str]] = []

    def fake_run(argv, timeout=3600.0):
        calls.append(list(argv))
        return 0, "Python 3.11.0\n"

    monkeypatch.setattr(deploy_module, "_run", fake_run)
    try:
        from pygpgpu.fpga.oop.devices import Device

        device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
        # force=True: push even though the running agent is already current
        returned = device.deploy(f"root@127.0.0.1:{agent.port}", board_part="board:part:1.0",
                                 force=True)
        assert returned is device
        assert device.connection == ("127.0.0.1", agent.port)
        # ssh: remote dirs + python3 check; scp: the agent files
        assert "ssh" in calls[0][0]
        assert "mkdir -p /root/pygpgpu_agent" in calls[0][-1] and "python3 -V" in calls[0][-1]
        assert "scp" in calls[1][0]
        copied = [part.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for part in calls[1][1:-1]]
        assert "agent.py" in copied and "agent_main.py" in copied
        assert calls[1][-1].endswith("/root/pygpgpu_agent/")
        # settings recorded on the device for the per-kernel step
        config = device._deploy_config
        assert config.board_part == "board:part:1.0"
        assert config.user == "root"
    finally:
        agent.stop()


def test_deploy_skips_a_current_agent_and_status_reports_it(tmp_path, monkeypatch) -> None:
    """A board whose agent already reports this checkout's digest is not copied again;
    `deploy_status()` tells the same facts without deploying."""
    from pygpgpu.fpga.zynq import deployment as deploy_module
    from pygpgpu.fpga.zynq.agent import Agent
    from pygpgpu.fpga.zynq.register_map import RegisterMap

    class _Board:
        map_path = ""

        def register_map(self, kernel):
            return RegisterMap(bundles={}, scalar_offsets=[0x10], pointer_offsets=[0x10])

        def run(self, kernel, args, payload, timeout=60.0):
            return b""

    agent = Agent(_Board(), kernels=["efx"], host="127.0.0.1", port=0)
    agent.start()
    calls: List[List[str]] = []

    def fake_run(argv, timeout=3600.0):
        calls.append(list(argv))
        return 0, "Python 3.11.0\n"

    monkeypatch.setattr(deploy_module, "_run", fake_run)
    try:
        from pygpgpu.fpga.oop.devices import Device

        device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
        assert device.deploy_status().reachable is False
        assert device.deploy_status().deployed is False
        device.deploy(f"127.0.0.1:{agent.port}", board_part="board:part:1.0")
        # the agent's hello already carried the current digest: no ssh/scp
        assert calls == []
        status = device.deploy_status()
        assert status.reachable is True
        assert status.agent_current is True
        assert status.deployed is True
        assert status.kernels == ["efx"]
        from pygpgpu.fpga.zynq.version import agent_fingerprint

        assert status.agent_version == agent_fingerprint()
        # stale agent (different digest in its hello) -> deploy() pushes again
        original_handle = agent.handle

        def stale_handle(header, payload):
            reply, out = original_handle(header, payload)
            if header.get("op") == "hello":
                reply = dict(reply)
                reply["agent_version"] = "olddigest"
            return reply, out

        monkeypatch.setattr(agent, "handle", stale_handle)
        device.deploy(f"127.0.0.1:{agent.port}", board_part="board:part:1.0")
        assert calls and "ssh" in calls[0][0]
    finally:
        agent.stop()


def test_deploy_status_on_an_unconnected_device() -> None:
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.zynq.deployment import DeployStatus

    device = Device("xc7z020", None, "/tmp", part="xc7z020")
    status = device.deploy_status()
    assert isinstance(status, DeployStatus)
    assert status.reachable is False and status.deployed is False
    assert status.address is None


def test_ensure_kernel_builds_flashes_and_restarts_the_agent(tmp_path, monkeypatch) -> None:
    from pygpgpu.fpga.zynq import deployment as deploy_module
    from pygpgpu.fpga.zynq.agent import Agent
    from pygpgpu.fpga.zynq.register_map import RegisterMap

    class _Board:
        map_path = ""

        def register_map(self, kernel):
            return RegisterMap(bundles={}, scalar_offsets=[0x10], pointer_offsets=[0x10])

        def run(self, kernel, args, payload, timeout=60.0):
            return b""

    calls: List[List[str]] = []

    def fake_run(argv, timeout=3600.0):
        calls.append(list(argv))
        if "vivado-fake" in argv[0]:
            outdir = argv[argv.index("-tclargs") + 3]
            with open(f"{outdir}/k.bit", "w", encoding="utf-8") as handle:
                handle.write("bit")
            return 0, (f"CONTROL_BASE=0x40000000\nCONTROL_R_BASE=0x40010000\n"
                       f"BITSTREAM={outdir}/k.bit\n")
        return 0, "ok\n"

    monkeypatch.setattr(deploy_module, "_run", fake_run)
    from pygpgpu.fpga.oop.devices import Device

    xo = _make_xo(tmp_path / "k.xo")
    device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
    agent = Agent(_Board(), kernels=["k"], host="127.0.0.1", port=0)
    agent.start()
    try:
        device.deploy(f"127.0.0.1:{agent.port}", board_part="board:part:1.0",
                      vivado="vivado-fake", xsdb="xsdb-fake", outdir=str(tmp_path / "out"))
        calls.clear()
        deploy_module.ensure_kernel(device, "vecadd_aa", xo)
        # vivado: tclargs = <part> <xo> <outdir> <board_part>
        vivado_call = calls[0]
        assert "vivado-fake" in vivado_call[0]
        args = vivado_call[vivado_call.index("-tclargs") + 1:]
        assert args[0] == "xc7z020" and args[1] == xo
        assert args[3] == "board:part:1.0"
        # xsdb: flash the bitstream printed by the build
        assert calls[1][0] == "xsdb-fake" and "fpga -file" in calls[1][2]
        assert "k.bit" in calls[1][2]
        # scp: the kernel's register map json
        assert "scp" in calls[2][0] and calls[2][-1].endswith("/root/pygpgpu_agent/maps/")
        assert calls[2][-2].endswith("vecadd_aa.json")
        # ssh: restart the agent with the control bases from the build
        restart = calls[3][-1]
        assert "agent_main" in restart and "--control 0x40000000" in restart
        assert "--control-r 0x40010000" in restart
        # A second ensure for the same .xo/part reuses the built bitstream: only the
        # flash, the map copy and the agent restart run (no Vivado).
        calls.clear()
        deploy_module.ensure_kernel(device, "vecadd_aa", xo)
        assert all("vivado-fake" not in call[0] for call in calls)
        assert calls[0][0] == "xsdb-fake"
        assert "fpga -file" in calls[0][2]
    finally:
        agent.stop()


def test_ensure_kernel_refuses_without_connect(tmp_path) -> None:
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.zynq.deployment import DeployError, ensure_kernel

    device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
    with pytest.raises(DeployError) as caught:
        ensure_kernel(device, "vecadd_aa", str(tmp_path / "k.xo"))
    assert "connect" in str(caught.value)


def test_runtime_launch_deploys_a_kernel_the_agent_lacks(tmp_path, monkeypatch) -> None:
    """A kernel call whose kernel the agent does not serve triggers `ensure_kernel`
    (the per-kernel deploy) and then launches."""
    from pygpgpu.fpga.oop import runtime as runtime_module
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.zynq import deployment as deploy_module
    from pygpgpu.fpga.zynq.agent import Agent
    from pygpgpu.fpga.zynq.register_map import RegisterMap

    served: Dict[str, Any] = {"kernels": ["other"]}

    class _Board:
        map_path = ""

        def register_map(self, kernel):
            return RegisterMap(bundles={}, scalar_offsets=[0x10], pointer_offsets=[0x10])

        def run(self, kernel, args, payload, timeout=60.0):
            return b""

    agent = Agent(_Board(), kernels=None, host="127.0.0.1", port=0)
    # Agent._known_kernels(): kernels None + no map dir -> []. Answer from the dict instead.
    monkeypatch.setattr(agent, "_known_kernels", lambda: list(served["kernels"]))
    agent.start()
    deployed: List[str] = []

    def fake_ensure(device, kernel_name, xo_path):
        deployed.append(kernel_name)
        served["kernels"].append(kernel_name)

    monkeypatch.setattr(deploy_module, "ensure_kernel", fake_ensure)
    try:
        device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
        device.connect(f"127.0.0.1:{agent.port}")
        runtime_device = runtime_module.Runtime(device)
        device._runtime = runtime_device
        runtime_device.launch(str(tmp_path / "k.xo"), "vecadd_aa", [], layout={})
        assert deployed == ["vecadd_aa"]
    finally:
        agent.stop()


def _free_port() -> int:
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def test_first_kernel_call_pushes_the_agent_when_none_is_running(tmp_path, monkeypatch) -> None:
    """`device.connect(address, board_part=...)` is all the caller does: the first kernel's
    `ensure_kernel` pushes the agent over SSH (no agent is running yet), then builds/flashes."""
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.zynq import deployment as deploy_module

    calls: List[List[str]] = []

    def fake_run(argv, timeout=3600.0):
        calls.append(list(argv))
        if "vivado-fake" in argv[0]:
            outdir = argv[argv.index("-tclargs") + 3]
            with open(f"{outdir}/k.bit", "w", encoding="utf-8") as handle:
                handle.write("bit")
            return 0, (f"CONTROL_BASE=0x40000000\nCONTROL_R_BASE=0x40010000\n"
                       f"BITSTREAM={outdir}/k.bit\n")
        return 0, "ok\n"

    monkeypatch.setattr(deploy_module, "_run", fake_run)
    xo = _make_xo(tmp_path / "k.xo")
    device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
    device.connect(f"root@127.0.0.1:{_free_port()}", board_part="board:part:1.0",
                   vivado="vivado-fake", xsdb="xsdb-fake", outdir=str(tmp_path / "out"))
    deploy_module.ensure_kernel(device, "vecadd_aa", xo)
    # ssh (mkdir + python3 -V) then scp (agent files), before the Vivado build.
    assert "ssh" in calls[0][0] and "python3 -V" in calls[0][-1]
    assert "scp" in calls[1][0]
    assert any("vivado-fake" in call[0] for call in calls)
    assert any("xsdb-fake" in call[0] for call in calls)


def test_kind_is_an_enum_naming_the_transport(tmp_path) -> None:
    from pygpgpu.fpga import Kind
    from pygpgpu.fpga.oop.devices import Device

    assert Kind.LINUX_AGENT.value == "linux-agent"
    assert "zynq" not in Kind.LINUX_AGENT.value   # transport only: no board family in the name
    assert Kind.parse("linux-agent", "kind") is Kind.LINUX_AGENT
    assert Kind.parse("LINUX_AGENT", "kind") is Kind.LINUX_AGENT
    assert Kind.parse(Kind.LINUX_AGENT, "kind") is Kind.LINUX_AGENT
    device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
    device.connect("root@127.0.0.1:9000", kind=Kind.LINUX_AGENT)
    assert device._deploy_config.kind is Kind.LINUX_AGENT
    device.connect("root@127.0.0.1:9000")   # default kind
    assert device._deploy_config.kind is Kind.LINUX_AGENT
    with pytest.raises(ValueError) as caught:
        device.connect("root@127.0.0.1:9000", kind="not-a-kind")
    assert "kind" in str(caught.value).lower()
    # the planned transports are declared in the enum; only linux-agent is implemented
    values = {member.value for member in Kind}
    assert {"linux-agent", "xrt", "pcie-dma", "softcore-agent", "jtag-bridge"} <= values
    for member in (Kind.XRT, Kind.PCIE_DMA, Kind.SOFTCORE_AGENT, Kind.JTAG_BRIDGE):
        with pytest.raises(NotImplementedError) as missing:
            device.connect("root@127.0.0.1:9000", kind=member)
        assert member.value in str(missing.value)


def test_default_kind_follows_the_part_family(tmp_path) -> None:
    """A part with a hard processor (Zynq-7000, Zynq UltraScale+, Versal) defaults to the
    Linux agent; a pure PL part such as `xc7a200t` cannot run that agent and defaults to
    the JTAG bridge. An explicit `kind` always wins."""
    from pygpgpu.fpga import Kind, default_kind_for
    from pygpgpu.fpga.oop.devices import Device

    assert default_kind_for("xc7z020") is Kind.LINUX_AGENT
    assert default_kind_for("xc7z020clg400-1") is Kind.LINUX_AGENT
    assert default_kind_for("xczu3eg") is Kind.LINUX_AGENT
    assert default_kind_for("xcvc1902") is Kind.LINUX_AGENT
    assert default_kind_for("xc7a200t") is Kind.JTAG_BRIDGE
    assert default_kind_for("xc7k325t") is Kind.JTAG_BRIDGE
    assert default_kind_for("xc7s25") is Kind.JTAG_BRIDGE
    assert default_kind_for(None) is Kind.LINUX_AGENT
    assert default_kind_for("unknown_part") is Kind.LINUX_AGENT

    zynq = Device("xc7z020", None, str(tmp_path), part="xc7z020")
    artix = Device("xc7a200t", None, str(tmp_path), part="xc7a200t")
    assert zynq.default_kind is Kind.LINUX_AGENT
    assert artix.default_kind is Kind.JTAG_BRIDGE

    # A Zynq with no explicit kind still gets the Linux agent config.
    zynq.connect("root@127.0.0.1:9000")
    assert zynq._deploy_config.kind is Kind.LINUX_AGENT
    # An Artix part has no agent to push: its default kind is the unimplemented JTAG
    # bridge, so connect() refuses naming the kind and the implemented alternative.
    with pytest.raises(NotImplementedError) as refused:
        artix.connect("root@127.0.0.1:9000")
    assert "jtag-bridge" in str(refused.value)
    assert "linux-agent" in str(refused.value)
    # An explicit kind still overrides the part's default.
    artix.connect("root@127.0.0.1:9000", kind=Kind.LINUX_AGENT)
    assert artix._deploy_config.kind is Kind.LINUX_AGENT


def test_connect_accepts_a_custom_build_tcl(tmp_path, monkeypatch) -> None:
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.zynq import deployment as deploy_module

    calls: List[List[str]] = []

    def fake_run(argv, timeout=3600.0):
        calls.append(list(argv))
        if "vivado-fake" in argv[0]:
            outdir = argv[argv.index("-tclargs") + 3]
            with open(f"{outdir}/k.bit", "w", encoding="utf-8") as handle:
                handle.write("bit")
            return 0, (f"CONTROL_BASE=0x40000000\nCONTROL_R_BASE=0x40010000\n"
                       f"BITSTREAM={outdir}/k.bit\n")
        return 0, "ok\n"

    monkeypatch.setattr(deploy_module, "_run", fake_run)
    xo = _make_xo(tmp_path / "k.xo")
    device = Device("xc7z020", None, str(tmp_path), part="xc7z020")
    device.connect(f"root@127.0.0.1:{_free_port()}", board_part="board:part:1.0",
                   vivado="vivado-fake", xsdb="xsdb-fake", outdir=str(tmp_path / "out"),
                   build_tcl="my_board.tcl")
    deploy_module.ensure_kernel(device, "vecadd_aa", xo)
    vivado_call = next(call for call in calls if "vivado-fake" in call[0])
    assert vivado_call[vivado_call.index("-source") + 1] == "my_board.tcl"
