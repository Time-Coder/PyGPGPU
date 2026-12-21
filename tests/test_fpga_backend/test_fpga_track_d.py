"""Track D host-side codegen fixes: the `_hls_count` launch argument (D2), the serial
return claim (D3), the post-compile ABI check and read-back flags (D12)."""
from __future__ import annotations

import zipfile
from typing import Any, Dict, List

import numpy as np
import pytest

import pygpgpu
from pygpgpu.kernel.decorator import PyKernel
from pygpgpu.kernel import source_paths

from ._helpers import _compiled_source, vecadd


# ---------- D2: the hidden `_hls_count` launch argument ----------

def _launch_recorder(monkeypatch: Any, tmp_path: Any) -> Dict[str, List[object]]:
    """Stub the Vitis compile with a program whose kernels record their launch args."""
    import pygpgpu.fpga.oop.program as program_module

    monkeypatch.setattr(PyKernel, "_cache_dir",
                        lambda self, backend: str(tmp_path / backend))
    monkeypatch.setattr(source_paths, "cache_root",
                        lambda source_file, backend: str(tmp_path / backend))
    recorded: Dict[str, List[object]] = {}

    class _Recorder:
        def __init__(self) -> None:
            self._args: Dict[str, object] = {}

        def __call__(self, *values: object) -> object:
            recorded["args"] = list(values)
            return None

        def __getitem__(self, item: object) -> object:
            return self

    class _KernelTable(dict):
        def __getitem__(self, key: str) -> object:
            return _Recorder()

    class StubProgram:
        def __init__(self, file_name: str, device: object = None) -> None:
            self.source = open(file_name, encoding="utf-8").read()

        @property
        def kernels(self) -> Dict[str, object]:
            return _KernelTable()

        def set_written_names(self, names: object) -> None:
            return None

    monkeypatch.setattr(program_module, "Program", StubProgram)
    return recorded


def _launch_count(function: Any, args: List[object], tmp_path: Any, monkeypatch: Any,
                  bracket: Any = None, **decorator_args: Any) -> int:
    """The `_hls_count` value the real launch path computes for one call."""
    recorded = _launch_recorder(monkeypatch, tmp_path)
    kernel_object = pygpgpu.kernel(function, **decorator_args)
    global_size = local_size = None
    if bracket is not None:
        blocks, threads = bracket
        global_size, local_size = (blocks * threads,), (threads,)
    kernel_object._invoke(None, tuple(args), "fpga", None, global_size, local_size)
    return int(recorded["args"][-1])  # type: ignore[arg-type]


def domain_range_n(a, out, n):
    for i in range(n):
        out[i] = a[i]


def domain_range_8(a, out):
    for i in range(8):
        out[i] = a[i]


def domain_ndindex(a, out):
    for y, x in np.ndindex(2, 3):
        out[y, x] = a[y, x]


def domain_gid(a, out):
    i = pygpgpu.get_global_id(0)
    if i < out.shape[0]:
        out[i] = a[i]


def domain_enumerate(a, out):
    for k, v in enumerate([1.0, 2.0, 3.0]):
        out[k] = v


@pytest.mark.parametrize("function,args,decorator_args,expected", [
    (vecadd, [np.zeros(8, np.float32)] * 3, {}, 8),
    (domain_range_n, [np.zeros(8, np.float32), np.zeros(8, np.float32), np.int32(8)], {}, 8),
    (domain_range_8, [np.zeros(8, np.float32), np.zeros(8, np.float32)], {}, 8),
    (domain_ndindex, [np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32)], {}, 6),
    (domain_enumerate, [np.zeros(3, np.float32), np.zeros(3, np.float32)], {}, 3),
    (domain_gid, [np.zeros(8, np.float32), np.zeros(8, np.float32)], {"domain": "out"}, 8),
], ids=["vecadd", "range_n", "range_8", "ndindex", "enumerate", "gid_domain"])
def test_hls_count_is_the_loop_extent_product_or_declared_domain(
        function: Any, args: List[object], decorator_args: Dict[str, Any], expected: int,
        tmp_path: Any, monkeypatch: Any) -> None:
    assert _launch_count(function, args, tmp_path, monkeypatch, **decorator_args) == expected


def test_hls_count_uses_the_bracket_total_for_a_gid_body(tmp_path, monkeypatch) -> None:
    """A bracket on a gid-style fpga kernel is its work-item total, not ignored."""
    args = [np.zeros(8, np.float32), np.zeros(8, np.float32)]
    assert _launch_count(domain_gid, args, tmp_path, monkeypatch, bracket=(1, 8)) == 8


def test_bracket_smaller_than_the_magic_loop_domain_is_refused(tmp_path, monkeypatch) -> None:
    """The GPU coverage rule still applies on fpga: a bracket that under-covers the loop
    is refused with ValueError."""
    args = [np.zeros(8, np.float32), np.zeros(8, np.float32)]
    with pytest.raises(ValueError) as caught:
        _launch_count(domain_range_8, args, tmp_path, monkeypatch, bracket=(1, 4))
    assert "cover" in str(caught.value) or "never be visited" in str(caught.value)


def test_compiled_hls_top_declares_hls_count_last(tmp_path, monkeypatch) -> None:
    """The hidden `_hls_count` is the top's last parameter, after the shape extents."""
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.oop.toolchain import HlsCompiler

    source = _compiled_source(vecadd, [np.zeros(8, np.float32)] * 3, tmp_path, monkeypatch)
    source_path = tmp_path / "vecadd.cpp"
    source_path.write_text(source, encoding="utf-8")
    compiler = HlsCompiler(str(source_path), Device("p", None, "/vitis"))
    params = compiler._parse_signature(compiler.top_name())
    assert params[-1][0] == "_hls_count"
    assert params[-1][1] == "int"


# ---------- D3: serial return claim ----------

def return_body(a, out):
    for i in range(a.shape[0]):
        if a[i] > 0:
            return a[i]
        out[i] = a[i]


def test_return_claim_is_a_plain_check_and_set_on_hls(tmp_path, monkeypatch) -> None:
    source = _compiled_source(return_body,
                              [np.zeros(8, np.float32), np.zeros(8, np.float32)],
                              tmp_path, monkeypatch)
    assert "atomic_cmpxchg" not in source
    assert "__global" not in source
    assert "if (_ret_claim[0] == 0)" in source
    assert "_ret_claim[0] = 1;" in source


# ---------- D12: ABI check and read-back flags ----------

def _make_xo(path: Any, hw_header: str = "", component_xml: str = "") -> str:
    with zipfile.ZipFile(path, "w") as archive:
        if hw_header:
            archive.writestr("drivers/k_v1_0/src/xk_hw.h", hw_header)
        if component_xml:
            archive.writestr("component.xml", component_xml)
    return str(path)


def test_abi_check_accepts_a_matching_artifact_and_refuses_a_mismatch(tmp_path) -> None:
    from pygpgpu.fpga.oop.abi_check import AbiMismatchError, check_artifact

    header = """\
// control
#define X_CONTROL_ADDR_AP_CTRL 0x00
#define X_CONTROL_ADDR_GIE 0x04
#define X_CONTROL_ADDR_IER 0x08
#define X_CONTROL_ADDR_ISR 0x0c
#define X_CONTROL_ADDR_P_OUT_SHAPE0_DATA 0x10
#define X_CONTROL_ADDR_HLS_COUNT_DATA 0x18
// control_r
#define X_CONTROL_R_ADDR_A_DATA 0x10
#define X_CONTROL_R_ADDR_OUT_DATA 0x28
"""
    xo = _make_xo(tmp_path / "ok.xo", hw_header=header)
    check_artifact(xo, "k", scalar_count=2, pointer_count=2)
    with pytest.raises(AbiMismatchError) as caught:
        check_artifact(xo, "k", scalar_count=3, pointer_count=2)
    assert "expected 3 scalar" in str(caught.value)


def test_abi_check_reads_component_xml_ports(tmp_path) -> None:
    from pygpgpu.fpga.oop.abi_check import AbiMismatchError, check_artifact

    component = """\
<spirit:component xmlns:spirit="http://www.spiritconsortium.org/XMLSchema/SPIRIT/1685-2009">
  <spirit:ports>
    <spirit:port><spirit:name>s_axi_control</spirit:name></spirit:port>
    <spirit:port><spirit:name>s_axi_control_r</spirit:name></spirit:port>
    <spirit:port><spirit:name>m_axi_gmem0</spirit:name></spirit:port>
  </spirit:ports>
</spirit:component>
"""
    xo = _make_xo(tmp_path / "c.xo", component_xml=component)
    check_artifact(xo, "k", scalar_count=1, pointer_count=1)
    with pytest.raises(AbiMismatchError) as caught:
        check_artifact(xo, "k", scalar_count=1, pointer_count=2)
    assert "m_axi" in str(caught.value)


def test_abi_check_reads_real_vitis_bus_interface_bundles(tmp_path) -> None:
    """The shape Vitis HLS 2026.2 writes: bundle names on busInterface, pins on ports.

    A real synthesized `.xo` names the AXI bundles on `spirit:busInterface` entries and
    lists every individual pin (`m_axi_gmem0_ARADDR`, ...) under `spirit:port`. Counting
    the pins made a two-pointer kernel look like 90 m_axi ports; the bundle names are the
    one-to-one answer.
    """
    from pygpgpu.fpga.oop.abi_check import AbiMismatchError, check_artifact

    component = """\
<spirit:component xmlns:spirit="http://www.spiritconsortium.org/XMLSchema/SPIRIT/1685-2009">
  <spirit:busInterfaces>
    <spirit:busInterface><spirit:name>s_axi_control</spirit:name></spirit:busInterface>
    <spirit:busInterface><spirit:name>s_axi_control_r</spirit:name></spirit:busInterface>
    <spirit:busInterface><spirit:name>m_axi_gmem0</spirit:name></spirit:busInterface>
    <spirit:busInterface><spirit:name>m_axi_gmem1</spirit:name></spirit:busInterface>
  </spirit:busInterfaces>
  <spirit:model><spirit:ports>
    <spirit:port><spirit:name>s_axi_control_ARADDR</spirit:name></spirit:port>
    <spirit:port><spirit:name>s_axi_control_r_AWADDR</spirit:name></spirit:port>
    <spirit:port><spirit:name>m_axi_gmem0_ARADDR</spirit:name></spirit:port>
    <spirit:port><spirit:name>m_axi_gmem0_AWVALID</spirit:name></spirit:port>
    <spirit:port><spirit:name>m_axi_gmem1_ARADDR</spirit:name></spirit:port>
    <spirit:port><spirit:name>m_axi_gmem1_AWVALID</spirit:name></spirit:port>
  </spirit:ports></spirit:model>
</spirit:component>
"""
    xo = _make_xo(tmp_path / "real.xo", component_xml=component)
    check_artifact(xo, "k", scalar_count=1, pointer_count=2)
    with pytest.raises(AbiMismatchError) as caught:
        check_artifact(xo, "k", scalar_count=1, pointer_count=3)
    assert "expected 3 m_axi" in str(caught.value)


def test_read_back_flags_mark_read_only_pointers_readed_only(tmp_path) -> None:
    """A pointer the kernel never writes is Readed only; a written one stays bidirectional."""
    from pygpgpu.constants import KernelFlags
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.oop.toolchain import HlsCompiler

    source = tmp_path / "k.cpp"
    source.write_text(
        'HLS_KERNEL_TOP(k)(float* a, float* out, int _hls_count) {}\n',
        encoding="utf-8")
    device = Device("fake_platform", "/tmp/fake.xpfm", "/tmp/vitis")
    compiler = HlsCompiler(str(source), device)
    layout = compiler.argument_layout("k", written_names={"out"})
    assert layout["a"].kernel_flags == KernelFlags.Readed
    assert layout["out"].kernel_flags == (KernelFlags.Readed | KernelFlags.Writed)
    assert layout["_hls_count"].kernel_flags == (KernelFlags.Readed | KernelFlags.Writed)


def test_program_passes_written_names_to_argument_layout(tmp_path) -> None:
    from pygpgpu.constants import KernelFlags
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.oop.program import Program

    source = tmp_path / "k.cpp"
    source.write_text(
        'HLS_KERNEL_TOP(k)(float* a, float* out, int _hls_count) {}\n',
        encoding="utf-8")
    device = Device("fake_platform", "/tmp/fake.xpfm", "/tmp/vitis")
    program = Program(str(source), device)
    program.set_written_names({"out"})
    layout = program["k"].args
    assert layout["a"].kernel_flags == KernelFlags.Readed
    assert layout["out"].kernel_flags == (KernelFlags.Readed | KernelFlags.Writed)


def test_program_synthesizes_each_top_separately_and_uses_its_own_written_set(tmp_path) -> None:
    """A multi-pass body renders one top per pass; each pass's layout follows its own writes."""
    from pygpgpu.constants import KernelFlags
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.oop.program import Program

    source = tmp_path / "two.cpp"
    source.write_text(
        'HLS_KERNEL_TOP(k_p0)(float* a, float* out, int _hls_count) {}\n'
        'HLS_KERNEL_TOP(k_p1)(float* a, float* out, int _hls_count) {}\n',
        encoding="utf-8")
    device = Device("fake_platform", "/tmp/fake.xpfm", "/tmp/vitis")
    program = Program(str(source), device)
    program.set_written_names({"out"}, by_kernel={"k_p0": {"a"}, "k_p1": {"out"}})
    compiled: List[str] = []
    program._compiler.compile = lambda top=None: compiled.append(top or "") or f"/x/{top}.xo"
    assert program.artifact_for("k_p0") == "/x/k_p0.xo"
    assert program.artifact_for("k_p1") == "/x/k_p1.xo"
    assert compiled == ["k_p0", "k_p1"]
    # A second request for the same top is served from the program's cache.
    assert program.artifact_for("k_p0") == "/x/k_p0.xo"
    assert compiled == ["k_p0", "k_p1"]
    assert program["k_p0"].args["a"].kernel_flags == (KernelFlags.Readed | KernelFlags.Writed)
    assert program["k_p0"].args["out"].kernel_flags == KernelFlags.Readed
    assert program["k_p1"].args["a"].kernel_flags == KernelFlags.Readed
    assert program["k_p1"].args["out"].kernel_flags == (KernelFlags.Readed | KernelFlags.Writed)
