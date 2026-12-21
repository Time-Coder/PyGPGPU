"""The launch path: compile through a fake v++, refuse at the burn step with no card."""
from __future__ import annotations

import os
import sys
import textwrap

import numpy as np
import pytest

import pygpgpu
from pygpgpu.kernel.decorator import PyKernel
from pygpgpu.kernel import source_paths

from ._helpers import (
    _make_fake_vitis,
    _reset_fpga_device_cache,
    _write_failing_vxx,
    _write_fake_vxx,
    _write_installed_devices,
    vecadd,
)


def test_launch_compiles_then_says_no_fpga_device_is_connected(tmp_path, monkeypatch) -> None:
    """The first call against an fpga device runs the Vitis compile (fake here), gets its
    artifact, and then refuses at the burn step because no FPGA card is connected."""
    from pygpgpu.fpga.oop import runtime as runtime_module
    from pygpgpu.fpga.oop.runtime import NoFpgaDeviceError

    root = tmp_path / "Vitis"
    _write_fake_vxx(root)
    (root / "base_platforms" / "fake_base").mkdir(parents=True)
    (root / "base_platforms" / "fake_base" / "fake_base.xpfm").write_text(
        "<platform/>", encoding="utf-8")
    monkeypatch.setenv("XILINX_VITIS", str(root))
    _reset_fpga_device_cache(monkeypatch)
    monkeypatch.setattr(PyKernel, "_cache_dir",
                        lambda self, backend: str(tmp_path / backend))
    monkeypatch.setattr(source_paths, "cache_root",
                        lambda source_file, backend: str(tmp_path / backend))
    # No Xilinx/XRT platform on the machine: the burn step must refuse.
    monkeypatch.setattr(runtime_module, "_opencl_xilinx_platforms", lambda: [])

    kernel_object = pygpgpu.kernel(vecadd)
    out = np.zeros(8, np.float32)
    with pytest.raises(NoFpgaDeviceError) as caught:
        kernel_object["fpga:fake_base"](np.zeros(8, np.float32),
                                        np.zeros(8, np.float32), out)
    message = str(caught.value)
    assert "fake_base" in message
    assert "compiled" in message
    assert "no FPGA device" in message
    # The generated source and the synthesized artifact are in the cache after the call.
    cpp = list((tmp_path / "fpga").rglob("*.cpp"))
    xo = list((tmp_path / "fpga").rglob("*.xo"))
    assert cpp, "the HLS C++ source was not written"
    assert xo, "the fake compiler's .xo artifact was not cached"



def test_compile_failure_raises_CompileError(tmp_path, monkeypatch) -> None:
    """A Vitis compile refusal surfaces as the package's CompileError, with the
    toolchain's own message in it."""
    from pygpgpu import CompileError

    root = tmp_path / "Vitis"
    _write_failing_vxx(root)
    (root / "base_platforms" / "fail_base").mkdir(parents=True)
    (root / "base_platforms" / "fail_base" / "fail_base.xpfm").write_text(
        "<platform/>", encoding="utf-8")
    monkeypatch.setenv("XILINX_VITIS", str(root))
    _reset_fpga_device_cache(monkeypatch)
    monkeypatch.setattr(PyKernel, "_cache_dir",
                        lambda self, backend: str(tmp_path / backend))
    monkeypatch.setattr(source_paths, "cache_root",
                        lambda source_file, backend: str(tmp_path / backend))

    kernel_object = pygpgpu.kernel(vecadd)
    with pytest.raises(CompileError) as caught:
        kernel_object["fpga:fail_base"](np.zeros(8, np.float32),
                                        np.zeros(8, np.float32), np.zeros(8, np.float32))
    assert "HLS 200-1023" in str(caught.value)


def test_part_level_compile_config_uses_part_not_platform(tmp_path) -> None:
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.oop.toolchain import HlsCompiler

    source = tmp_path / "k.cpp"
    source.write_text('HLS_KERNEL_TOP(vecadd)(float* a, float* b, float* out) {}\n',
                      encoding="utf-8")
    device = Device("xc7a200t", None, str(tmp_path), part="xc7a200t")
    compiler = HlsCompiler(str(source), device)
    text = compiler.config_text()
    assert text.startswith("part=xc7a200t\n")
    assert "platform=" not in text
    assert "syn.top=vecadd" in text


def test_compiler_reads_the_macro_top_form_and_keeps_the_artifact_in_the_toolchain_folder(
        tmp_path) -> None:
    """The parser recognizes both the `HLS_KERNEL_TOP(name)(...)` macro form and the
    literal `extern "C" void` form, and the artifact goes to the cache tree's
    `__fpgacache__/<toolchain>/` folder rather than beside the source."""
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.oop.toolchain import HlsCompiler

    cache = tmp_path / "__fpgacache__" / "pykernels"
    cache.mkdir(parents=True)
    source = cache / "k.cpp"
    source.write_text(
        'HLS_KERNEL_TOP(vecadd)(float* a, float* b, int n) {}\n'
        'HLS_KERNEL_TOP(other)(float* a, float* out) {}\n',
        encoding="utf-8")
    device = Device("fake_base", str(tmp_path / "fake.xpfm"), str(tmp_path))
    compiler = HlsCompiler(str(source), device)
    assert compiler.top_name() == "vecadd"
    assert compiler.exported_names() == ["vecadd", "other"]
    params = compiler._parse_signature("vecadd")
    assert [name for name, _ in params] == ["a", "b", "n"]
    assert params[0][1] == "float*"
    assert params[2][1] == "int"
    assert compiler.declares("other")
    artifact = compiler.artifact_path()
    assert artifact.startswith(str(tmp_path / "__fpgacache__" / "pykernels"
                                   / "__fpgacache__" / "vitis"))
    assert artifact.endswith(".xo")

    literal = tmp_path / "literal.cpp"
    literal.write_text('extern "C" void legacy(float* a) {}\n', encoding="utf-8")
    legacy = HlsCompiler(str(literal), device)
    assert legacy.top_name() == "legacy"
    assert legacy.exported_names() == ["legacy"]


def test_compile_failure_with_print_info_off_still_raises_CompileError(
        tmp_path, monkeypatch) -> None:
    """A failed Vitis compile must raise `CompileError` with the toolchain's message even
    when progress logging is off (the raise used to sit inside the verbose branch)."""
    from pygpgpu import CompileError
    from pygpgpu.fpga.oop import toolchain as toolchain_module
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.oop.toolchain import HlsCompiler

    root = tmp_path / "Vitis"
    _write_failing_vxx(root)
    monkeypatch.setattr(toolchain_module, "initial_print_info", lambda: False, raising=False)
    monkeypatch.setattr("pygpgpu.utils.initial_print_info", lambda: False)
    source = tmp_path / "k.cpp"
    source.write_text('HLS_KERNEL_TOP(vecadd)(float* a) {}\n', encoding="utf-8")
    device = Device("fail_base", None, str(root), part="fail_base")
    with pytest.raises(CompileError) as caught:
        HlsCompiler(str(source), device).compile()
    assert "HLS 200-1023" in str(caught.value)



def test_compile_accepts_the_zip_a_real_hls_compile_writes(tmp_path, monkeypatch) -> None:
    """`v++ --compile --mode hls` writes `<top>.zip`; the compiler must take it as the
    artifact instead of insisting on `.xo`."""
    root = _make_fake_vitis(tmp_path / "Vitis", [])
    bin_dir = root / "bin"
    script = textwrap.dedent("""\
        import os, sys, zipfile
        work = None
        for i, a in enumerate(sys.argv):
            if a == "--work_dir":
                work = sys.argv[i + 1]
        os.makedirs(work, exist_ok=True)
        with zipfile.ZipFile(os.path.join(work, "vecadd.zip"), "w") as z:
            z.writestr("x.txt", "x")
    """)
    helper = root / "fake_vpp_zip.py"
    helper.write_text(script, encoding="utf-8")
    if os.name == "nt":
        (bin_dir / "v++.bat").write_text(
            f'@"{sys.executable}" "{helper}" %*\r\n', encoding="utf-8")
    else:
        vpp = bin_dir / "v++"
        vpp.write_text(f"#!{sys.executable}\n" + script, encoding="utf-8")
        vpp.chmod(0o755)
    monkeypatch.setenv("XILINX_VITIS", str(root))
    _write_installed_devices(root, {"artix7": ["xc7a200t"]})
    _reset_fpga_device_cache(monkeypatch)

    device = pygpgpu.get_device("fpga:xc7a200t")
    source = tmp_path / "k.cpp"
    source.write_text('extern "C" void vecadd(float* a) {}\n', encoding="utf-8")
    from pygpgpu.fpga.oop.toolchain import HlsCompiler
    artifact = HlsCompiler(str(source), device).compile()
    assert artifact.endswith(".xo")
    assert os.path.isfile(artifact)


def test_each_top_in_one_source_gets_its_own_synthesis_and_artifact(tmp_path) -> None:
    """Synthesis is per TOP FUNCTION, not per file.

    The generated source of a module holds every specialization of every kernel in that
    module; `syn.top` picks the one a `v++` invocation builds. Two tops in one file must
    therefore produce two configs (same `syn.file`, different `syn.top`), two artifacts,
    and two digests -- otherwise the second kernel's call would be served the first
    kernel's `.xo`.
    """
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.oop.toolchain import HlsCompiler

    source = tmp_path / "two.cpp"
    source.write_text(
        'HLS_KERNEL_TOP(k1)(float* a, float* out, int _hls_count) {}\n'
        'HLS_KERNEL_TOP(k2)(float* a, float* out, int _hls_count) {}\n',
        encoding="utf-8")
    device = Device("xc7z045", None, "/vitis", part="xc7z045")
    compiler = HlsCompiler(str(source), device)
    assert compiler.exported_names() == ["k1", "k2"]
    assert "syn.top=k1" in compiler.config_text("k1")
    assert "syn.top=k2" in compiler.config_text("k2")
    assert f"syn.file={source}" in compiler.config_text("k2")
    first = compiler.artifact_path("k1")
    second = compiler.artifact_path("k2")
    assert first != second
    assert os.path.basename(first).startswith("two.k1.")
    assert os.path.basename(second).startswith("two.k2.")
    assert compiler._digest("k1") != compiler._digest("k2")
    # The default (no top named) is still the source's first top function.
    assert compiler.artifact_path() == first
