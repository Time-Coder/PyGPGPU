"""HLS C++ code generation: dialect macros, the work-item helper, the domain loop, refusals."""
from __future__ import annotations

import os

import numpy as np
import pytest

from ._helpers import _compiled_source, grid_add, scaled, total, vecadd


def test_hls_codegen_emits_dialect_macros_and_a_domain_loop(tmp_path, monkeypatch) -> None:
    """A magic-loop kernel becomes a top function declared through the dialect macros,
    with interface directives and a `_wi` loop over the extent that calls the work-item
    helper once per position."""
    source = _compiled_source(vecadd, [np.zeros(8, np.float32)] * 3, tmp_path, monkeypatch)
    assert 'extern "C" void' not in source
    assert "HLS_KERNEL_TOP(vecadd_" in source
    # Buffer parameters are AXI master ports; the extent scalar is an AXI-Lite register.
    # The spellings are the dialect macros; the Vitis header maps them onto pragmas.
    assert "HLS_IF_M_AXI(a, gmem0)" in source
    assert "HLS_IF_M_AXI(b, gmem1)" in source
    assert "HLS_IF_M_AXI(out, gmem2)" in source
    assert "HLS_IF_AXILITE(_out_shape0)" in source
    assert "HLS_IF_AXILITE(_hls_count)" in source
    assert "HLS_IF_AXILITE_RETURN()" in source
    # The top loops over the whole domain (the hidden trailing `_hls_count` work-item
    # bound) and calls the work-item helper per position.
    assert "for (int _wi = 0; _wi < _hls_count; ++_wi)" in source
    assert "HLS_PIPELINE(1)" in source
    # The helper's work-item index is the loop counter; the OpenCL/CUDA index
    # intrinsics must not leak into the generated HLS source.
    assert "get_global_id" not in source
    assert "blockIdx" not in source
    assert "threadIdx" not in source
    assert "__global" not in source
    assert "__kernel" not in source


def test_hls_codegen_installs_the_vitis_dialect_header_and_includes_it(
        tmp_path, monkeypatch) -> None:
    """The generated source includes `include/vitis/hls_dialect.h` relative to the cache
    root, the file is installed there, and it defines every macro the source spells."""
    source = _compiled_source(vecadd, [np.zeros(8, np.float32)] * 3, tmp_path, monkeypatch)
    assert '#include "include/vitis/hls_dialect.h"' in source
    header = tmp_path / "fpga" / "include" / "vitis" / "hls_dialect.h"
    assert header.is_file()
    text = header.read_text(encoding="utf-8")
    for macro in ("HLS_KERNEL_TOP", "HLS_IF_M_AXI", "HLS_IF_AXILITE",
                  "HLS_IF_AXILITE_RETURN", "HLS_PIPELINE"):
        assert f"#define {macro}" in text
    # The Vitis dialect spells the directives as pragmas.
    assert "HLS INTERFACE m_axi port=pname offset=slave bundle=bname" in text
    assert "HLS INTERFACE s_axilite port=pname bundle=control" in text
    assert "HLS INTERFACE s_axilite port=return bundle=control" in text
    assert "HLS PIPELINE II=ii" in text
    assert 'extern "C" void name' in text


def test_hls_codegen_refuses_the_gpu_only_builtins(tmp_path, monkeypatch) -> None:
    """Atomics / barrier / print have no HLS lowering: the translator refuses each by
    name rather than emitting an undeclared call into the HLS C++."""
    from pygpgpu import barrier, atomic_add

    def uses_barrier(a, out):
        for i in range(a.shape[0]):
            out[i] = a[i]
            barrier()

    def uses_atomic(a, out):
        for i in range(a.shape[0]):
            atomic_add(out, 0, a[i])

    def uses_print(a, out):
        for i in range(a.shape[0]):
            out[i] = a[i]
            print(out[i])

    for function, needle in ((uses_barrier, "barrier"), (uses_atomic, "atomic_add"),
                             (uses_print, "print")):
        with pytest.raises(SyntaxError) as caught:
            _compiled_source(function, [np.zeros(8, np.float32)] * 2, tmp_path, monkeypatch)
        assert needle in str(caught.value)


def test_hls_codegen_refuses_shared_memory(tmp_path, monkeypatch) -> None:
    """local_array_per_group has no HLS lowering yet and is refused by name."""
    from pygpgpu import local_array_per_group

    def uses_local(a, out):
        buf = local_array_per_group(8, np.float32)
        for i in range(a.shape[0]):
            buf[i] = a[i]
            out[i] = buf[i]

    with pytest.raises(SyntaxError) as caught:
        _compiled_source(uses_local, [np.zeros(8, np.float32)] * 2, tmp_path, monkeypatch)
    assert "local_array_per_group" in str(caught.value)


def test_hls_codegen_uses_a_plain_serial_loop_not_atomics_for_shared_updates(
        tmp_path, monkeypatch) -> None:
    """An accumulator updated inside the magic loop is `acc[0] += a[i]` in the HLS
    helper: one serial loop means program order, so no atomic helper is emitted."""
    source = _compiled_source(total, [np.zeros(8, np.float32)] * 2, tmp_path, monkeypatch)
    assert "acc[0] += a[i];" in source
    assert "atomic" not in source


def test_hls_codegen_scalar_parameters_are_axilite_registers(tmp_path, monkeypatch) -> None:
    """A scalar kernel parameter becomes an AXI-Lite control register, not a buffer."""
    args = [np.zeros(8, np.float32), np.zeros(8, np.float32), np.float32(2.0)]
    source = _compiled_source(scaled, args, tmp_path, monkeypatch)
    assert "HLS_IF_AXILITE(factor)" in source
    assert "HLS_IF_M_AXI(a, gmem0)" in source
    assert "HLS_IF_M_AXI(out, gmem1)" in source


def test_hls_codegen_ndindex_loop_bound_is_the_hidden_work_count(tmp_path, monkeypatch) -> None:
    """Every HLS top loops over the hidden `_hls_count` parameter, which the host fills
    with the product of the magic loop's extents -- for an ndindex body that is the
    domain product."""
    source = _compiled_source(grid_add, [np.zeros((4, 4), np.float32)] * 2,
                              tmp_path, monkeypatch)
    assert "for (int _wi = 0; _wi < _hls_count; ++_wi)" in source
    assert "int _hls_count)" in source
    # The renderer no longer synthesizes undeclared shape parameters for the bound.
    assert "__shape" not in source


def test_the_dialect_include_is_a_fixed_header_include() -> None:
    """Both the cache-root and the parent-relative spelling of the dialect include are
    classified as a fixed header include, so the header stays ahead of declarations."""
    from pygpgpu.kernel.source_paths.guards import _is_fixed_header_include

    assert _is_fixed_header_include('#include "include/vitis/hls_dialect.h"')
    assert _is_fixed_header_include('#include "../include/vitis/hls_dialect.h"')
    assert not _is_fixed_header_include('#include "sub/module.cpp"')


def test_toolchain_enum_lists_planned_dialects_and_the_device_exposes_its_own() -> None:
    """`Toolchain` is the closed list of dialects the backend plans (only Vitis is
    implemented today); a device reports its dialect as a read-only `current_toolchain`
    property and a planned-but-unimplemented one is refused by name."""
    import pygpgpu.fpga as fpga_package
    from pygpgpu.fpga import DEFAULT_TOOLCHAIN, Kind, Toolchain
    from pygpgpu.fpga.oop.devices import Device
    from pygpgpu.fpga.toolchains import (
        dialect_header_path,
        dialect_header_source,
        is_supported,
        require_supported,
    )

    assert fpga_package.Toolchain is Toolchain
    assert DEFAULT_TOOLCHAIN is Toolchain.VITIS
    assert {member.value for member in Toolchain} >= {"vitis", "quartus", "smarthls"}
    assert is_supported(Toolchain.VITIS)
    assert not is_supported(Toolchain.QUARTUS)
    assert not is_supported(Toolchain.SMARTHLS)
    with pytest.raises(NotImplementedError) as refused:
        require_supported(Toolchain.QUARTUS, "compiling")
    assert "quartus" in str(refused.value) and "vitis" in str(refused.value)
    with pytest.raises(NotImplementedError):
        dialect_header_path(Toolchain.QUARTUS)
    # The device's dialect is read-only and follows from discovery (Vitis for a platform).
    device = Device("vek280_base", "/x/vek280_base.xpfm", "/vitis")
    assert device.current_toolchain is Toolchain.VITIS
    with pytest.raises(AttributeError):
        device.current_toolchain = Toolchain.QUARTUS  # type: ignore[misc]
    # The board transport (`Kind`) is the other extension axis, separate from the dialect.
    assert {member.value for member in Kind} >= {"linux-agent", "xrt", "pcie-dma",
                                                 "softcore-agent", "jtag-bridge"}
    path = dialect_header_path(Toolchain.VITIS)
    assert os.path.isfile(path)
    assert path.endswith(os.path.join("dialect", "vitis", "hls_dialect.h"))
    assert "#define HLS_KERNEL_TOP" in dialect_header_source(Toolchain.VITIS)


def test_the_generated_source_expands_to_valid_cpp_with_vitis_pragmas(
        tmp_path, monkeypatch) -> None:
    """The shared source plus the Vitis dialect header compile as C++14, and the macros
    expand to the exact pragmas and `extern "C"` top the toolchain expects."""
    import shutil
    import subprocess

    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no host C++ compiler to syntax-check the generated source")
    source = _compiled_source(vecadd, [np.zeros(8, np.float32)] * 3, tmp_path, monkeypatch)
    source_path = tmp_path / "fpga" / "vecadd.cpp"
    source_path.write_text(source, encoding="utf-8")
    check = subprocess.run(
        [compiler, "-std=c++14", "-fsyntax-only", "-Wno-unknown-pragmas", "-Werror",
         str(source_path)], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr
    expanded = subprocess.run([compiler, "-std=c++14", "-E", str(source_path)],
                              capture_output=True, text=True)
    assert expanded.returncode == 0, expanded.stderr
    text = expanded.stdout
    assert '#pragma HLS INTERFACE m_axi port=a offset=slave bundle=gmem0' in text
    assert '#pragma HLS INTERFACE s_axilite port=_out_shape0 bundle=control' in text
    assert '#pragma HLS INTERFACE s_axilite port=return bundle=control' in text
    assert '#pragma HLS PIPELINE II=1' in text
    assert 'extern "C" void vecadd_' in text
