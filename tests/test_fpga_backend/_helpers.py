"""Helpers shared by the FPGA backend test modules."""
from __future__ import annotations

import os
import sys
import textwrap
from typing import Any, Dict, List

import numpy as np

import pygpgpu
from pygpgpu.kernel.decorator import PyKernel, infer_ctype
from pygpgpu.kernel import source_paths


def _compiled_source(function: Any, args: List[object], tmp_path: Any, monkeypatch: Any,
                     **decorator_args: Any) -> str:
    """Compile one kernel on the fpga path and return the generated C++ source.

    Only the Vitis compiler invocation is stubbed (`Program` is real; it does not
    compile at construction): everything else is the real translation and caching.
    """
    import pygpgpu.fpga.oop.program as program_module

    monkeypatch.setattr(PyKernel, "_cache_dir",
                        lambda self, backend: str(tmp_path / backend))
    monkeypatch.setattr(source_paths, "cache_root",
                        lambda source_file, backend: str(tmp_path / backend))

    captured: Dict[str, str] = {}

    class StubProgram:
        def __init__(self, file_name: str, device: object = None) -> None:
            with open(file_name, "r", encoding="utf-8") as handle:
                captured["source"] = handle.read()

        @property
        def kernels(self) -> Dict[str, object]:
            return {}

    monkeypatch.setattr(program_module, "Program", StubProgram)
    kernel_object = pygpgpu.kernel(function, **decorator_args)
    device = _fake_device()
    try:
        kernel_object._compile(args, [infer_ctype(a) for a in args], [], [], None,
                               "sig", "fpga", device)
    except (KeyError, AttributeError):
        pass
    return captured["source"]


def _fake_device() -> object:
    """A minimal device stand-in: the compile path only needs name / platform_path."""
    from pygpgpu.fpga.oop.devices import Device
    return Device("fake_platform", "/tmp/fake_platform.xpfm", "/tmp/vitis")


# ---------- fixtures across the tests ----------

def vecadd(a, b, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + b[i]


def scaled(a, out, factor):
    for i in range(out.shape[0]):
        out[i] = a[i] * factor


def grid_add(a, out):
    for y, x in np.ndindex(a.shape[0], a.shape[1]):
        out[y, x] = a[y, x] + 1.0


def total(a, out):
    acc = 0.0
    for i in range(a.shape[0]):
        acc += a[i]
    out[0] = acc




def _make_fake_vitis(root: Any, platforms: List[str]) -> Any:
    """A fake Vitis install: `bin/v++`, and one `.xpfm` per platform under base_platforms."""
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    vpp = bin_dir / ("v++.bat" if os.name == "nt" else "v++")
    vpp.write_text("echo v++\n", encoding="utf-8")
    for name in platforms:
        folder = root / "base_platforms" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.xpfm").write_text("<platform/>", encoding="utf-8")
    return root


def _fake_platform_with_part(root: Any, name: str, part: str) -> None:
    """One platform whose `.xsa` names `part` (the shape `v++` actually reads)."""
    import zipfile
    folder = root / "base_platforms" / name
    (folder / "hw").mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.xpfm").write_text(
        '<sdx:platform xmlns:sdx="http://www.xilinx.com/sdx">'
        '<sdx:hardwarePlatforms><sdx:hardwarePlatform sdx:name="hw.xsa" sdx:path="hw"/>'
        '</sdx:hardwarePlatforms></sdx:platform>', encoding="utf-8")
    xsa = folder / "hw" / "hw.xsa"
    with zipfile.ZipFile(xsa, "w") as archive:
        archive.writestr("xsa.xml", f'<Project><Board Part="{part}"/></Project>')


def _write_fake_vxx(root: Any) -> None:
    """A fake `v++` that writes a dummy `.xo` into the work directory and exits 0.

    The backend invokes the compiler as `<vitis>/bin/v++ [.bat] -c --mode hls --config
    <cfg> --work_dir <dir>`; the fake answers by creating `kernel.xo` under the work dir
    so the Program's artifact lookup finds it, exactly as the real toolchain's output
    would.
    """
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = textwrap.dedent(
        """\
        import os, sys
        argv = sys.argv[1:]
        work = None
        for i, arg in enumerate(argv):
            if arg == "--work_dir" and i + 1 < len(argv):
                work = argv[i + 1]
        if work is None:
            sys.exit(2)
        os.makedirs(os.path.join(work, "hls"), exist_ok=True)
        with open(os.path.join(work, "hls", "kernel.xo"), "w") as handle:
            handle.write("fake xo")
        sys.exit(0)
        """)
    if os.name == "nt":
        # A .bat wrapper cannot carry Python source directly; use a small Python launcher.
        helper = root / "fake_vpp.py"
        helper.write_text(script, encoding="utf-8")
        (bin_dir / "v++.bat").write_text(
            f'@"{sys.executable}" "{helper}" %*\r\n', encoding="utf-8")
    else:
        vpp = bin_dir / "v++"
        vpp.write_text(f"#!{sys.executable}\n" + script, encoding="utf-8")
        vpp.chmod(0o755)



def _write_failing_vxx(root) -> None:
    """A fake `v++` that prints a compiler error and exits 1."""
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    message = "ERROR: [HLS 200-1023] Part 'fake' is not supported."
    if os.name == "nt":
        (bin_dir / "v++.bat").write_text(
            f'@echo {message}\r\n@exit /b 1\r\n', encoding="utf-8")
    else:
        vpp = bin_dir / "v++"
        vpp.write_text(f"#!/bin/sh\necho \"{message}\"\nexit 1\n", encoding="utf-8")
        vpp.chmod(0o755)


def _reset_fpga_device_cache(monkeypatch: Any) -> None:
    """Forget the enumerated platform list so a test's fake Vitis root is enumerated."""
    from pygpgpu.fpga.oop import devices as fpga_devices

    monkeypatch.setattr(fpga_devices.MetaDevices, "_MetaDevices__initialized", False)
    monkeypatch.setattr(fpga_devices.MetaDevices, "_MetaDevices__devices", [])
    monkeypatch.setattr(fpga_devices.MetaDevices, "_MetaDevices__failure", None)


def _write_installed_devices(root: Any, families: Dict[str, List[str]]) -> None:
    import json
    data = {"families": [{"name": name, "devices": devices}
                         for name, devices in families.items()]}
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "data" / "installed.devices").write_text(json.dumps(data), encoding="utf-8")
