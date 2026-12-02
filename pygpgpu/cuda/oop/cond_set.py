# The generated condition-setter kernel a runtime `if` needs.
#
# A conditional node's condition VALUE is set from device code
# (`cudaGraphSetConditional`) -- the driver carries no host-side per-launch
# setter. The executor generates a one-line kernel that does it, compiles it
# through nvcc (the device runtime the call lives in has to be LINKED, which
# only nvcc performs -- the same cost dynamic parallelism pays), loads the
# image into the graph's context and hands back the CUfunction the setter
# node carries. One module per device serves every graph in the process:
# the kernel is stateless, its two parameters (the handle and the value)
# arriving per node.
from __future__ import annotations

import os
import pathlib
import tempfile
from typing import Dict, List, Optional

# The kernel's source: the handle arrives as a parameter (the conditional
# node's handle, by value), the condition value as the per-call scalar the
# executor fills. `cudaGraphSetConditional` is the device runtime's
# declaration -- compiled against the headers nvcc ships.
_SOURCE = '''extern "C" __global__ void __pygpgpu_cond_set(
        unsigned long long handle, unsigned int value) {
    cudaGraphSetConditional(handle, value);
}

int main() { return 0; }
'''

_CACHE: Dict[str, object] = {}


def _cond_set_function(context: object) -> object:
    """The CUfunction of the generated setter kernel, for this device's context.

    Cached per device name: the module loads into the device's default
    context (the one a graph's executor runs on), and one stateless kernel
    serves every conditional node in every graph on that device.
    """
    from ctypes import byref, c_void_p, cast, create_string_buffer

    from ...kernel.decorator.cuda_link import _cuda_toolkit, _cuda_tool
    from ..driver import CUDA

    device_name: str = context.device.name  # ty: ignore[unresolved-attribute]
    cached: Optional[object] = _CACHE.get(device_name)
    if cached is not None:
        return cached

    nvcc: Optional[pathlib.Path] = _cuda_toolkit()
    if nvcc is None:
        raise RuntimeError(
            "a runtime `if` in a graph body sets its condition from device code "
            "(`cudaGraphSetConditional`), which lives in CUDA's device runtime and "
            "has to be LINKED in: NVRTC cannot do that, so nvcc is required -- set "
            "CUDA_PATH to a CUDA Toolkit install (or put nvcc on PATH) and try "
            "again")
    device_obj: object = context.device  # ty: ignore[unresolved-attribute]
    arch: str = (f"sm_{device_obj.compute_capability_major}"  # ty: ignore[unresolved-attribute]
                 f"{device_obj.compute_capability_minor}")

    # The build artifacts live in a cache directory keyed by the device (one
    # image per arch): an env override wins, a temp directory otherwise -- a
    # build artifact that rebuilds if cleaned, never written beside the
    # caller's source (the module is process-owned, not user-owned).
    override: str = os.environ.get("PYGPGPU_CACHE_DIR", "")
    workdir: pathlib.Path = (
        pathlib.Path(override) if override
        else pathlib.Path(tempfile.gettempdir()) / "pygpgpu-cond-set")
    workdir = workdir / f"{arch}-{device_name}".replace(" ", "-")
    workdir.mkdir(parents=True, exist_ok=True)
    source_path: pathlib.Path = workdir / "__pygpgpu_cond_set.cu"
    source_path.write_text(_SOURCE, encoding="utf-8")
    executable: pathlib.Path = workdir / "__pygpgpu_cond_set.exe"
    command: "List[str]" = [
        str(nvcc), "-rdc=true", f"-arch={arch}", "-x", "cu",
        "-o", str(executable), str(source_path),
    ]
    import subprocess
    finished = subprocess.run(command, capture_output=True, text=True)
    if finished.returncode != 0 or not executable.exists():
        detail: str = (finished.stderr or finished.stdout or "").strip()
        raise RuntimeError(
            f"nvcc could not build the condition-setter kernel a runtime `if` "
            f"needs (cudaGraphSetConditional lives in the device runtime, which "
            f"must be linked):\n{detail[:1200]}")

    extractor: Optional[pathlib.Path] = _cuda_tool(nvcc, "cuobjdump.exe")
    if extractor is None:
        raise RuntimeError(
            "cuobjdump was not found beside nvcc; it is needed to take the linked "
            "device image out of an nvcc build")
    extract_dir: pathlib.Path = workdir / "__pygpgpu_cond_set-images"
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted = subprocess.run(
        [str(extractor), "-xelf", "all", str(executable)],
        capture_output=True, text=True, cwd=str(extract_dir))
    images: "List[pathlib.Path]" = sorted(extract_dir.glob("*.cubin"))
    if not images:
        detail = (extracted.stderr or extracted.stdout or "").strip()
        raise RuntimeError(
            f"the linked image of the condition-setter kernel could not be "
            f"extracted from the nvcc build:\n{detail[:900]}")

    context.make_current()  # ty: ignore[unresolved-attribute]
    module = c_void_p()
    blob: bytes = images[0].read_bytes()
    buffer = create_string_buffer(blob, len(blob))
    code: int = CUDA.cuModuleLoadData(byref(module), cast(buffer, c_void_p))
    if code != 0:
        raise RuntimeError(
            f"the condition-setter kernel's linked image could not be loaded: {code}")
    function = c_void_p()
    code = CUDA.cuModuleGetFunction(byref(function),
                                    module, b"__pygpgpu_cond_set")
    if code != 0:
        raise RuntimeError(
            f"the condition-setter kernel could not be found in its image: {code}")
    _CACHE[device_name] = function
    return function
