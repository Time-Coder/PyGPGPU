"""01_basic_kernel.py -- the most basic @kernel usage: SAXPY.

One Python source drives the backends (OpenCL / CUDA / HIP / Metal):
- `@kernel` decorates an ordinary python function;
- the outermost `for i in range(<array>.shape[0])` loop becomes the work-item
  loop, and the work size (total thread count) defaults to that array's first
  dimension;
- with no backend specified, the first available one is probed in the
  platform-dependent DEFAULT_BACKEND_ORDER order: `metal -> cuda -> hip ->
  opencl` on macOS, `cuda -> hip -> metal -> opencl` elsewhere.

Run:
    python examples/01_basic_kernel.py
"""
import numpy as np
from pygpgpu import kernel, list_devices


@kernel
def saxpy(x: np.ndarray, y: np.ndarray, out: np.ndarray, alpha: float):
    """SAXPY: out[i] = x[i] * alpha + y[i]."""
    for i in range(out.shape[0]):
        out[i] = x[i] * alpha + y[i]


def main():
    n = 1_000_000
    # Use float32; @kernel does not support fp16 on CUDA/HIP
    x = np.random.rand(n).astype(np.float32)
    y = np.random.rand(n).astype(np.float32)
    out = np.zeros_like(y)

    # Which backends this machine can actually run, so the explicit-bracket tours
    # skip what a machine lacks (a macOS runner has metal and no CUDA/OpenCL) --
    # the same adaptation example 15 makes.
    present = {selector.split(":", 1)[0] for selector in list_devices()}

    # 1) No backend specified: auto-probe, in DEFAULT_BACKEND_ORDER (Metal
    #    first on macOS)
    saxpy(x, y, out, 2.0)
    assert np.allclose(out, x * 2.0 + y)
    print("Default backend:", saxpy.backend, "- OK")

    # 2) Explicit backend via brackets (opencl / cuda / hip; aliases ocl/cu/rocm/amd)
    if "cuda" in present:
        out.fill(0.0)
        saxpy["cuda"](x, y, out, 2.0)
        assert np.allclose(out, x * 2.0 + y)
        print("cuda        - OK")
    else:
        print("cuda        - not available on this machine, skipped")

    # 3) backend:device form in brackets (device = index or name substring)
    if "opencl" in present:
        out.fill(0.0)
        saxpy["opencl:0"](x, y, out, 2.0)
        assert np.allclose(out, x * 2.0 + y)
        print("opencl:0    - OK")
    else:
        print("opencl:0    - not available on this machine, skipped")

    # 4) Manual work size (total, per group); global is the total work-item
    #    count; CUDA/HIP grid block count = global / local, converted automatically.
    #    A bracket replaces the size derived from the magic loop, so it has to cover
    #    every element the kernel must touch: round n up to a multiple of the group.
    out.fill(0.0)
    total = -(-n // 256) * 256
    saxpy[(total, 256)](x, y, out, 2.0)
    assert np.allclose(out, x * 2.0 + y)
    print("Manual work size - OK")


if __name__ == "__main__":
    main()