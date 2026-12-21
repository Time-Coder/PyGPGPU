# The display spelling of a backend name in user-facing refusal messages.
from __future__ import annotations

from typing import Dict


# The product names of the backends, keyed by the lowercase selector key a launch uses.
_BACKEND_DISPLAY_NAMES: Dict[str, str] = {
    "opencl": "OpenCL",
    "cuda": "CUDA",
    "hip": "HIP",
    "metal": "Metal",
    "fpga": "FPGA",
}


def backend_display_name(backend: str) -> str:
    """The product spelling of a backend key (`opencl` -> `OpenCL`)."""
    return _BACKEND_DISPLAY_NAMES.get(backend, backend)


__all__ = ["backend_display_name"]
