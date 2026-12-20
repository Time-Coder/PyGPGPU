"""The FPGA backend: Python kernels compiled to HLS C++ by the Vitis toolchain.

The backend is opt-in (it is not in ``DEFAULT_BACKEND_ORDER``): a caller selects it with
``k["fpga"]``, ``k["fpga:0"]`` or ``k["fpga:<platform>"]``.

A *device* here is one of the platforms the local Vitis installation supports -- the
``.xpfm`` files ``Vitis/base_platforms`` and ``Vitis/platforms`` ship, plus any
``PLATFORM_REPO_PATHS`` entries. The device list is enumerated from the toolchain, not
from a physical board: an FPGA does not have to be connected for the device to resolve,
because compilation only needs the platform's part. Programming the bitstream is what
needs the card, and that is where a machine with no FPGA raises.

The translation target is HLS C++: a plain C++ function with ``#pragma HLS INTERFACE``
annotations, compiled by ``v++ --compile --mode hls``. The generated source is shared by
every HLS toolchain and spells the dialect-specific parts as macros; the Vitis dialect
header in ``dialect/vitis/hls_dialect.h`` defines them. Cache layout under
``__fpgacache__/pykernels/``: generated sources, ``include/<toolchain>/hls_dialect.h``
for each dialect header, and ``__fpgacache__/<toolchain>/`` for that toolchain's compile
artifacts. The Vitis toolchain is located from ``XILINX_VITIS`` (or the conventional
install roots), and its platform list from ``platforminfo --list`` or the platform
directories themselves.

The compiler dialect (`Toolchain`) follows from the device's own toolchain, so a caller
never passes one: it is readable from ``device.current_toolchain``. The user-facing
choices stay the device selector and, for a board, ``connect(...)``'s ``kind`` (the
transport, ``Kind``).
"""
from __future__ import annotations

from .kinds import DEFAULT_KIND, Kind, default_kind_for  # noqa: F401
from .oop.devices import Device, Devices  # noqa: F401
from .oop.devices import platforms as fpga_platforms  # noqa: F401
from .toolchains import DEFAULT_TOOLCHAIN, Toolchain  # noqa: F401

__all__ = ["Device", "Devices", "fpga_platforms", "Kind", "DEFAULT_KIND",
           "default_kind_for", "Toolchain", "DEFAULT_TOOLCHAIN"]
