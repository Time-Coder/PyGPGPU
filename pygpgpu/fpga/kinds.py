"""How the host reaches an FPGA board: the `kind` a `device.connect(...)` names.

A *kind* is a transport, not a board model. The board model's facts -- the part (from
the device itself), the board part, the DDR range, the Vivado script that builds the
bitstream -- are the other `connect()` arguments and stay out of the kind. The kind
names only the channel: how the host ships arrays and scalars to the board and gets
results back, and what runs on the board (if anything) to serve them.

Only `LINUX_AGENT` is implemented today; the other members name the channels the
package intends to support (`make_config` refuses them until then).
"""
from __future__ import annotations

from ..image.enums import StrEnum


class Kind(StrEnum):
    """The transport a `device.connect(...)` uses."""

    LINUX_AGENT = "linux-agent"
    """A board running Linux with a TCP agent: the agent reads the kernel's AXI-Lite
    registers and the DDR scratch through `/dev/mem`; the host talks to it over the
    Ethernet port. Works for any board that runs Linux and can map its AXI window
    (Zynq-7000 or a Zynq UltraScale+ PS, same transport)."""

    XRT = "xrt"
    """A PCIe card loaded through XRT (Alveo): `v++ --link` turns the `.xo` into an
    `.xclbin`, the card is programmed by XRT, and the host ships arrays and scalars
    through XRT's OpenCL buffers and kernel arguments."""

    PCIE_DMA = "pcie-dma"
    """A bare FPGA on a PCIe board (no CPU): a Vivado top of the HLS IP + AXI DMA + a
    PCIe bridge; the host drives the DMA engine through a driver on the PCIe device."""

    SOFTCORE_AGENT = "softcore-agent"
    """A bare FPGA with a soft CPU (MicroBlaze / RISC-V) running a bare-metal agent;
    the host reaches it over UART or Ethernet."""

    JTAG_BRIDGE = "jtag-bridge"
    """The host reads/writes the kernel's AXI-Lite registers through a JTAG downloader
    (no CPU, no DMA): fine for control and tiny data, not for large arrays."""


DEFAULT_KIND = Kind.LINUX_AGENT


__all__ = ["Kind", "DEFAULT_KIND"]
