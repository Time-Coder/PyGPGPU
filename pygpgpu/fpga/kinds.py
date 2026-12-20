"""How the host reaches an FPGA board: the `kind` a `device.connect(...)` names.

A *kind* is a transport, not a board model. The board model's facts -- the part (from
the device itself), the board part, the DDR range, the Vivado script that builds the
bitstream -- are the other `connect()` arguments and stay out of the kind. The kind
names only the channel: how the host ships arrays and scalars to the board and gets
results back, and what runs on the board (if anything) to serve them.

Only `LINUX_AGENT` is implemented today; the other members name the channels the
package intends to support (`make_config` refuses them until then).

A device's *default kind* follows from what the part can do: a part with a hard processor
running Linux (Zynq-7000 / Zynq UltraScale+ PS, named `xc7z*`/`xczu*`/`xq7z*`) reaches the
fabric through `LINUX_AGENT`; a pure programmable-logic part with no processor (Artix-7
`xc7a*`, Kintex-7 `xc7k*`, Spartan-7 `xc7s*`, Virtex-7 `xc7v*`) cannot run that agent at
all and needs a host-driven channel (`JTAG_BRIDGE`, the only host-only transport planned).
`default_kind_for(part)` answers that; `connect(...)` uses it when no `kind` is passed.
"""
from __future__ import annotations

from typing import Optional, Union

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


# The part families whose silicon carries a hard processor (PS) that can run Linux, so
# the Linux-agent transport applies: Zynq-7000 (`xc7z`, `xq7z`, `xa7z`), Zynq UltraScale+
# (`xczu`, `xazu`, `xqzu`), and Versal (`xcvc`, `xcvm`, `xcvp`, `xqvc`, `xqvm`, `xqvp`)
# which has a PS as well. A pure PL part (`xc7a`/`xc7k`/`xc7s`/`xc7v`, UltraScale+ `xcku`/
# `xckv`/`xcvu`, Artix/Kintex/Spartan/Virtex) has no processor to run the agent.
_PS_PART_PREFIXES: tuple = (
    "xc7z", "xq7z", "xa7z",          # Zynq-7000
    "xczu", "xazu", "xqzu",          # Zynq UltraScale+
    "xcvc", "xcvm", "xcvp", "xqvc", "xqvm", "xqvp",   # Versal (has a PS)
)

# Parts whose host reaches the fabric only through a cable-driven bridge (no processor,
# no PCIe endpoint): the host writes AXI-Lite registers and tiny buffers over JTAG.
_PL_ONLY_PREFIXES: tuple = (
    "xc7a", "xq7a", "xa7a",          # Artix-7
    "xc7k", "xq7k", "xa7k",          # Kintex-7
    "xc7s", "xq7s", "xa7s",          # Spartan-7
    "xc7v", "xq7v", "xa7v",          # Virtex-7
    "xcku", "xqku", "xaku",          # Kintex UltraScale
    "xckv", "xqkv", "xakv",          # Kintex UltraScale+
    "xcvu", "xqvu", "xavu",          # Virtex UltraScale / UltraScale+
    "xccu", "xqcu", "xacu",          # Kintex UltraScale+ (cost-optimized)
    "xca",                           # Artix UltraScale+
)


def _part_family(part: Optional[str]) -> str:
    """The lowercased device family of a part or device name (`xc7a200t` -> `xc7a`).

    A part may carry a package/speed suffix (`xc7z020clg400-1`); the family is the
    alphabetic prefix up to the first digit that starts the size code, which the table
    above matches by prefix anyway -- so the full name is simply lowercased and trimmed.
    """
    return (part or "").strip().lower()


def default_kind_for(part: Optional[str]) -> Kind:
    """The default transport `connect()` uses for a device of `part`, when none is given.

    A part with a hard processor (Zynq-7000, Zynq UltraScale+, Versal) uses the Linux
    agent: the PS runs Linux and the agent talks to the PL over Ethernet. A pure
    programmable-logic part (`xc7a200t`, `xc7k`, ...) cannot run that agent, so the
    default is the host-driven JTAG bridge. An unknown part falls back to `DEFAULT_KIND`.
    """
    name: str = _part_family(part)
    if not name:
        return DEFAULT_KIND
    for prefix in _PS_PART_PREFIXES:
        if name.startswith(prefix):
            return Kind.LINUX_AGENT
    for prefix in _PL_ONLY_PREFIXES:
        if name.startswith(prefix):
            return Kind.JTAG_BRIDGE
    return DEFAULT_KIND


def resolve_kind(part: Optional[str], kind: Union[Kind, str, None] = None) -> Kind:
    """The transport a `connect()` uses: an explicit `kind`, else the part's default."""
    if kind is None:
        return default_kind_for(part)
    return Kind(str(Kind.parse(kind, "kind")))


__all__ = ["Kind", "DEFAULT_KIND", "default_kind_for", "resolve_kind"]
