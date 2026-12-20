"""The FPGA device's runtime: bitstream programming and kernel dispatch.

The backend compiles an HLS C++ kernel to an `.xo` (``v++ --compile --mode hls``). How
that compiled design is handed to hardware has two paths:

* **XRT (PCIe card)** -- the default: the XRT OpenCL runtime exposes Xilinx/AMD cards
  through an OpenCL platform; on a machine with no card there is nothing to program, and
  ``Runtime.program`` raises `NoFpgaDeviceError` after the compile succeeded.
* **Zynq board agent over TCP** -- after ``device.connect("host:port")`` a device points
  at a board running ``pygpgpu.fpga.zynq.agent`` (the Zynq-7020 has Linux on its ARM, so
  the board is its own computer and listens on Ethernet). The agent owns the AXI-Lite
  control registers and the DDR scratch, so ``Runtime.launch`` ships the arrays and
  scalars over the socket and reads the results back (see ``../zynq/``).

`Runtime.connected` answers whether either path has something to program; `program`
gracefully refuses when it does not.
"""
from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from .devices import Device
    from ..zynq.host import ZynqClient


class NoFpgaDeviceError(RuntimeError):
    """The toolchain built for a device but nothing is connected to program."""


def _opencl_xilinx_platforms()->List[object]:
    """OpenCL platforms that look like an AMD/Xilinx FPGA runtime (XRT).

    Returns the platform objects from the shared OpenCL driver; an empty list when the
    OpenCL loader is absent or no platform names Xilinx/AMD FPGA.
    """
    try:
        from ...opencl.oop.platforms import Platforms
        found:List[object] = []
        for platform in Platforms:
            text:str = f"{getattr(platform, 'name', '')} {getattr(platform, 'vendor', '')}".lower()
            if "xilinx" in text or "amd" in text or "xrt" in text:
                found.append(platform)
        return found
    except Exception:
        return []


class Runtime:
    """The bitstream-programming and dispatch side of one FPGA device."""

    def __init__(self, device:"Device")->None:
        self._device:"Device" = device
        self._lock = threading.RLock()
        self._programmed:Optional[str] = None
        self._xclbin:Optional[str] = None
        self._client:Optional["ZynqClient"] = None

    @property
    def device(self)->"Device":
        return self._device

    def _zynq_target(self)->Optional[Tuple[str, int]]:
        """The `(host, port)` of the Zynq agent the device is connected to, or None."""
        connection:Optional[Tuple[str, int]] = getattr(self._device, "connection", None)
        return connection

    def _zynq_client(self)->Optional["ZynqClient"]:
        target:Optional[Tuple[str, int]] = self._zynq_target()
        if target is None:
            return None
        if self._client is None:
            from ..zynq.host import ZynqClient
            self._client = ZynqClient(target[0], target[1])
        return self._client

    def disconnect(self)->None:
        """Close the Zynq client (the device's own `connect()` calls this)."""
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None
            self._programmed = None

    def connected(self)->bool:
        """Whether something is connected to program: a Zynq agent or an XRT card."""
        with self._lock:
            client:Optional["ZynqClient"] = self._zynq_client()
            if client is not None:
                return bool(client.reachable())
        return bool(_opencl_xilinx_platforms())

    def program(self, xclbin_path:str)->None:
        """Make the compiled design ready to run on the connected target.

        Zynq: confirm the board agent is reachable (the bitstream is already loaded
        there; the agent lists the kernels it serves). XRT: confirm the card's OpenCL
        platform exists. Raising `NoFpgaDeviceError` when nothing is connected is the
        documented answer after a successful compile.
        """
        with self._lock:
            client:Optional["ZynqClient"] = self._zynq_client()
            if client is not None:
                deployable:bool = getattr(self._device, "_deploy_config", None) is not None
                if not client.reachable() and not deployable:
                    target:Optional[Tuple[str, int]] = self._zynq_target()
                    shown:str = f"{target[0]}:{target[1]}" if target else "the configured address"
                    raise NoFpgaDeviceError(
                        f"the design for '{self._device.name}' was compiled "
                        f"({xclbin_path}) but the Zynq board agent at {shown} is not "
                        f"reachable: check the Ethernet connection and that the agent is "
                        f"running on the board -- nothing was sent to hardware")
                # A device connected with device.connect() has no agent yet: its first
                # kernel call starts the agent with the kernel's bitstream.
                self._xclbin = xclbin_path
                self._programmed = xclbin_path
                return
            if not self.connected():
                raise NoFpgaDeviceError(
                    f"the design for '{self._device.name}' was compiled "
                    f"({xclbin_path}) but no FPGA device is connected to program: the XRT "
                    f"runtime exposes no Xilinx/AMD OpenCL platform. Connect the FPGA card "
                    f"(and install XRT) and call again -- nothing was sent to hardware")
            self._xclbin = xclbin_path
            self._programmed = xclbin_path
            # When a card is present the XRT OpenCL platform loads the xclbin as its
            # program binary; the kernel objects come from that loaded program. This
            # path is unreachable without a card, so it is where the real XRT wiring
            # belongs once one is available.

    def launch(self, xclbin_path:str, kernel_name:str, args:List[object],
               layout:Optional[Dict[str, object]] = None)->None:
        """Run the programmed design once with the given arguments.

        Zynq: ship the arguments to the board agent over TCP; when the agent does not
        serve `kernel_name` yet -- or serves a different `.xo` digest for it (a body or
        signature edit keeps the C name but changes the artifact) -- build its bitstream
        and flash it (see `zynq/deployment.ensure_kernel`), then launch. The single agent
        connection and the one DDR scratch region are shared, so the whole dispatch runs
        under the device lock: two threads would otherwise interleave registers/buffers.
        XRT: needs the card's program loaded, which does not exist without hardware.
        """
        with self._lock:
            if self._programmed != xclbin_path:
                self.program(xclbin_path)
            client:Optional["ZynqClient"] = self._zynq_client()
            if client is not None:
                from ..zynq.deployment import _xo_digest
                from ..zynq.host import ZynqClientError
                try:
                    kernels:List[str] = client.kernels()
                    digests:Dict[str, str] = client.kernel_digests()
                except ZynqClientError:
                    # Typed at a board that has no agent yet (connect() recorded the address
                    # but the agent starts with the first kernel's bitstream), or one that
                    # went away: the deploy path may bring it up.
                    kernels = []
                    digests = {}
                expected:str = _xo_digest(xclbin_path) if os.path.isfile(xclbin_path) else ""
                served_digest:str = digests.get(kernel_name, "")
                stale:bool = bool(expected and served_digest and served_digest != expected)
                if kernel_name not in kernels or stale:
                    self._deploy_kernel(kernel_name, xclbin_path)
                    fresh:Optional["ZynqClient"] = self._zynq_client()
                    kernels = fresh.kernels() if fresh is not None else []
                    if fresh is None or kernel_name not in kernels:
                        raise NoFpgaDeviceError(
                            f"the Zynq board agent still does not serve kernel '{kernel_name}' "
                            f"for '{self._device.name}' after deploying it (it lists: "
                            f"{', '.join(kernels) or 'none'})")
                    fresh.launch(kernel_name, args, layout=layout)
                    return
                client.launch(kernel_name, args, layout=layout)
                return
            raise NoFpgaDeviceError(
                f"no FPGA device is connected: cannot dispatch kernel '{kernel_name}' for "
                f"'{self._device.name}'")

    def _deploy_kernel(self, kernel_name:str, xo_path:str)->None:
        """Build, flash and register one kernel's bitstream on the connected board."""
        from ..zynq.deployment import ensure_kernel, wait_for_kernel
        ensure_kernel(self._device, kernel_name, xo_path)
        # The agent was restarted with the kernel's AXI-Lite bases: wait for its `hello`.
        if not wait_for_kernel(self._device, kernel_name):
            raise NoFpgaDeviceError(
                f"the Zynq board agent did not come up serving kernel '{kernel_name}' "
                f"after deploying it: check the agent log on the board "
                f"(/root/pygpgpu_agent/agent.log)")
        self._client = self._zynq_client()
        self._programmed = xo_path


__all__ = ["NoFpgaDeviceError", "Runtime", "_opencl_xilinx_platforms"]
