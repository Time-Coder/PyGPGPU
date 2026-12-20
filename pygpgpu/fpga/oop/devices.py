"""One FPGA device -- a Vitis platform -- and the list the selector resolves against.

The device carries what compilation and the launch need: its `name` (the platform file's
stem, `vek280_base`), the platform file's path (`platform_path`) and the Vitis install
root (`vitis_root`) that provides the tools. The device does not hold a hardware handle:
there is no card until the bitstream is programmed, which is what a launch does first.

The device answers the shared `max_work_group_size` / `max_work_item_sizes` limits with
values large enough that the shared work-size derivation never refuses a domain; an HLS
kernel has no thread blocks, so those limits do not bound it.
"""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

from ..kinds import Kind, default_kind_for
from ..toolchains import DEFAULT_TOOLCHAIN, Toolchain, _parse_toolchain
from .discovery import (
    find_platforms,
    find_vitis_root,
    installed_device_list,
    no_platform_message,
    no_vitis_message,
)

if TYPE_CHECKING:
    from .context import Context
    from .runtime import Runtime
    from ..zynq.deployment import DeployConfig


class Device:
    """One FPGA target selectable with `k["fpga:<name>"]` or `k["fpga:<index>"]`.

    A target is either a Vitis **platform** (an `.xpfm`, compiled with `platform=`) or an
    installed **part** (a bare device name like `xc7a200t`, compiled with `part=`). The
    platform knows its board; the part is the minimal target Vitis HLS can synthesize for,
    and it is what the device list falls back to when the installer holds parts but no
    platform for them.
    """

    def __init__(self, name:str, platform_path:Optional[str], vitis_root:str,
                 part:Optional[str] = None,
                 toolchain:Optional[Union[Toolchain, str]] = None)->None:
        self._name:str = name
        self._platform_path:Optional[str] = platform_path
        self._vitis_root:str = vitis_root
        self._part:Optional[str] = part
        self._toolchain:Toolchain = (_parse_toolchain(toolchain) if toolchain is not None
                                     else DEFAULT_TOOLCHAIN)
        self._default_context:Optional["Context"] = None
        self._runtime:Optional["Runtime"] = None
        self._connected:Optional[Tuple[str, int]] = None
        self._deploy_config:Optional["DeployConfig"] = None

    @property
    def name(self)->str:
        return self._name

    @property
    def current_toolchain(self)->Toolchain:
        """The HLS toolchain dialect this device compiles with (read-only).

        A device discovered from the local toolchain carries the dialect that toolchain
        speaks (``Toolchain.VITIS`` for a Vitis platform or part); a kernel compiled for
        this device emits that dialect's generated source and caches its artifact in the
        dialect's own folder. It is decided by discovery, never passed by a caller.
        """
        return self._toolchain

    @property
    def platform_path(self)->Optional[str]:
        """The `.xpfm` file this device compiles against (None for a part-level device)."""
        return self._platform_path

    @property
    def part(self)->Optional[str]:
        """The device the compile targets: a platform's board part or a bare device name."""
        return self._part

    @property
    def is_platform(self)->bool:
        return self._platform_path is not None

    @property
    def vitis_root(self)->str:
        """The Vitis installation root: the directory holding `bin/v++`."""
        return self._vitis_root

    @property
    def vendor(self)->str:
        """Every platform in this backend is AMD/Xilinx's, so `fpga:amd` matches too."""
        return "AMD"

    @property
    def arch(self)->str:
        """The platform name, which is what `fpga:<name>` matching reads."""
        return self._name

    @property
    def unique_key(self)->str:
        """The cache key a compiled kernel is stored under for this device."""
        from ...utils import sanitize_filename
        return sanitize_filename(self._name)

    @property
    def max_work_group_size(self)->int:
        """A large bound: HLS has no thread-group limit to enforce here."""
        return 1024

    @property
    def max_work_item_sizes(self)->Tuple[int, int, int]:
        return (1024, 1024, 64)

    @property
    def default_context(self)->"Context":
        from .context import Context
        if self._default_context is None:
            self._default_context = Context(self)
        return self._default_context

    def create_context(self)->"Context":
        from .context import Context
        return Context(self)

    @property
    def runtime(self)->"Runtime":
        """The bitstream-programming / dispatch manager for this device (`runtime.py`)."""
        from .runtime import Runtime
        if self._runtime is None:
            self._runtime = Runtime(self)
        return self._runtime

    @property
    def connection(self)->Optional[Tuple[str, int]]:
        """The Zynq board agent target `connect()` set (`(host, port)`), or None."""
        return self._connected

    @property
    def default_kind(self)->Kind:
        """The transport this device's part uses when `connect()` is given no `kind`.

        Follows from what the part can do: a part with a hard processor (Zynq-7000,
        Zynq UltraScale+, Versal) defaults to the Linux agent; a pure programmable-logic
        part such as `xc7a200t` cannot run that agent and defaults to the host-driven
        JTAG bridge. An explicit `kind` on `connect(...)` always wins.
        """
        return default_kind_for(self._part or self._name)

    def connect(self, address:str, *, user:Optional[str] = None,
                port:Optional[int] = None, board_part:str = "",
                remote_dir:str = "/root/pygpgpu_agent", map_dir:str = "",
                ddr_base:int = 0x10000000, ddr_size:int = 0x01000000,
                outdir:Optional[str] = None, vivado:Optional[str] = None,
                xsdb:Optional[str] = None, ssh:str = "ssh", scp:str = "scp",
                kind:Optional[Union[Kind, str]] = None,
                build_tcl:Optional[str] = None)->"Device":
        """Attach this device to a board at `address` (`[user@]host[:port]`).

        Records the target and the deployment settings the first kernel call needs
        (`board_part`, tool paths, DDR scratch); the call does the rest the first time a
        kernel is invoked on this device: pushes the agent over SSH, builds and flashes
        the kernel's bitstream, starts the agent and launches. Nothing is required to be
        running at the address yet. Returns the device, so
        `get_device("fpga:xc7z020").connect("192.168.1.50:9000", board_part=...)` chains
        into a call. Use `deploy_status()` to see whether the board is attached and
        current, or `deploy(...)` to push the agent right away.

        `kind` is the transport (`Kind`, its value or its name). When it is omitted the
        device's part decides: a Zynq-7000 part uses the Linux agent, a pure PL part like
        `xc7a200t` the JTAG bridge (see `default_kind`). `build_tcl` is the Vivado script
        that packages a kernel `.xo` into the bitstream; default is the Zynq-7020
        template this package ships.
        """
        from ..zynq.deployment import make_config
        config:DeployConfig = make_config(
            address, user=user, port=port, board_part=board_part, remote_dir=remote_dir,
            map_dir=map_dir, ddr_base=ddr_base, ddr_size=ddr_size, outdir=outdir,
            vivado=vivado, xsdb=xsdb, ssh=ssh, scp=scp, kind=kind, build_tcl=build_tcl,
            part=self._part or self._name)
        self.disconnect()
        self._deploy_config = config
        self._connected = (config.host, config.port)
        return self

    def disconnect(self)->None:
        """Drop the connection `connect()` made (the device is left as it was found)."""
        self._connected = None
        if self._runtime is not None:
            self._runtime.disconnect()

    def deploy(self, address:str, *, user:Optional[str] = None,
               port:Optional[int] = None, board_part:str = "",
               remote_dir:str = "/root/pygpgpu_agent", map_dir:str = "",
               ddr_base:int = 0x10000000, ddr_size:int = 0x01000000,
               outdir:Optional[str] = None, vivado:Optional[str] = None,
               xsdb:Optional[str] = None, ssh:str = "ssh", scp:str = "scp",
               force:bool = False, kind:Optional[Union[Kind, str]] = None,
               build_tcl:Optional[str] = None)->"Device":
        """`connect(...)` plus pushing the agent now (the first kernel call does this anyway)."""
        from ..zynq.deployment import deploy
        return deploy(self, address, user=user, port=port, board_part=board_part,
                      remote_dir=remote_dir, map_dir=map_dir, ddr_base=ddr_base,
                      ddr_size=ddr_size, outdir=outdir, vivado=vivado, xsdb=xsdb,
                      ssh=ssh, scp=scp, force=force, kind=kind, build_tcl=build_tcl)

    def deploy_status(self)->object:
        """Whether this device is attached to a board with the current agent, without deploying.

        Returns a `DeployStatus`: `reachable`, `agent_current`, `kernels`, `agent_version`,
        `address`, and `deployed` (reachable and the agent is this checkout's version).
        """
        from ..zynq.deployment import deploy_status
        return deploy_status(self)

    def __repr__(self)->str:
        return f"<fpga.Device {self._name!r}>"


def _enumerate_devices(root:str)->List[Device]:
    """Every FPGA target this Vitis install can compile for, in a stable order.

    First the platforms whose part is in the installed device set (``find_platforms``),
    then the installed devices themselves as part-level targets -- a device the
    installer put on this machine can be compiled with ``part=<device>`` even when no
    platform ships for it.
    """
    devices:List[Device] = [Device(name, path, root) for name, path in find_platforms(root)]
    seen:set = {device.name.lower() for device in devices}
    for _family, name in installed_device_list(root):
        lowered:str = name.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        devices.append(Device(name, None, root, part=name))
    return devices


class MetaDevices(type):
    """The device list, enumerated once per process from the Vitis toolchain."""

    __devices:List[Device] = []
    __initialized:bool = False
    __lock = threading.Lock()
    __failure:Optional[str] = None

    def __fetch(self)->List[Device]:
        if MetaDevices.__initialized:
            if MetaDevices.__failure is not None:
                raise RuntimeError(MetaDevices.__failure)
            return MetaDevices.__devices
        with MetaDevices.__lock:
            if MetaDevices.__initialized:
                if MetaDevices.__failure is not None:
                    raise RuntimeError(MetaDevices.__failure)
                return MetaDevices.__devices
            try:
                root:Optional[str] = find_vitis_root()
                if root is None:
                    MetaDevices.__failure = no_vitis_message()
                else:
                    MetaDevices.__devices = _enumerate_devices(root)
                    if not MetaDevices.__devices:
                        MetaDevices.__failure = no_platform_message(root)
            finally:
                MetaDevices.__initialized = True
            if MetaDevices.__failure is not None:
                raise RuntimeError(MetaDevices.__failure)
            return MetaDevices.__devices

    def __len__(self)->int:
        return len(self.__fetch())

    def __iter__(self):
        return iter(self.__fetch())

    def __getitem__(self, index:int)->Device:
        return self.__fetch()[index]

    def device(self, keyword:str)->Device:
        devices:List[Device] = self.__fetch()
        lowered:str = keyword.lower()
        if lowered.isdigit():
            return devices[int(lowered)]
        matches:List[Device] = [d for d in devices if lowered in d.name.lower()]
        if not matches:
            available:str = ", ".join(d.name for d in devices)
            raise ValueError(f"no fpga device matches '{keyword}'; available: {available}")
        return matches[0]


class Devices(metaclass=MetaDevices):
    pass


def platforms()->List[Tuple[str, str]]:
    """`(platform_name, xpfm_path)` pairs provided by the installed toolchain.

    An empty list when Vitis is not installed (the same "nothing present" answer other
    probes use: the failure is only raised where a device is actually requested).
    """
    try:
        return [(d.name, d.platform_path) for d in Devices]
    except Exception:
        return []


__all__ = ["Device", "Devices", "platforms", "no_vitis_message"]
