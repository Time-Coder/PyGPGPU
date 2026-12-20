"""One-time deployment of a Zynq board: push the agent, build and flash a kernel bitstream.

Two steps, split by what they depend on:

* **`deploy(device, address, ...)`** -- the board-level setup, independent of any kernel:
  copies the agent files to the board over SSH, checks `python3` is there, records the
  connection settings (board part, tool paths, DDR scratch) on the device, and attaches
  the device (`device.connect(address)`). Safe to call once per board.
* **`ensure_kernel(device, kernel_name, xo)`** -- what a kernel call triggers when the
  agent does not serve that kernel yet: synthesizes a bitstream that contains the HLS
  IP (`build_bitstream.tcl` in Vivado), flashes it over JTAG (`xsdb`), drops the
  kernel's register map on the board, restarts the agent with the kernel's AXI-Lite
  base addresses, and lets the caller reconnect. Everything here is per kernel.

Tool paths default to what a Vitis/Vivado install provides (`vivado`/`xsdb` next to the
Vitis root, or `XILINX_VIVADO`), and can be overridden through `deploy(...)`.
"""
from __future__ import annotations

import json
import os
import posixpath
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

from .register_map import write_map_json
from .version import AGENT_FILES  # re-exported below
from . import version as _version
from ..kinds import DEFAULT_KIND, Kind, resolve_kind

if TYPE_CHECKING:
    from ..oop.devices import Device

DEFAULT_REMOTE_DIR: str = "/root/pygpgpu_agent"
DEFAULT_PORT: int = 9000
DEFAULT_DDR_BASE: int = 0x10000000
DEFAULT_DDR_SIZE: int = 0x01000000
DEFAULT_AXI_SIZE: int = 0x10000

_ZYNQ_DIR: str = os.path.dirname(os.path.abspath(__file__))
_BUILD_TCL: str = os.path.join(_ZYNQ_DIR, "build_bitstream.tcl")


class DeployError(RuntimeError):
    """A deployment step failed (the message names the command and its output)."""


@dataclass
class DeployConfig:
    """What `connect()`/`deploy()` recorded for the per-kernel step (`ensure_kernel`)."""
    host: str
    port: int = DEFAULT_PORT
    user: Optional[str] = None
    board_part: str = ""
    remote_dir: str = DEFAULT_REMOTE_DIR
    map_dir: str = field(default="")
    ddr_base: int = DEFAULT_DDR_BASE
    ddr_size: int = DEFAULT_DDR_SIZE
    outdir: Optional[str] = None
    vivado: Optional[str] = None
    xsdb: Optional[str] = None
    ssh: str = "ssh"
    scp: str = "scp"
    kind: Kind = DEFAULT_KIND
    build_tcl: Optional[str] = None

    def resolved_map_dir(self)->str:
        return self.map_dir or posixpath.join(self.remote_dir, "maps")


@dataclass
class DeployStatus:
    """What `deploy_status()` found: is the board attached, agent current, which kernels served.

    `reachable` is whether the device's agent answered `hello`; `agent_current` compares
    the agent's digest (`agent_version`) with this checkout's agent files (None when the
    agent is unreachable or predates the digest); `kernels` is what the agent serves.
    """
    address: Optional[str] = None
    reachable: bool = False
    agent_current: Optional[bool] = None
    kernels: List[str] = field(default_factory=list)
    agent_version: Optional[str] = None

    @property
    def deployed(self)->bool:
        """Whether the device is attached to a reachable board with the current agent."""
        return self.reachable and bool(self.agent_current)


# ---------------------------------------------------------------------------
# Running commands (the one seam tests replace)
# ---------------------------------------------------------------------------

def _run(argv:List[str], timeout:float = 3600.0) -> Tuple[int, str]:
    """Run a tool; returns `(returncode, combined output)`. The one place subprocess is used."""
    try:
        completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise DeployError(
            f"'{argv[0]}' was not found on PATH: install it or pass its path to connect()") from None
    except subprocess.TimeoutExpired:
        raise DeployError(f"'{argv[0]}' timed out after {timeout:.0f}s") from None
    return completed.returncode, (completed.stdout or "") + (completed.stderr or "")


def _ssh_argv(config:DeployConfig, remote_command:str, tool:Optional[str] = None)->List[str]:
    target:str = f"{config.user}@{config.host}" if config.user else config.host
    return [tool or config.ssh, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            target, remote_command]


def _scp_argv(config:DeployConfig, sources:List[str], remote:str)->List[str]:
    target:str = f"{config.user}@{config.host}:{remote}" if config.user else f"{config.host}:{remote}"
    return [config.scp, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            *sources, target]


def _check(result:Tuple[int, str], what:str)->str:
    returncode:int = result[0]
    output:str = result[1]
    if returncode != 0:
        raise DeployError(f"{what} failed (exit {returncode}):\n{output.strip()[-2000:]}")
    return output


# ---------------------------------------------------------------------------
# Tool discovery
# ---------------------------------------------------------------------------

def _find_tool(name:str, configured:Optional[str], vitis_root:str = "")->str:
    """A Vivado-side tool (`vivado`, `xsdb`): explicit, `XILINX_VIVADO`, or beside Vitis."""
    if configured:
        return configured
    candidate:str = shutil.which(name) or ""
    if candidate:
        return candidate
    roots:List[str] = []
    if vitis_root:
        roots.append(os.path.dirname(os.path.dirname(os.path.abspath(vitis_root))))
    if os.environ.get("XILINX_VIVADO"):
        roots.append(os.path.dirname(os.environ["XILINX_VIVADO"]))
    for root in roots:
        for exe in (name + (".bat" if os.name == "nt" else ""), name):
            path:str = os.path.join(root, "Vivado", "bin", exe)
            if os.path.isfile(path):
                return path
    return name


# ---------------------------------------------------------------------------
# Board-level: deploy()
# ---------------------------------------------------------------------------

def parse_address(address:str, default_port:int = DEFAULT_PORT
                  )->Tuple[Optional[str], str, int]:
    """`[user@]host[:port]` -> `(user, host, port)`."""
    text:str = (address or "").strip()
    if not text:
        raise ValueError("deploy() needs a board address like [user@]host[:port]")
    user:Optional[str] = None
    if "@" in text:
        user, text = text.split("@", 1)
    host:str = text
    port:int = default_port
    if ":" in text:
        host, port_text = text.rsplit(":", 1)
        if not port_text.strip().isdigit():
            raise ValueError(f"bad port in board address {address!r}")
        port = int(port_text)
    if not host:
        raise ValueError(f"bad board address {address!r}")
    return user or None, host, port


def _probe(host:str, port:int)->DeployStatus:
    """Ask the agent at `(host, port)` `hello` (short timeout) -> DeployStatus."""
    from .host import ZynqClient, ZynqClientError
    client = ZynqClient(host, port, timeout=3.0)
    try:
        client.hello()
    except ZynqClientError:
        return DeployStatus(address=f"{host}:{port}")
    version:Optional[str] = client.agent_version
    return DeployStatus(
        address=f"{host}:{port}",
        reachable=True,
        agent_current=(version == _version.agent_fingerprint()),
        kernels=client.kernels(),
        agent_version=version)


def deploy_status(device:"Device")->DeployStatus:
    """Probe the board this device is attached to: reachable? agent current? kernels?

    Reads the device's connection (`device.connection`, set by `connect()`/`deploy()`)
    and asks the agent `hello` with a short timeout. No deployment happens here.
    """
    connection:Optional[Tuple[str, int]] = getattr(device, "connection", None)
    if connection is None:
        return DeployStatus()
    return _probe(connection[0], connection[1])


def make_config(address:str, *, user:Optional[str] = None,
                port:Optional[int] = None, board_part:str = "",
                remote_dir:str = DEFAULT_REMOTE_DIR, map_dir:str = "",
                ddr_base:int = DEFAULT_DDR_BASE, ddr_size:int = DEFAULT_DDR_SIZE,
                outdir:Optional[str] = None, vivado:Optional[str] = None,
                xsdb:Optional[str] = None, ssh:str = "ssh", scp:str = "scp",
                kind:Union[Kind, str, None] = None, build_tcl:Optional[str] = None,
                part:Optional[str] = None)->DeployConfig:
    """Parse `address` (`[user@]host[:port]`) and the deploy settings into a DeployConfig.

    `kind` names the transport (`Kind`, its value or its name). When it is omitted the
    part decides (`part`: the device's part or name): a part with a hard processor
    (Zynq-7000, Zynq UltraScale+, Versal) uses the Linux agent, a pure PL part like
    `xc7a200t` the host-driven JTAG bridge. Only the Linux agent transport is implemented
    today. `build_tcl` is the Vivado script that packages a kernel `.xo` into the
    bitstream (default: the Zynq-7020 template beside this module).
    """
    parsed:Kind = resolve_kind(part, kind)
    if parsed is not Kind.LINUX_AGENT:
        raise NotImplementedError(
            f"kind {parsed.value!r} is not implemented yet (implemented today: "
            f"{Kind.LINUX_AGENT.value})")
    parsed_user, host, parsed_port = parse_address(address, DEFAULT_PORT)
    return DeployConfig(
        host=host, port=port if port is not None else parsed_port,
        user=user or parsed_user, board_part=board_part, remote_dir=remote_dir,
        map_dir=map_dir, ddr_base=ddr_base, ddr_size=ddr_size, outdir=outdir,
        vivado=vivado, xsdb=xsdb, ssh=ssh, scp=scp, kind=parsed, build_tcl=build_tcl)


def ensure_board(device:"Device", force:bool = False)->None:
    """Push the agent files to the board when its agent is absent or not this checkout's.

    Reads `device._deploy_config` (set by `device.connect()`). An agent that already
    answers `hello` with `agent_fingerprint()` is left alone (`force=True` copies anyway).
    """
    config:Optional[DeployConfig] = getattr(device, "_deploy_config", None)
    if config is None:
        raise DeployError(
            "this device has no Zynq board target: call "
            "device.connect(address, board_part=...) first")
    probe:DeployStatus = _probe(config.host, config.port)
    if not force and probe.reachable and probe.agent_current:
        return
    remote_maps:str = config.resolved_map_dir()
    # 1. The remote directories + an empty package __init__.py so `-m <pkg>.agent_main`
    #    resolves the relative imports in the agent modules.
    _check(_run(_ssh_argv(
        config,
        f"mkdir -p {config.remote_dir} {remote_maps} && "
        f": > {posixpath.join(config.remote_dir, '__init__.py')} && "
        f"python3 -V")), "preparing the board directory over ssh")
    # 2. Copy the agent files.
    _check(_run(_scp_argv(
        config, [os.path.join(_ZYNQ_DIR, name) for name in AGENT_FILES],
        config.remote_dir + "/")), "copying the agent files to the board")


def deploy(device:"Device", address:str, *, user:Optional[str] = None,
           port:Optional[int] = None, board_part:str = "",
           remote_dir:str = DEFAULT_REMOTE_DIR, map_dir:str = "",
           ddr_base:int = DEFAULT_DDR_BASE, ddr_size:int = DEFAULT_DDR_SIZE,
           outdir:Optional[str] = None, vivado:Optional[str] = None,
           xsdb:Optional[str] = None, ssh:str = "ssh", scp:str = "scp",
           force:bool = False, kind:Union[Kind, str, None] = None,
           build_tcl:Optional[str] = None)->"Device":
    """Connect the device to a board and push the agent now (the explicit one-shot).

    Same as `device.connect(address, ...settings...)` followed by `ensure_board(device)`:
    the first kernel call does this anyway, so this is only for doing it in advance.
    """
    device.connect(address, user=user, port=port, board_part=board_part,
                   remote_dir=remote_dir, map_dir=map_dir, ddr_base=ddr_base,
                   ddr_size=ddr_size, outdir=outdir, vivado=vivado, xsdb=xsdb,
                   ssh=ssh, scp=scp, kind=kind, build_tcl=build_tcl)
    ensure_board(device, force=force)
    return device


# ---------------------------------------------------------------------------
# Kernel-level: ensure_kernel()
# ---------------------------------------------------------------------------

def _parse_build_output(output:str)->Dict[str, str]:
    """The `KEY=VALUE` lines `build_bitstream.tcl` prints."""
    values:Dict[str, str] = {}
    for line in output.splitlines():
        stripped:str = line.strip()
        for key in ("CONTROL_BASE", "CONTROL_R_BASE", "BITSTREAM"):
            if stripped.startswith(key + "="):
                values[key] = stripped.split("=", 1)[1].strip()
    return values


def _restart_agent(config:DeployConfig, control_base:int, control_r_base:int)->None:
    """(Re)start the board agent with the kernel's AXI-Lite bases."""
    package:str = posixpath.basename(config.remote_dir.rstrip("/"))
    parent:str = posixpath.dirname(config.remote_dir.rstrip("/")) or "/"
    log:str = posixpath.join(config.remote_dir, "agent.log")
    command:str = (
        f"pkill -f {package}.agent_main || true; "
        f"cd {parent} && PYTHONPATH={parent} nohup python3 -m {package}.agent_main "
        f"--control {control_base:#x} --control-r {control_r_base:#x} "
        f"--ddr {config.ddr_base:#x} --ddr-size {config.ddr_size:#x} "
        f"--map-dir {config.resolved_map_dir()} --port {config.port} "
        f"> {log} 2>&1 & echo started")
    _check(_run(_ssh_argv(config, command)), "starting the board agent over ssh")


def _xo_digest(path:str)->str:
    import hashlib
    digest = hashlib.md5()
    try:
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(1 << 20)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()[:16]


def _cached_build(outdir:str, kernel_name:str, xo_digest:str, part:str,
                  board_part:str)->Optional[Dict[str, str]]:
    """A previous build of the same kernel for the same part, if its bitstream still exists."""
    marker:str = os.path.join(outdir, f"{kernel_name}.build.json")
    try:
        with open(marker, "r", encoding="utf-8") as handle:
            data:object = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if (data.get("xo_digest") != xo_digest or data.get("part") != part
            or data.get("board_part") != board_part):
        return None
    bitstream:object = data.get("bitstream")
    if not isinstance(bitstream, str) or not os.path.isfile(bitstream):
        return None
    return {key: str(data.get(key, "")) for key in
            ("CONTROL_BASE", "CONTROL_R_BASE", "BITSTREAM")}


def ensure_kernel(device:"Device", kernel_name:str, xo_path:str)->None:
    """Make the board serve `kernel_name`: build its bitstream, flash it, update the agent.

    Called by the runtime when the agent's `hello` does not list `kernel_name`. Requires a
    ``deploy()`` on this device (the settings: board part, tool paths, remote directory).
    A bitstream built earlier for the same `.xo` and part (marker in the output
    directory, bitstream still on disk) is reused: only the flash and the agent restart
    repeat.
    """
    config:Optional[DeployConfig] = getattr(device, "_deploy_config", None)
    if config is None:
        raise DeployError(
            f"the board does not serve kernel '{kernel_name}' and this device has no Zynq "
            f"board target: call device.connect(address, board_part=...) first, or load a "
            f"bitstream that contains the kernel")
    if not os.path.isfile(xo_path):
        raise DeployError(f"the compiled HLS artifact for '{kernel_name}' is missing: {xo_path}")
    ensure_board(device)
    part:str = device.part or device.name
    outdir:str = config.outdir or os.path.join(tempfile.gettempdir(), "pygpgpu_zynq",
                                               kernel_name)
    os.makedirs(outdir, exist_ok=True)
    xo_digest:str = _xo_digest(xo_path)
    cached:Optional[Dict[str, str]] = _cached_build(outdir, kernel_name, xo_digest, part,
                                                    config.board_part)
    xsdb:str = _find_tool("xsdb", config.xsdb, device.vitis_root)
    if cached is not None:
        values:Dict[str, str] = cached
    else:
        vivado:str = _find_tool("vivado", config.vivado, device.vitis_root)
        # 1. Synthesize the bitstream: the HLS IP + the PS + the AXI wiring (build_bitstream.tcl).
        returncode, output = _run(
            [vivado, "-mode", "batch", "-source", config.build_tcl or _BUILD_TCL,
             "-tclargs", part, xo_path,
             outdir, config.board_part])
        _check((returncode, output), f"building the bitstream for '{kernel_name}' with Vivado")
        values = _parse_build_output(output)
        try:
            with open(os.path.join(outdir, f"{kernel_name}.build.json"), "w",
                      encoding="utf-8") as handle:
                json.dump({"xo_digest": xo_digest, "part": part,
                           "board_part": config.board_part,
                           "bitstream": values.get("BITSTREAM", ""),
                           "CONTROL_BASE": values.get("CONTROL_BASE", ""),
                           "CONTROL_R_BASE": values.get("CONTROL_R_BASE", "")}, handle)
        except OSError:
            pass
    try:
        control_base:int = int(values["CONTROL_BASE"], 0)
        control_r_base:int = int(values["CONTROL_R_BASE"], 0)
        bitstream:str = values["BITSTREAM"]
    except KeyError as missing:
        raise DeployError(
            f"the Vivado build printed no {missing} line: cannot tell the agent where the "
            f"kernel registers are") from None

    # 2. The kernel's register map (from the .xo's hw.h), plus the bases the build printed.
    map_path:str = os.path.join(outdir, f"{kernel_name}.json")
    if not write_map_json(xo_path, map_path):
        raise DeployError(f"the .xo {xo_path} carries no driver header (x*_hw.h): "
                          f"cannot build the register map")
    try:
        with open(map_path, "r", encoding="utf-8") as handle:
            data:object = json.load(handle)
    except (OSError, ValueError):
        data = {}
    if isinstance(data, dict):
        data["control_base"] = control_base
        data["control_r_base"] = control_r_base
        with open(map_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    # 3. Flash the bitstream over JTAG.
    _check(_run([xsdb, "-eval", f"connect; fpga -file {bitstream}"]),
           f"flashing {bitstream} over JTAG with xsdb")

    # 4. Drop the register map on the board and restart the agent with the new bases.
    _check(_run(_scp_argv(config, [map_path], config.resolved_map_dir() + "/")),
           "copying the kernel register map to the board")
    _restart_agent(config, control_base, control_r_base)


def wait_for_kernel(device:"Device", kernel_name:str, timeout:float = 15.0)->bool:
    """Wait until the board agent's `hello` lists `kernel_name` (agent just restarted)."""
    runtime = device.runtime
    runtime.disconnect()
    deadline:float = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if runtime.connected():
                client = runtime._zynq_client()
                if client is not None and kernel_name in client.kernels():
                    return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


__all__ = [
    "AGENT_FILES", "DeployConfig", "DeployError", "deploy", "ensure_kernel",
    "parse_address", "wait_for_kernel",
]
