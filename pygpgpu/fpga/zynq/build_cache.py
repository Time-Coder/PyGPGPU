"""The per-kernel bitstream build cache and the tool/version facts its key carries.

`ensure_kernel` runs Vivado to build one bitstream per kernel. The result is cached in
a `<kernel>.build.json` marker in the output directory so a repeat deploy only reflashes
and restarts the agent. The marker's key covers everything that changes the produced
bitstream: the `.xo` digest, the part and board part, the build TCL script's own digest
(editing a custom `build_tcl` used to reuse the old bitstream) and the Vivado version.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from typing import Callable, Dict, List, Optional, Tuple


def file_digest(path: str) -> str:
    """A short digest of a file's bytes ("" when the file cannot be read)."""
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


def xo_digest(path: str) -> str:
    """The `.xo` artifact's identity digest ("" when it cannot be read)."""
    return file_digest(path)


def vivado_version(vivado: str,
                   run: Callable[..., Tuple[int, str]]) -> str:
    """The installed Vivado version string ("" when it cannot be determined).

    The version is read from the install layout first (`.../Vivado/<version>/bin/vivado`
    names its release in the directory), which costs no subprocess; a tool that is not a
    real file on disk (a test double) answers "". Only a real executable outside that
    layout is asked `-version`.
    """
    resolved: str = vivado if os.path.isfile(vivado) else (shutil.which(vivado) or "")
    if not resolved:
        return ""
    parts: List[str] = os.path.abspath(resolved).replace("\\", "/").split("/")
    for index, part in enumerate(parts):
        if part.lower() == "vivado" and index + 1 < len(parts) - 1:
            candidate: str = parts[index + 1]
            if candidate[:1].isdigit():
                return candidate
    try:
        returncode, output = run([resolved, "-version"], timeout=30.0)
    except Exception:  # noqa: BLE001 - a version query must never fail the deploy
        return ""
    if returncode != 0:
        return ""
    return next((line.strip() for line in output.splitlines() if line.strip()), "")


def cached_build(outdir: str, kernel_name: str, xo_md5: str, part: str,
                 board_part: str, tcl_md5: str = "",
                 vivado_release: str = "") -> Optional[Dict[str, str]]:
    """A previous build of the same kernel for the same part, if its bitstream still exists.

    The marker records the `.xo` digest, the part/board part, the build TCL's digest and
    the Vivado version: editing a custom `build_tcl` or switching the installed Vivado
    therefore invalidates the cached bitstream instead of reusing the old one.
    """
    marker: str = os.path.join(outdir, f"{kernel_name}.build.json")
    try:
        with open(marker, "r", encoding="utf-8") as handle:
            data: object = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if (data.get("xo_digest") != xo_md5 or data.get("part") != part
            or data.get("board_part") != board_part
            or data.get("tcl_digest") != tcl_md5
            or data.get("vivado_version") != vivado_release):
        return None
    bitstream: object = data.get("bitstream")
    if not isinstance(bitstream, str) or not os.path.isfile(bitstream):
        return None
    return {key: str(data.get(key, "")) for key in
            ("CONTROL_BASE", "CONTROL_R_BASE", "BITSTREAM")}


def write_build_marker(outdir: str, kernel_name: str, xo_md5: str, part: str,
                       board_part: str, tcl_md5: str, vivado_release: str,
                       values: Dict[str, str]) -> None:
    """Record the build marker for a freshly built bitstream."""
    try:
        with open(os.path.join(outdir, f"{kernel_name}.build.json"), "w",
                  encoding="utf-8") as handle:
            json.dump({"xo_digest": xo_md5, "part": part,
                       "board_part": board_part,
                       "tcl_digest": tcl_md5,
                       "vivado_version": vivado_release,
                       "bitstream": values.get("BITSTREAM", ""),
                       "CONTROL_BASE": values.get("CONTROL_BASE", ""),
                       "CONTROL_R_BASE": values.get("CONTROL_R_BASE", "")}, handle)
    except OSError:
        pass


__all__ = ["file_digest", "xo_digest", "vivado_version", "cached_build",
           "write_build_marker"]
