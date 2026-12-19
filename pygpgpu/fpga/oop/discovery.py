"""The Vitis install discovery and the FPGA device (platform) list.

A *platform* is a Vitis platform file (``*.xpfm``): it names a board/part the toolchain
can build for. The device list is built from the platform directories of the Vitis
installation plus any directories in ``PLATFORM_REPO_PATHS``, which is how Vitis itself
finds platforms -- the same list ``platforminfo --list`` prints.

A platform is listed only when its board's part is **installed**: the Vitis installer can
hold platforms for parts whose device data was not chosen at install time, and `v++`
then refuses them at compile time (``HLS 200-1023 Part '...' is not supported``). The
installed set is ``<Vitis>/data/installed.devices`` (a JSON family/device list, also
mirrored in the sibling Vivado install); the platform's part comes from the ``.xsa`` the
``.xpfm`` names (``xsa.xml`` holds ``Part="..."``). When ``installed.devices`` is absent
there is nothing to filter against and every platform is listed.
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from typing import List, Optional, Set, Tuple

_XSA_PART = re.compile(r'Part="([^"]+)"')


# The directory names a Vitis platform installation ships its platforms under, relative
# to the Vitis root (``XILINX_VITIS``): the base platforms and the installed platforms.
_PLATFORM_DIRS:Tuple[str, ...] = ("base_platforms", "platforms")

# Conventional install roots, tried when XILINX_VITIS is not set: the Linux defaults
# first (Xilinx's own convention), then the Windows drive-letter layout, scanning each
# root's version directories newest first.
_LINUX_VITIS_ROOTS:Tuple[str, ...] = ("/opt/Xilinx/Vitis", "/tools/Xilinx/Vitis", "/opt/xilinx/Vitis")
_WINDOWS_VITIS_ROOTS:Tuple[str, ...] = (r"C:\Xilinx\Vitis", r"D:\Xilinx\Vitis", r"E:\Xilinx\Vitis",
                                        r"D:\AMDDesignTools", r"C:\AMDDesignTools", r"E:\AMDDesignTools")


def find_vitis_root()->Optional[str]:
    """The Vitis installation root, or None when no toolchain is installed.

    ``XILINX_VITIS`` wins when set (it is what ``settings64.bat``/``.sh`` sets). Without it
    the conventional roots are scanned, newest version directory first, and a directory
    counts as a Vitis root when its ``bin`` folder holds the ``v++`` wrapper.
    """
    configured:str = os.environ.get("XILINX_VITIS", "").strip()
    if configured:
        return configured if _has_vpp(configured) else None
    candidates:List[str] = []
    if os.name == "nt":
        for pattern_root in _WINDOWS_VITIS_ROOTS:
            candidates.extend(_version_children(pattern_root))
            direct:str = os.path.join(pattern_root, "Vitis")
            candidates.append(direct)
    else:
        for root in _LINUX_VITIS_ROOTS:
            candidates.append(root)
            candidates.extend(_version_children(root))
    for candidate in candidates:
        if _has_vpp(candidate):
            return candidate
    return None


def _has_vpp(root:str)->bool:
    """Whether `root` is a Vitis installation (its bin/ holds the v++ wrapper)."""
    bin_dir:str = os.path.join(root, "bin")
    return (os.path.isfile(os.path.join(bin_dir, "v++.bat"))
            or os.path.isfile(os.path.join(bin_dir, "v++")))


def _version_children(root:str)->List[str]:
    """Every version directory under a Xilinx install root, newest first."""
    if not os.path.isdir(root):
        return []
    children:List[str] = []
    try:
        for name in os.listdir(root):
            path:str = os.path.join(root, name)
            if os.path.isdir(path) and os.path.isdir(os.path.join(path, "Vitis")):
                children.append(os.path.join(path, "Vitis"))
    except OSError:
        return []
    return sorted(children, reverse=True)


def platform_search_dirs(vitis_root:str)->List[str]:
    """The directories a platform (`.xpfm`) is looked for in, in order."""
    directories:List[str] = []
    for name in _PLATFORM_DIRS:
        candidate:str = os.path.join(vitis_root, name)
        if os.path.isdir(candidate):
            directories.append(candidate)
    for entry in os.environ.get("PLATFORM_REPO_PATHS", "").split(os.pathsep):
        entry = entry.strip()
        if entry and os.path.isdir(entry):
            directories.append(entry)
    return directories


def _platform_files_in(directory:str)->List[str]:
    """Every `.xpfm` file in a search directory (one level deep per platform folder)."""
    found:List[str] = []
    try:
        for name in sorted(os.listdir(directory)):
            candidate:str = os.path.join(directory, name)
            if name.endswith(".xpfm") and os.path.isfile(candidate):
                found.append(candidate)
            elif os.path.isdir(candidate):
                for inner in sorted(os.listdir(candidate)):
                    if inner.endswith(".xpfm"):
                        path:str = os.path.join(candidate, inner)
                        if os.path.isfile(path):
                            found.append(path)
    except OSError:
        return found
    return found


def _installed_devices_file(vitis_root:str)->Optional[str]:
    """The `installed.devices` file for this install, or None when there is none."""
    candidates:List[str] = [
        os.path.join(vitis_root, "data", "installed.devices"),
        os.path.join(os.path.dirname(vitis_root.rstrip("\\/")), "Vivado", "data", "installed.devices"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return None


def installed_device_list(vitis_root:str)->List[Tuple[str, str]]:
    """The `(family, device)` pairs the installer put on this machine, in file order.

    Empty when `installed.devices` is absent or unreadable. A family/device pair is what a
    part-level device is named after: the device (`xc7a200t`) works as `part=` for
    `v++ --compile --mode hls` (the toolchain fills in the default package/speed).
    """
    path:Optional[str] = _installed_devices_file(vitis_root)
    if path is None:
        return []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data:object = json.load(handle)
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    families:object = data.get("families")
    if not isinstance(families, list):
        return []
    pairs:List[Tuple[str, str]] = []
    for family in families:
        if not isinstance(family, dict):
            continue
        family_name:str = str(family.get("name", ""))
        devices:object = family.get("devices")
        if isinstance(devices, list):
            for device in devices:
                pairs.append((family_name, str(device)))
    return pairs


def installed_device_names(vitis_root:str)->Optional[Set[str]]:
    """The lowercased device names the installer put on this machine, or None if unknown.

    ``installed.devices`` is a JSON object whose ``families`` carry a ``devices`` list
    (`xc7a100t`, ...). None means the file is absent or unreadable: the caller then has
    no evidence a platform is unsupported and lists it anyway.
    """
    path:Optional[str] = _installed_devices_file(vitis_root)
    if path is None:
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data:object = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    families:object = data.get("families")
    if not isinstance(families, list):
        return None
    names:Set[str] = set()
    for family in families:
        if not isinstance(family, dict):
            continue
        devices:object = family.get("devices")
        if isinstance(devices, list):
            names.update(str(device).lower() for device in devices)
    return names


def platform_part(xpfm_path:str)->Optional[str]:
    """The part a platform's `.xsa` names, or None when it cannot be read.

    The `.xpfm` lists `<sdx:hardwarePlatform sdx:path="hw" sdx:name="hw.xsa"/>`; the
    `.xsa` next to it is a zip whose `xsa.xml` carries `<Board ... Part="..."/>`.
    """
    import zipfile
    ns:str = "{http://www.xilinx.com/sdx}"
    try:
        tree = ET.parse(xpfm_path)
    except (OSError, ET.ParseError):
        return None
    base:str = os.path.dirname(os.path.abspath(xpfm_path))
    for hardware in tree.iter(ns + "hardwarePlatform"):
        path:str = hardware.get(ns + "path") or ""
        name:str = hardware.get(ns + "name") or ""
        xsa_path:str = os.path.join(base, path, name) if path or name else ""
        if not xsa_path or not os.path.isfile(xsa_path):
            continue
        try:
            with zipfile.ZipFile(xsa_path) as archive:
                if "xsa.xml" not in archive.namelist():
                    continue
                text:str = archive.read("xsa.xml").decode("utf-8", "replace")
        except (OSError, zipfile.BadZipFile):
            continue
        match = _XSA_PART.search(text)
        if match:
            return match.group(1)
    return None


def _part_is_installed(part:Optional[str], installed:Set[str])->bool:
    """Whether a platform's part belongs to a device the installer put on this machine.

    `installed.devices` names the bare device (`xc7a100t`); a part is that name plus the
    package/speed suffixes (`xc7a100t-fgg676-2`). A part that cannot be read is kept:
    without a part there is no evidence the platform is unsupported.
    """
    if not part:
        return True
    device:str = part.split("-", 1)[0].lower()
    return device in installed


def find_platforms(vitis_root:str)->List[Tuple[str, str]]:
    """The `(platform_name, xpfm_path)` pairs the toolchain provides, in discovery order.

    The platform name is the `.xpfm` file's stem (`vek280_base`, `kv260_base`, ...), which
    is what a selector `fpga:<name>` spells. A path named twice (base platform and
    platform directory both holding it) is recorded once. Platforms whose part is not in
    the installed device set are skipped: `v++` would refuse them at compile time.
    """
    installed:Optional[Set[str]] = installed_device_names(vitis_root)
    seen:set = set()
    platforms:List[Tuple[str, str]] = []
    for directory in platform_search_dirs(vitis_root):
        for path in _platform_files_in(directory):
            name:str = os.path.splitext(os.path.basename(path))[0]
            if name in seen:
                continue
            if installed is not None and not _part_is_installed(platform_part(path), installed):
                continue
            seen.add(name)
            platforms.append((name, path))
    return platforms


def no_vitis_message()->str:
    """The refusal `k["fpga"]` raises on a machine with no Vitis toolchain."""
    return ("the fpga backend needs a Vitis installation: XILINX_VITIS names no v++ "
            "wrapper and no conventional install root was found. Source Vitis's "
            "settings64.sh (or run settings64.bat) first, so v++ is on the path and "
            "XILINX_VITIS is set")


def no_platform_message(vitis_root:str)->str:
    """The refusal `k["fpga"]` raises when Vitis is installed but exposes no usable platform.

    Two cases get different text: no `.xpfm` at all, and `.xpfm` files whose parts are
    not in the installed device set (the installer can ship platforms for parts it did
    not install; `v++` then refuses them at compile time with HLS 200-1023).
    """
    found:List[str] = []
    for directory in platform_search_dirs(vitis_root):
        found.extend(_platform_files_in(directory))
    if not found:
        return (f"Vitis is installed at '{vitis_root}' but provides no .xpfm platform "
                "under base_platforms/ or platforms/; point PLATFORM_REPO_PATHS at a "
                "platform directory or install a platform")
    installed:Optional[Set[str]] = installed_device_names(vitis_root)
    skipped:List[str] = []
    for path in found:
        name:str = os.path.splitext(os.path.basename(path))[0]
        part:Optional[str] = platform_part(path)
        if installed is not None and not _part_is_installed(part, installed):
            skipped.append(f"{name} ({part})")
    detail:str = ", ".join(skipped) if skipped else "unreadable platforms"
    return (f"Vitis is installed at '{vitis_root}' but none of its platforms targets an "
            f"installed device: {detail}. The installer did not include those device "
            "families (add them with Add Design Tools or Devices), or point "
            "PLATFORM_REPO_PATHS at a platform for an installed part")
