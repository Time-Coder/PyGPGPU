"""Post-compile ABI check: the synthesized `.xo` ports against the generated signature.

Vitis HLS decides how a top function's parameters become AXI ports: every scalar goes
into the `control` AXI-Lite bundle (with the `ap_ctrl` handshake registers), every
pointer's base address into the `control_r` AXI-Lite bundle, and every pointer gets an
`m_axi_*` master port. If the generated interface pragmas and the signature disagree --
a parameter lost, a bundle renamed, a width changed -- the kernel still synthesizes, and
the mistake only shows up on the board as a wrong register write.

This module reads the `.xo` (a zip carrying `component.xml` and the driver header
`x<top>_hw.h`) and verifies those facts against the signature the compiler parsed from
the source. It refuses a mismatch on the host, naming the ports the artifact actually
has. An artifact that carries neither file (a test double) is not checkable and passes.
"""
from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Set, Tuple

from ...exceptions import CompileError


class AbiMismatchError(CompileError):
    """The synthesized `.xo`'s ports disagree with the generated kernel signature."""


# `// control` / `// control_r` section headers of the driver header, and the fixed
# control-bundle registers that are not kernel parameters.
_BUNDLE_SECTION = re.compile(r"^//\s+([A-Za-z0-9_]+)\s*$")
_ADDR_LINE = re.compile(
    r"^#define\s+\S+?_ADDR_(?P<register>[A-Za-z0-9_]+)\s+"
    r"(?P<offset>0x[0-9a-fA-F]+)\s*$")
_CONTROL_FIXED = frozenset({"AP_CTRL", "GIE", "IER", "ISR"})


def _local(tag: str) -> str:
    """An XML tag's local name (drops the `{namespace}` prefix)."""
    return tag.rsplit("}", 1)[-1]


def _component_text(archive: zipfile.ZipFile) -> Optional[str]:
    for name in archive.namelist():
        if name.rsplit("/", 1)[-1] == "component.xml":
            return archive.read(name).decode("utf-8", "replace")
    return None


def _hw_header_text(archive: zipfile.ZipFile) -> Optional[str]:
    for name in archive.namelist():
        if name.rsplit("/", 1)[-1].endswith("_hw.h"):
            return archive.read(name).decode("utf-8", "replace")
    return None


def _component_ports(text: str) -> Tuple[List[str], List[str]]:
    """`(m_axi ports, s_axilite ports)` named in a component.xml.

    Vitis HLS names the AXI bundles on the `spirit:busInterface` entries
    (`m_axi_gmem0`, `s_axi_control`, `s_axi_control_r`), while the `spirit:port`
    entries are the individual signal pins (`m_axi_gmem0_ARADDR`, ...). The bundle
    names are the ones that correspond one-to-one with the kernel's pointer and scalar
    parameters, so they are read first; a hand-written or older component.xml that
    only lists bundle-shaped `spirit:port` names falls back to those.
    """
    m_axi: List[str] = []
    axilite: List[str] = []
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return m_axi, axilite
    for element in root.iter():
        if _local(element.tag) != "busInterface":
            continue
        name_text = ""
        for child in element:
            if _local(child.tag) == "name" and child.text:
                name_text = child.text.strip()
                break
        lowered = name_text.lower()
        if lowered.startswith("m_axi_"):
            m_axi.append(name_text)
        elif lowered.startswith("s_axi_"):
            axilite.append(name_text)
    if m_axi or axilite:
        return m_axi, axilite
    for element in root.iter():
        if _local(element.tag) != "port":
            continue
        port_name = ""
        for child in element:
            if _local(child.tag) == "name" and child.text:
                port_name = child.text.strip()
                break
        if not port_name:
            continue
        lowered = port_name.lower()
        if lowered.startswith("m_axi_"):
            m_axi.append(port_name)
        elif lowered.startswith("s_axi_"):
            axilite.append(port_name)
    return m_axi, axilite


def _hw_bundles(text: str) -> Dict[str, Dict[str, int]]:
    """`{bundle: {REGISTER: offset}}` from an HLS driver header."""
    bundles: Dict[str, Dict[str, int]] = {}
    current = ""
    for line in text.splitlines():
        stripped = line.strip()
        section = _BUNDLE_SECTION.match(stripped)
        if section:
            current = section.group(1)
            bundles.setdefault(current, {})
            continue
        if not current or not stripped.startswith("#define"):
            continue
        addr = _ADDR_LINE.match(stripped)
        if addr:
            bundles[current][addr.group("register")] = int(addr.group("offset"), 16)
    return bundles


def _scalar_slots(bundles: Dict[str, Dict[str, int]]) -> int:
    """How many scalar parameter slots the `control` bundle's data registers form."""
    bases: Set[str] = set()
    for register in bundles.get("control", {}):
        if register in _CONTROL_FIXED or register.endswith("_BITS"):
            continue
        bases.add(re.sub(r"_DATA(?:_\d+)?$", "", register))
    return len(bases)


def check_artifact(xo_path: str, top_name: str,
                   scalar_count: int, pointer_count: int) -> None:
    """Verify a compiled `.xo`'s ports against the generated signature.

    `scalar_count` is the number of non-pointer parameters the top declares (including
    the hidden `_hls_count`); `pointer_count` is the number of buffer parameters. The
    expected artifact shape is one `m_axi_*` port per pointer, a `control` bundle with
    the fixed handshake registers plus one data slot per scalar, and a `control_r`
    bundle with one base-address register per pointer.
    """
    try:
        with zipfile.ZipFile(xo_path) as archive:
            component = _component_text(archive)
            header = _hw_header_text(archive)
    except (OSError, zipfile.BadZipFile):
        return
    if component is None and header is None:
        return
    problems: List[str] = []
    actual_ports: List[str] = []
    if component is not None:
        m_axi, axilite = _component_ports(component)
        actual_ports = m_axi + axilite
        if len(m_axi) != pointer_count:
            problems.append(
                f"expected {pointer_count} m_axi port(s), found {len(m_axi)} "
                f"({', '.join(m_axi) or 'none'})")
        control_ports = [p for p in axilite if p.lower() == "s_axi_control"]
        control_r_ports = [p for p in axilite if p.lower() == "s_axi_control_r"]
        if pointer_count and not control_r_ports:
            problems.append(
                f"expected a control_r AXI-Lite bundle for the pointer base addresses, "
                f"found AXI-Lite ports: {', '.join(axilite) or 'none'}")
        if not control_ports:
            problems.append(
                f"expected a control AXI-Lite bundle, found AXI-Lite ports: "
                f"{', '.join(axilite) or 'none'}")
    if header is not None:
        bundles = _hw_bundles(header)
        if bundles:
            # A driver header from an older or partial artifact may carry no bundle
            # sections at all; only a parsed header is compared.
            slots = _scalar_slots(bundles)
            if slots != scalar_count:
                problems.append(
                    f"expected {scalar_count} scalar control register(s), found {slots} "
                    f"({', '.join(sorted(bundles.get('control', {}))) or 'none'})")
            pointers = len(bundles.get("control_r", {}))
            if pointers != pointer_count:
                problems.append(
                    f"expected {pointer_count} control_r pointer register(s), found "
                    f"{pointers} "
                    f"({', '.join(sorted(bundles.get('control_r', {}))) or 'none'})")
    if problems:
        raise AbiMismatchError(
            f"the synthesized artifact {xo_path} for top '{top_name}' does not match the "
            f"generated signature ({scalar_count} scalar(s), {pointer_count} pointer(s)): "
            + "; ".join(problems)
            + (f". Ports in the artifact: {', '.join(actual_ports)}" if actual_ports else ""))


__all__ = ["AbiMismatchError", "check_artifact"]
