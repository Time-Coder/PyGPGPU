"""The HLS toolchains the fpga backend can emit for, and their dialect headers.

The generated HLS C++ source is shared by every toolchain: the places where the dialects
differ -- how a top-level kernel function is declared, how an interface or pipeline
directive is spelled -- are macro calls, and each toolchain supplies a small header that
defines them. The generated source includes that header from the cache's
``include/<toolchain>/`` folder (see ``dialect_include_line``), and each toolchain keeps
its compiled artifacts in its own ``__fpgacache__/<toolchain>/`` folder below the
generated-source root (``__fpgacache__/pykernels/``).

A *toolchain* is orthogonal to a board's ``Kind`` (the transport a launch uses) and to
its build script: the toolchain decides how a kernel is synthesized, the kind decides
how the synthesized design is reached on hardware. A caller selects an
``fpga:<platform|part>`` device and the installed toolchain behind it supplies the
dialect; the choice is readable as ``device.current_toolchain`` and no user-facing call
takes a toolchain argument. The enum lists every dialect the backend plans to support;
only the implemented ones (see ``is_supported``) can back a device today.
"""
from __future__ import annotations

import os
from typing import Union

from ..image.enums import StrEnum


class Toolchain(StrEnum):
    """The HLS compiler dialect a generated source is written for.

    The members name the dialects the backend plans to support; only ``VITIS`` is
    implemented today. A dialect is picked by the device's own toolchain (see
    ``Device.current_toolchain``), never by a user-facing argument.
    """

    VITIS = "vitis"
    """AMD/Xilinx Vitis HLS: ``v++ --compile --mode hls``, ``#pragma HLS ...`` directives
    and an ``extern "C"`` top-level function."""

    QUARTUS = "quartus"
    """Intel/Altera Quartus HLS (the Intel HLS compiler): ``i++ -march=<device>``,
    ``#pragma hls ...`` directives and a C++ top-level component function. Planned; not
    implemented yet."""

    SMARTHLS = "smarthls"
    """Microchip SmartHLS (PolarFire SoC): ``shls``, ``#pragma HLS`` directives and a
    C++ function synthesized into an FPGA accelerator. Planned; not implemented yet."""


DEFAULT_TOOLCHAIN = Toolchain.VITIS


# Where the package keeps each toolchain's dialect header, relative to this module.
_DIALECT_FOLDER: str = "dialect"
HEADER_NAME: str = "hls_dialect.h"
# The folder in the cache tree that holds the installed headers; the generated source
# includes ``include/<toolchain>/hls_dialect.h`` relative to its own directory.
INCLUDE_FOLDER: str = "include"


def _parse_toolchain(toolchain: Union[Toolchain, str]) -> Toolchain:
    """Accept a member, its value or its name (case-insensitive)."""
    if isinstance(toolchain, Toolchain):
        return toolchain
    return Toolchain(str(Toolchain.parse(toolchain, "toolchain")))


def is_supported(toolchain: Union[Toolchain, str]) -> bool:
    """Whether a toolchain dialect has an implementation in this package.

    The enum lists the dialects the backend plans to support; a member without an
    implementation is refused where a device would name it, with the dialects that do
    work today listed in the message.
    """
    parsed: Toolchain = _parse_toolchain(toolchain)
    return parsed is Toolchain.VITIS


def require_supported(toolchain: Union[Toolchain, str], what: str) -> Toolchain:
    """Refuse a planned-but-unimplemented dialect, naming what is available."""
    parsed: Toolchain = _parse_toolchain(toolchain)
    if not is_supported(parsed):
        available: str = ", ".join(member.value for member in Toolchain if is_supported(member))
        raise NotImplementedError(
            f"{what} needs the '{parsed.value}' HLS toolchain, which is not implemented yet "
            f"(implemented toolchains: {available})")
    return parsed


def dialect_header_path(toolchain: Union[Toolchain, str] = DEFAULT_TOOLCHAIN) -> str:
    """The package path of a toolchain's dialect header (implemented dialects only)."""
    parsed: Toolchain = require_supported(toolchain, "installing a dialect header")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        _DIALECT_FOLDER, parsed.value, HEADER_NAME)


def dialect_header_source(toolchain: Union[Toolchain, str] = DEFAULT_TOOLCHAIN) -> str:
    """The dialect header's text, read from the file beside this module.

    Read on demand rather than cached: the header is an ordinary source a developer may
    edit while working on a dialect, and a stale copy would make the cache disagree with
    it.
    """
    with open(dialect_header_path(toolchain), "r", encoding="utf-8") as handle:
        return handle.read()


def install_dialect_header(cache_directory: str,
                           toolchain: Union[Toolchain, str] = DEFAULT_TOOLCHAIN) -> str:
    """Put the toolchain's dialect header in the cache's include folder; return its path.

    The header lands at ``<cache_directory>/include/<toolchain>/hls_dialect.h``, which is
    what the generated source's ``#include "include/<toolchain>/hls_dialect.h"`` resolves
    to from the cache root. The copy is refreshed whenever the package copy changed, so
    editing the header and re-running a kernel picks the new text up instead of compiling
    a stale one.
    """
    parsed: Toolchain = _parse_toolchain(toolchain)
    target_folder: str = os.path.join(cache_directory, INCLUDE_FOLDER, parsed.value)
    os.makedirs(target_folder, exist_ok=True)
    target: str = os.path.join(target_folder, HEADER_NAME)
    text: str = dialect_header_source(parsed)
    existing: str = ""
    if os.path.isfile(target):
        try:
            with open(target, "r", encoding="utf-8") as handle:
                existing = handle.read()
        except OSError:
            existing = ""
    if existing != text:
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    return target


def dialect_include_line(cache_directory: str,
                         toolchain: Union[Toolchain, str] = DEFAULT_TOOLCHAIN) -> str:
    """Install the dialect header and return the ``#include`` line a source spells."""
    parsed: Toolchain = _parse_toolchain(toolchain)
    install_dialect_header(cache_directory, parsed)
    return f'#include "{INCLUDE_FOLDER}/{parsed.value}/{HEADER_NAME}"'


__all__ = ["Toolchain", "DEFAULT_TOOLCHAIN", "HEADER_NAME", "INCLUDE_FOLDER",
           "is_supported", "require_supported", "dialect_header_path",
           "dialect_header_source", "install_dialect_header", "dialect_include_line"]
