"""The board agent's MMIO seam: the 32-bit word interface and the `/dev/mem` view.

`Board` talks to the PL through an `Mmio` object: `control` and `control_r` are the
kernel's two AXI-Lite windows, and `ddr` is the scratch region. The real Zynq path maps
all three through `/dev/mem`; tests substitute an in-memory fake implementing the same
four methods.
"""
from __future__ import annotations

import mmap
import struct

_WORD = struct.Struct("<I")


class Mmio:
    """32-bit word access to an MMIO region (overridden by tests with a fake)."""

    def read32(self, offset:int)->int:  # pragma: no cover - interface
        raise NotImplementedError

    def write32(self, offset:int, value:int)->None:  # pragma: no cover - interface
        raise NotImplementedError

    def write_bytes(self, offset:int, data:bytes)->None:  # pragma: no cover
        raise NotImplementedError

    def read_bytes(self, offset:int, size:int)->bytes:  # pragma: no cover
        raise NotImplementedError


class DevMemIo(Mmio):
    """An MMIO region viewed through ``/dev/mem`` (the Zynq Linux path)."""

    def __init__(self, path:str, base:int, size:int)->None:
        self._file = open(path, "r+b")  # noqa: SIM115 - kept open for the mapping's life
        self._map:mmap.mmap = mmap.mmap(self._file.fileno(), size, offset=base)
        self._size = size

    def _check(self, offset:int, size:int)->None:
        if offset < 0 or offset + size > self._size:
            raise ValueError(f"offset {offset:#x}+{size} outside the {self._size:#x}-byte region")

    def read32(self, offset:int)->int:
        self._check(offset, 4)
        return int(_WORD.unpack_from(self._map, offset)[0])

    def write32(self, offset:int, value:int)->None:
        self._check(offset, 4)
        self._map[offset:offset + 4] = _WORD.pack(value & 0xFFFFFFFF)

    def write_bytes(self, offset:int, data:bytes)->None:
        self._check(offset, len(data))
        self._map[offset:offset + len(data)] = data

    def read_bytes(self, offset:int, size:int)->bytes:
        self._check(offset, size)
        return bytes(self._map[offset:offset + size])

    def close(self)->None:
        self._map.close()
        self._file.close()


def as_int(value:object, default:int = 0)->int:
    """Narrow a JSON-decoded value to an int (the descriptor fields arrive untyped)."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return default
    return default


def as_float(value:object, default:float = 0.0)->float:
    """Narrow a JSON-decoded value to a float."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


__all__ = ["Mmio", "DevMemIo", "as_int", "as_float"]
