"""Device-memory helpers for the OptiX kernel launcher.

The OptiX program's parameter block carries device addresses for array, structure and
record arguments. This module owns the CUDA driver calls that allocate, upload, download
and release those buffers, and the two copy records that remember how to bring the
bytes home -- including the ``pygpgpu.numpy`` state machine so a device-resident array
keeps its epoch current.
"""
from __future__ import annotations

import ctypes
from typing import List, Union, cast

import numpy as np
from typing_extensions import Protocol


class _GnpArray(Protocol):
    """The two gnp state operations an OptiX copy has to call."""

    def _ensure_host_bytes(self) -> None: ...
    def _after_host_write(self) -> None: ...


def _cuda() -> object:
    from ..cuda.driver import CUDA

    return CUDA


def _alloc(nbytes: int) -> int:
    slot = ctypes.c_uint64(0)
    size = max(int(nbytes), 1)
    _cuda().cuMemAlloc_v2(ctypes.byref(slot), size)  # ty: ignore[unresolved-attribute]
    address = int(slot.value)
    if address == 0:
        raise RuntimeError(f"cuMemAlloc_v2 returned no device memory for {size} bytes")
    return address


def _free(address: int) -> None:
    if address:
        _cuda().cuMemFree_v2(ctypes.c_uint64(address))  # ty: ignore[unresolved-attribute]


def _upload(address: int, values: np.ndarray) -> None:
    if values.nbytes:
        _cuda().cuMemcpyHtoD_v2(  # ty: ignore[unresolved-attribute]
            ctypes.c_uint64(address), ctypes.c_void_p(values.ctypes.data), values.nbytes)


def _download(address: int, values: np.ndarray) -> None:
    if values.nbytes:
        _cuda().cuMemcpyDtoH_v2(  # ty: ignore[unresolved-attribute]
            ctypes.c_void_p(values.ctypes.data), ctypes.c_uint64(address), values.nbytes)


def _upload_bytes(address: int, raw: bytes) -> None:
    if raw:
        buffer = ctypes.create_string_buffer(raw, len(raw))
        _cuda().cuMemcpyHtoD_v2(  # ty: ignore[unresolved-attribute]
            ctypes.c_uint64(address), ctypes.c_void_p(ctypes.addressof(buffer)), len(raw))


def _download_bytes(address: int, nbytes: int) -> bytes:
    if nbytes <= 0:
        return b""
    buffer = ctypes.create_string_buffer(nbytes)
    _cuda().cuMemcpyDtoH_v2(  # ty: ignore[unresolved-attribute]
        ctypes.c_void_p(ctypes.addressof(buffer)), ctypes.c_uint64(address), nbytes)
    return ctypes.string_at(ctypes.addressof(buffer), nbytes)


class _ArrayCopy:
    __slots__ = ("value", "host", "address", "nbytes", "readback", "gnp", "shared")

    def __init__(self, value: np.ndarray, host: np.ndarray, address: int,
                 nbytes: int, readback: bool, *,
                 gnp: bool = False, shared: bool = False) -> None:
        self.value = value
        self.host = host
        self.address = address
        self.nbytes = nbytes
        self.readback = readback
        self.gnp = gnp
        self.shared = shared

    def download(self) -> None:
        if not self.readback:
            return
        _download(self.address, self.host)
        if self.gnp:
            target = cast(_GnpArray, self.value)
            if self.shared:
                target._after_host_write()
            else:
                self.value[...] = self.host.reshape(self.value.shape)
        elif self.host is not self.value:
            self.value[...] = self.host

    def free(self) -> None:
        _free(self.address)


_RecordType = Union[ctypes.Structure, ctypes.Union, ctypes.Array]


class _RecordCopy:
    __slots__ = ("target", "raw", "address", "nbytes", "readback")

    def __init__(self, target: _RecordType, raw: bytes, address: int,
                 nbytes: int, readback: bool) -> None:
        self.target: _RecordType = target
        self.raw = raw
        self.address = address
        self.nbytes = nbytes
        self.readback = readback

    def download(self) -> None:
        if not self.readback:
            return
        raw = _download_bytes(self.address, self.nbytes)
        ctypes.memmove(ctypes.addressof(self.target), raw, self.nbytes)

    def free(self) -> None:
        _free(self.address)


_Copy = Union[_ArrayCopy, _RecordCopy]


def prepare_array_copy(value: np.ndarray, address: int, readback: bool,
                       upload: bool = True) -> _ArrayCopy:
    """Upload ``value`` to ``address`` (pulling a gnp array's bytes home first)."""
    ensure = getattr(value, "_ensure_host_bytes", None)
    if callable(ensure):
        ensure()
        plain = value.view(np.ndarray)
        host = plain if plain.flags["C_CONTIGUOUS"] else np.ascontiguousarray(plain)
        copy = _ArrayCopy(value, host, address, int(host.nbytes), readback,
                          gnp=True, shared=bool(np.shares_memory(host, value)))
    else:
        host = value if value.flags["C_CONTIGUOUS"] else np.ascontiguousarray(value)
        copy = _ArrayCopy(value, host, address, int(host.nbytes), readback)
    if upload:
        _upload(address, copy.host)
    return copy


def prepare_record_copy(value: _RecordType, address: int, readback: bool) -> _RecordCopy:
    """Upload a ctypes structure/union/array record to ``address``."""
    nbytes = int(ctypes.sizeof(value))
    raw = ctypes.string_at(ctypes.addressof(value), nbytes)
    copy = _RecordCopy(value, raw, address, nbytes, readback)
    _upload_bytes(address, raw)
    return copy


class _Allocations:
    """Owns every device allocation a launch makes and frees them on exit."""

    __slots__ = ("records",)

    def __init__(self) -> None:
        self.records: List[_Copy] = []

    def add(self, record: _Copy) -> None:
        self.records.append(record)

    def download_all(self) -> None:
        for record in self.records:
            record.download()

    def free_all(self) -> None:
        for record in self.records:
            record.free()
        self.records.clear()


__all__ = [
    "_Allocations",
    "_alloc",
    "_download",
    "_free",
    "_upload",
    "_upload_bytes",
    "prepare_array_copy",
    "prepare_record_copy",
]
