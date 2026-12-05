# What a selector string means: the backend aliases, the device match, the work-size bracket.
from __future__ import annotations

from typing import (
    Dict,
    Optional,
    Tuple,
)

from ...utils import blocks_to_global


# The spellings a backend name takes in a selector.
_BACKEND_ALIASES:Dict[str, str] = {
    "opencl": "opencl", "ocl": "opencl", "cl": "opencl",
    "cuda": "cuda", "cu": "cuda",
    "hip": "hip", "rocm": "hip", "amd": "hip",
    "metal": "metal", "mtl": "metal",
    # The pure-python backend: no translation, no device, serial execution on the host.
    "python": "python", "py": "python", "host": "python",
}


def _parse_selector(sel:str)->Tuple[Optional[str], Optional[str]]:
    """Parse selectors of the form "backend" / "backend:device" / "device".

    Returns (backend, device); unspecified parts are None (filled in by defaults / earlier brackets).
    """
    if not isinstance(sel, str):
        raise TypeError(f"kernel bracket selector must be a string like 'opencl:gfx1036', got {type(sel).__name__}")
    sel = sel.strip()
    if not sel:
        raise ValueError("empty kernel bracket selector")
    if ":" in sel:
        head, rest = sel.split(":", 1)
        backend:Optional[str] = _BACKEND_ALIASES.get(head.strip().lower())
        if backend is not None:
            return backend, (rest.strip() or None)
        # the part after the colon is not a backend name -> the whole string is a device identifier (e.g. "geforce:0")
        return None, sel
    backend = _BACKEND_ALIASES.get(sel.lower())
    if backend is not None:
        return backend, None
    return None, sel


def _parse_work_item(item:object)->Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]:
    """Parse a work-size bracket, in CUDA's own terms: ``(blocks, threads)``.

    The bracket states a launch the way a CUDA or HIP programmer states one -- how many
    blocks per grid and how many threads per block -- because that is the spelling those
    readers already use, and OpenCL users who want a work group write ``local=`` in their
    own API rather than a bracket. So ``k[(4, 256)]`` is 4 blocks of 256 threads: 1024 work
    items. ``k[(n,)]`` / ``k[n]`` is a plain item count with an automatic group size.

    What travels onwards is the *total work-item* form every backend already speaks
    (``global`` items split by a ``local`` group size), computed here as
    ``blocks * threads``. Doing the conversion at this one entry point keeps every
    downstream rule unchanged: the geometry a CUDA/HIP launch derives stays
    ``global // local``, which is now ``blocks`` by construction, and the OpenCL launch
    keeps receiving the total size its API wants. It also removes a check that only the
    old spelling needed: a total size could fail to divide by the group size, while a block
    count multiplied by a thread count always divides (the quotient *is* the block count).

    ``None`` still means "automatic". A one-element bracket is a bare item count, so it is
    the same number under either spelling and needs no conversion.
    """
    def norm(v:object)->Optional[Tuple[int, ...]]:
        if v is None:
            return None
        if isinstance(v, int):
            return (v,)
        if isinstance(v, tuple):
            t:Tuple[int, ...] = tuple(int(x) for x in v)
            if not t:
                raise ValueError("work size tuple cannot be empty")
            return t
        raise TypeError(f"work size entry must be int or tuple of ints, got {type(v).__name__}")

    def blocks_and_threads(blocks:Optional[Tuple[int, ...]],
                           threads:Optional[Tuple[int, ...]]
                           )->Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]:
        """``(blocks, threads)`` -> the ``(global, local)`` form the backends speak."""
        if blocks is None or threads is None:
            # One half alone: `threads` alone has no meaning (a group size with no grid),
            # and `blocks` alone keeps the old "count with an automatic group" reading,
            # which is the same number either way.
            return blocks, threads
        return blocks_to_global(blocks, threads)

    if item is None:
        # The automatic work size, in the spelling the refusal below tells the caller to
        # use. It used to reach that `raise` -- `norm` recognises None, but it is only
        # called from the int and tuple branches, so the plain form was the one spelling of
        # "automatic" that failed while `(None,)` and `(4, None)` both worked.
        return None, None
    if isinstance(item, int):
        return norm(item), None
    if isinstance(item, tuple):
        if len(item) == 1:
            return norm(item[0]), None
        if len(item) == 2:
            return blocks_and_threads(norm(item[0]), norm(item[1]))
    raise TypeError(
        "work size bracket must be n, (blocks,), or (blocks, threads) -- a CUDA-style "
        "launch; use None for an automatic size")


# Vendor spellings people reach for, mapped to a substring of the vendor string the
# drivers actually report. "amd" is the common case: the OpenCL vendor string is
# "Advanced Micro Devices, Inc.", which does not contain the abbreviation, so a plain
# substring match for "amd" would never find an AMD device.
_VENDOR_ALIASES:Dict[str, str] = {
    "amd": "advanced micro devices",
    "nvidia": "nvidia",
    "intel": "intel",
    "apple": "apple",
    "qualcomm": "qualcomm",
    "arm": "arm",
    "pocl": "pocl",
}


def _device_match_keys(sel:str, device:object)->bool:
    """Does this device answer to the selector?

    A selector matches by substring against the device's name, vendor and arch, plus a
    small table of vendor aliases so a short, commonly written vendor name works even
    when the driver reports the full company name.
    """
    low:str = sel.lower()
    vendor:str = (getattr(device, "vendor", "") or "").lower()
    arch:str = (getattr(device, "arch", "") or "").lower()

    if low in device.name.lower() or low in vendor or low in arch:
        return True

    alias:Optional[str] = _VENDOR_ALIASES.get(low)
    return alias is not None and alias in vendor
