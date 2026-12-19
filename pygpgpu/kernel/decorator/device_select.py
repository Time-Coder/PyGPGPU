# What a selector string means: the backend aliases, the device match, the work-size bracket.
from __future__ import annotations

import re
from typing import (
    Dict,
    List,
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
    # The FPGA backend: HLS C++ compiled by the Vitis toolchain. A device is one of
    # the platforms the local Vitis installation supports (`fpga:vek280_base`, ...).
    "fpga": "fpga",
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
    items. A bare item count with an automatic group size -- ``k[n]`` / ``k[(n,)]`` -- is
    NOT a bracket: a bare number reads as one block, so the same launch is ``k[(1, n)]``
    and the count-with-auto-group form is ``None`` (the automatic work size). The refusal
    names both replacements, because the two shapes a bare count could mean are different
    launches: ``k[(1, n)]`` is n threads in one block; ``None`` lets the launch derive a
    work size from the domain. What the caller meant is theirs to say.

    What travels onwards is the *total work-item* form every backend already speaks
    (``global`` items split by a ``local`` group size), computed here as
    ``blocks * threads``. Doing the conversion at this one entry point keeps every
    downstream rule unchanged: the geometry a CUDA/HIP launch derives stays
    ``global // local``, which is now ``blocks`` by construction, and the OpenCL launch
    keeps receiving the total size its API wants. It also removes a check that only the
    old spelling needed: a total size could fail to divide by the group size, while a block
    count multiplied by a thread count always divides (the quotient *is* the block count).

    ``None`` still means "automatic".
    """
    def norm(v:object)->Tuple[int, ...]:
        if isinstance(v, int):
            return (v,)
        if isinstance(v, tuple):
            t:Tuple[int, ...] = tuple(int(x) for x in v)
            if not t:
                raise ValueError("work size tuple cannot be empty")
            return t
        raise TypeError(f"work size entry must be int or tuple of ints, got {type(v).__name__}")

    if item is None:
        # The automatic work size, the one bracket-less spelling.
        return None, None
    if isinstance(item, tuple) and len(item) == 2:
        return blocks_to_global(norm(item[0]), norm(item[1]))
    if isinstance(item, int) or (isinstance(item, tuple) and len(item) == 1):
        raise ValueError(
            f"a work-size bracket states a CUDA launch: (blocks, threads) -- a bare "
            f"count {item!r} does not say which. The same launch is k[(1, count)] "
            f"(one block of count threads), or pass None and let the launch derive "
            f"a work size from the kernel's domain")
    if isinstance(item, tuple) and len(item) not in (1, 2):
        raise ValueError(
            "a work-size bracket states a CUDA launch as (blocks, threads); for a "
            "multi-axis launch spell ((bx, by), (tx, ty)) -- the two sides must name "
            "the same rank")
    raise TypeError(
        "work size bracket must be (blocks, threads) or ((blocks...), (threads...)) -- "
        "a CUDA-style launch; use None for an automatic size")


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
    when the driver reports the full company name. The selector also matches the compact
    short name (`short_device_name`: `rtx4070laptop`), which is what `list_devices()`
    spells, so a listed entry can be passed back as a bracket selector.
    """
    low:str = sel.lower()
    vendor:str = (getattr(device, "vendor", "") or "").lower()
    arch:str = (getattr(device, "arch", "") or "").lower()

    if low in device.name.lower() or low in vendor or low in arch:
        return True
    slug:str = short_device_name(str(getattr(device, "name", "") or ""))
    if slug and low in slug:
        return True

    alias:Optional[str] = _VENDOR_ALIASES.get(low)
    return alias is not None and alias in vendor


# Words that name the vendor or the device class rather than the model. Dropping them
# turns a driver's verbose device name into a short, recognizable selector.
_NAME_STOP_WORDS:frozenset = frozenset({
    "nvidia", "amd", "intel", "apple", "qualcomm", "arm", "advanced", "micro",
    "devices", "inc", "corporation", "corp", "technologies", "technology", "ltd",
    "geforce", "gpu", "graphics", "graphic",
})


def short_device_name(name:str)->str:
    """A compact lowercase spelling of a device name, used in `list_devices()` selectors.

    `NVIDIA GeForce RTX 4070 Laptop GPU` -> `rtx4070laptop`, `AMD Radeon(TM) 610M` ->
    `radeon610m`. The transformation: lowercase, drop trademark marks, split on
    non-alphanumeric characters, drop vendor/class stop words (`nvidia`, `geforce`,
    `gpu`, ...), and join the remaining tokens. A name whose tokens are all stop words
    (or that has none) falls back to the raw token join, and finally to the name itself.
    """
    text:str = re.sub(r"\((?:tm|r|c)\)", " ", name.lower())
    tokens:List[str] = re.findall(r"[a-z0-9_]+", text)
    if not tokens:
        return re.sub(r"\s+", "", name.lower())
    kept:List[str] = [token for token in tokens if token not in _NAME_STOP_WORDS]
    return "".join(kept or tokens)
