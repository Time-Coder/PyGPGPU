# Backend and device selection: the probe order, the selectors, the defaults.
from __future__ import annotations
import os
import sys
import threading
from typing import (
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

from .device_select import (
    _device_match_keys,
    _parse_selector,
    short_device_name,
)

# The order every backend is tried in when nothing better names one: the driver runtimes
# are probed in this sequence and the first that enumerates a device answers. Metal can
# never win the default table -- CUDA and HIP precede it -- but Metal is also the backend
# an Apple machine actually has: macOS ships no CUDA or HIP runtime, and the OpenCL
# runtime there is Apple's deprecated one, so with the platform-blind order a Mac fell
# through three absent runtimes and landed on that OpenCL device while its native backend
# was available all along.
_DEFAULT_DEVICE_ORDER:Tuple[str, ...] = ("cuda", "hip", "metal", "opencl")
_MACOS_DEVICE_ORDER:Tuple[str, ...] = ("metal", "cuda", "hip", "opencl")

# Probe order when no backend is specified: platform-dependent, so an Apple machine tries
# its native backend first. Fixed at import, like the probe result itself.
DEFAULT_BACKEND_ORDER:Tuple[str, ...] = (
    _MACOS_DEVICE_ORDER if sys.platform == "darwin" else _DEFAULT_DEVICE_ORDER)

_probed_backend = None  # type: Optional[str]
# Why each probed backend failed, for the one error a machine with no GPU runtime at
# all deserves: without it, every backend's reason was swallowed and the launch died
# deep in _resolve_device naming only the last backend ("no opencl devices found").
_probe_failure_of:Dict[str, str] = {}
_probe_all_failed = False  # type: bool

# The parsed shape of one default-device configuration: each entry is one selector with
# the backend and the device parts it named, None where the selector left a part open (a
# bare "cuda" names only the backend, a bare "gfx1036" only the device).
DefaultDeviceEntries = List[Tuple[Optional[str], Optional[str]]]

# The selector list a bracket-less call walks, installed through ``config.default_device``.
# None means "use DEFAULT_BACKEND_ORDER".
_default_devices = None  # type: Optional[DefaultDeviceEntries]
_default_device_lock = threading.Lock()


def _parse_default_devices(selectors:Sequence[str], setting:str)->DefaultDeviceEntries:
    """Parse and validate default-device selector strings -- the same strings a bracket takes.

    ``setting`` names the configuration in the refusals: the process-wide
    ``config.default_device`` and the per-kernel ``@kernel(default_device=...)`` accept the
    same strings, and each error names its own.
    """
    parsed:DefaultDeviceEntries = []
    for selector in selectors:
        if not isinstance(selector, str):
            raise TypeError(
                "%s takes selector strings like 'opencl:cpu', got %s"
                % (setting, type(selector).__name__))
        backend, device = _parse_selector(selector)
        if backend is None and device is None:
            raise ValueError("empty device selector")
        parsed.append((backend, device))
    return parsed


def _parse_default_device_value(value:object, setting:str)->Optional[DefaultDeviceEntries]:
    """One default-device assignment in either accepted shape, parsed.

    A selector string is a one-entry list, a list/tuple is taken in order, ``None`` means
    "not configured" (whatever is less specific then decides), and anything else is
    refused with the setting's own name in the message.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return _parse_default_devices([value], setting)
    if isinstance(value, (list, tuple)):
        return _parse_default_devices(list(value), setting)
    raise TypeError(
        "%s takes a selector string like 'cuda:0', a list of them, or None; got %s"
        % (setting, type(value).__name__))


def _install_parsed_default_devices(entries:Optional[DefaultDeviceEntries])->None:
    """Install what a kernel call without a bracket runs on, in order of preference.

    ``config.default_device = ["opencl:cpu", "cuda"]`` makes a plain ``k(...)`` try the CPU
    OpenCL device first and fall back to cuda when that is unusable. Entries are the same
    selector strings the brackets accept -- ``"backend"``, ``"backend:device"`` or a bare
    device name -- and each is tried until one resolves.

    ``None`` (or an empty list) restores the platform-dependent built-in order
    (``metal -> cuda -> hip -> opencl`` on macOS, ``cuda -> hip -> metal -> opencl``
    elsewhere).

    A kernel decorated with its own ``@kernel(default_device=...)`` walks that list
    instead; this setting decides what an unspecified call means for kernels that did not
    name one. The list is read at call time, so it applies to kernels that were already
    decorated.
    """
    global _default_devices
    with _default_device_lock:
        _default_devices = (entries or None)


def _selectors_of(entries:DefaultDeviceEntries)->List[str]:
    """Render parsed entries back to the selector strings they came from."""
    return [("%s:%s" % (backend, device)) if backend and device
            else (backend or device or "")
            for backend, device in entries]


def _default_device_selectors()->List[str]:
    """The selector list an unspecified kernel call currently walks."""
    with _default_device_lock:
        entries = _default_devices
    if entries is None:
        return list(DEFAULT_BACKEND_ORDER)
    return _selectors_of(entries)


def _entry_usable(backend:Optional[str], device:Optional[str])->Optional[Tuple[str, Optional[str]]]:
    """Resolve one default entry to a (backend, device) pair, or None if unusable.

    A backend-less entry (a bare device name) is looked up across the standard order, so
    ``config.default_device = ["gfx1036"]`` finds it whichever backend owns it.
    """
    if backend == "python":
        # The interpreter backend has no devices to enumerate, so the probe cannot vouch
        # for it -- but it runs wherever this package imports, so it is usable by
        # definition. Only a device part in the same selector ("python:0") is skipped,
        # the way a device that does not resolve is.
        return ("python", None) if device is None else None
    candidates:List[str] = [backend] if backend is not None else list(DEFAULT_BACKEND_ORDER)
    for candidate in candidates:
        if _probe_backend(candidate) is None:
            continue
        if device is None:
            return candidate, None
        try:
            _resolve_device(candidate, device)
        except Exception:
            continue
        return candidate, device
    return None


def _walk_entries(entries:DefaultDeviceEntries)->Optional[Tuple[str, Optional[str]]]:
    """Walk parsed default entries in order; the first usable one answers."""
    for backend, device in entries:
        resolved:Optional[Tuple[str, Optional[str]]] = _entry_usable(backend, device)
        if resolved is not None:
            return resolved
    return None


def _default_target(kernel_entries:Optional[DefaultDeviceEntries]=None)->Tuple[str, Optional[str]]:
    """The backend (and device) a call without a bracket should use.

    ``kernel_entries`` is the kernel's own ``@kernel(default_device=...)`` list, and it
    replaces the walk entirely: a kernel that named one never consults
    ``config.default_device``. Without one the configured list is walked, and the built-in
    probe order is the last resort. The walk runs per call, because either list may change
    and devices may come and go.
    """
    with _default_device_lock:
        entries:Optional[DefaultDeviceEntries] = (
            kernel_entries if kernel_entries is not None else _default_devices)
    if entries is not None:
        resolved:Optional[Tuple[str, Optional[str]]] = _walk_entries(entries)
        if resolved is not None:
            return resolved
        if kernel_entries is not None:
            setting:str = "@kernel(default_device=...)"
            advice:str = ("remove the @kernel(default_device=...) argument to follow "
                          "config.default_device")
        else:
            setting = "config.default_device"
            advice = "assign None to config.default_device to restore the built-in order"
        raise RuntimeError(
            "none of the devices in %s is usable: %s. "
            "Check the names against list_devices(), or %s."
            % (setting, ", ".join(_selectors_of(entries)), advice))
    return _builtin_probe_backend(), None


def _graph_target(kernel_entries:Optional[DefaultDeviceEntries]=None
                  )->Tuple[str, Optional[str]]:
    """The backend (and device) a GRAPH call without a bracket should use.

    The kernel's own walk (`_default_target`), with one graph-side fact
    applied: the interpreter is never chosen unless a list names it (the
    no-silent-fallback policy -- the oracle is serial, and a racy shape the
    device refuses still computes there). Metal carries a graph executor
    since the per-node command-buffer form landed, so a probed metal entry
    is USABLE; python stays a list-only choice. The device half is the
    selector's own spelling (`"0"`, a name, or None): the caller resolves it
    against its backend's own numbering, the same way a kernel's launch
    does.
    """
    with _default_device_lock:
        entries:Optional[DefaultDeviceEntries] = (
            kernel_entries if kernel_entries is not None else _default_devices)
    if entries is not None:
        for backend, device in entries:
            if backend is not None and backend == "python":
                # The interpreter is never chosen unless a list names it
                # -- the no-silent-fallback policy -- and a list naming
                # it means the ORACLE is what this graph runs as.
                return "python", None
            usable:Optional[Tuple[str, Optional[str]]] = _entry_usable(backend, device)
            if usable is not None:
                return usable
        raise RuntimeError(
            "none of the devices in %s is usable for a graph (graphs launch "
            "on cuda, hip, opencl or metal; the cl_khr_command_buffer "
            "extension decides opencl): %s. Check the names against "
            "list_devices(), or assign None to config.default_device."
            % (", ".join(_selectors_of(entries)) if entries else "the list",
               ", ".join(_selectors_of(entries))))
    # No configured list: the built-in probe order. Metal carries a graph
    # executor now, so it is a usable answer like any other backend; python
    # is never probed (a graph needs a real backend and refuses naming them
    # all).
    for backend in DEFAULT_BACKEND_ORDER:
        if _probe_backend(backend) is not None:
            return backend, None
    raise ValueError(
        "graphs run on cuda, hip, opencl or metal (the cl_khr_command_buffer "
        "extension decides opencl), and no device of any of them is "
        "available; select 'python' for the serial interpreter run")


def _backend_devices(backend:str)->List[object]:
    """Enumerate the backend's device list (order = numbering used by plain-numeric selectors); raises when the runtime is missing."""
    if backend == "fpga":
        from ...fpga.oop.devices import Devices
        return list(Devices)
    if backend == "opencl":
        from ...opencl.oop.platforms import Platforms
        return [d for platform in Platforms for d in platform.devices]
    if backend == "hip":
        from ...hip.oop.devices import Devices
        return list(Devices)
    if backend == "metal":
        from ...metal.oop.devices import Devices
        return list(Devices)
    if backend == "cuda":
        from ...cuda.oop.devices import Devices
        return list(Devices)
    raise ValueError(f"unknown backend '{backend}'")


def _probe_backend(backend:str)->Optional[str]:
    """Probe whether a backend is usable: enumerating at least one device counts as usable.

    Backend packages load their runtime (nvcuda/amdhip64/OpenCL) only at import time; failures are treated as unavailable, and the reason is kept so a machine with no runtime at all can say what it tried (see `_no_runtime_message`).

    `PYGPGPU_RUNNER_PARAVIRTUAL=1` refuses metal WITHOUT importing it. The macOS 15 CI
    runner's paravirtual GPU segfaults the interpreter inside the Objective-C runtime
    later -- four crash sites across runs 17-22, one of them the release reclaimer
    releasing the very handles this probe creates -- so the suite must not even
    enumerate its devices. The variable is set only by this repository's own workflow;
    no user machine and no dev Mac ever sets it, so this changes nothing elsewhere.
    """
    if backend == "fpga":
        # FPGA is opt-in: it is not in DEFAULT_BACKEND_ORDER, so it is only probed
        # when a selector names it -- the probe here is for a bracket/selector
        # resolution, the same "is this backend usable on this machine" question
        # the GPU backends answer.
        try:
            if _backend_devices("fpga"):
                return "fpga"
            _probe_failure_of["fpga"] = "no FPGA devices"
        except Exception as failure:
            _probe_failure_of["fpga"] = f"{type(failure).__name__}: {failure}"
        return None
    if (backend == "metal"
            and os.environ.get("PYGPGPU_RUNNER_PARAVIRTUAL", "") == "1"):
        _probe_failure_of[backend] = "quarantined by PYGPGPU_RUNNER_PARAVIRTUAL"
        return None
    try:
        if _backend_devices(backend):
            return backend
        _probe_failure_of[backend] = "no devices"
    except Exception as failure:
        _probe_failure_of[backend] = f"{type(failure).__name__}: {failure}"
    return None


def _no_runtime_message()->str:
    """The error for a launch on a machine where every backend's probe failed.

    One line per backend, in the probe order, each with the reason its runtime did not
    load -- and the escape hatch, which always works and needs none of them.
    """
    reasons:str = "; ".join(
        f"{backend}: {_probe_failure_of.get(backend, 'not probed')}"
        for backend in DEFAULT_BACKEND_ORDER if backend in _probe_failure_of)
    return (
        "no GPU runtime was found on this machine ("
        + (reasons if reasons else "every backend's probe failed")
        + "). The interpreter backend always works: kernel[\"python\"](...); "
        "list_devices() reports what this machine has")


def _builtin_probe_backend()->str:
    """The first backend in DEFAULT_BACKEND_ORDER that enumerates a device, probed once.

    The answer is cached in-process: probing imports the backend packages, and the order
    itself does not change at runtime. The order is platform-dependent -- on macOS Metal
    leads -- but it is fixed at import either way.
    """
    global _probed_backend, _probe_all_failed
    if _probed_backend is None:
        for backend in DEFAULT_BACKEND_ORDER:
            if _probe_backend(backend) is not None:
                _probed_backend = backend
                break
        else:
            # The never-raise contract (see _snapshot_backend): an all-unusable machine
            # still decorates, and the launch that needs a device carries the reason.
            _probe_all_failed = True
            _probed_backend = "opencl"
    return _probed_backend


def _snapshot_backend(kernel_entries:Optional[DefaultDeviceEntries]=None)->str:
    """The backend the decorator reports for a kernel that has not launched yet.

    The real backend/device choice happens per call (``_default_target``); this only fills
    ``PyKernel.backend`` until the first launch overwrites it, so it never raises -- an
    all-unusable list decorates fine and fails at the launch that needs it, where the
    error can name the call. A kernel that named entries walks its own list here, one that
    did not walks the configured global, and the built-in probe order answers when neither
    resolves.
    """
    with _default_device_lock:
        entries:Optional[DefaultDeviceEntries] = (
            kernel_entries if kernel_entries is not None else _default_devices)
    if entries is not None:
        resolved:Optional[Tuple[str, Optional[str]]] = _walk_entries(entries)
        if resolved is not None:
            return resolved[0]
    return _builtin_probe_backend()


def _default_backend()->str:
    """The backend an unspecified call uses, honouring ``config.default_device``."""
    return _default_target()[0]


def _resolve_device(backend:str, device_sel:Optional[str])->Tuple[object, str]:
    """Resolve a device within a backend: None/index/name substring ("name:ordinal" disambiguates); returns (device object, cache key)."""
    devices:List[object] = _backend_devices(backend)

    if not devices:
        if _probe_all_failed:
            # The probe already walked every backend and each one failed: this launch
            # fell back to the probe's never-raise answer, so the useful error is the
            # whole machine's, not this one backend's.
            raise RuntimeError(_no_runtime_message())
        if backend == "fpga":
            from ...fpga.oop.devices import no_vitis_message
            raise RuntimeError(no_vitis_message())
        raise RuntimeError(f"no {backend} devices found")

    if device_sel is None or device_sel.strip() == "":
        return devices[0], devices[0].name

    sel:str = device_sel.strip()
    index:int = 0
    if ":" in sel:
        name_part, idx_part = sel.rsplit(":", 1)
        if idx_part.strip().isdigit() and name_part.strip():
            sel = name_part.strip()
            index = int(idx_part)

    if sel.isdigit():
        # A numeric selector is an index, and a `:ordinal` after it is an offset into the
        # single match it names -- so `"0:1"` is device 1, not a silently ignored suffix.
        # The ordinal used to be read into `index` and then dropped here, which made
        # `"0:0"` and `"0:1"` resolve to the same device: a caller asking for the second GPU
        # ran on the first, and nothing said so.
        i:int = int(sel) + index
        if not (0 <= i < len(devices)):
            raise ValueError(f"device index {i} out of range (0..{len(devices)-1}) for backend '{backend}'")
        return devices[i], devices[i].name

    matches:List[object] = [d for d in devices if _device_match_keys(sel, d)]
    low_sel:str = sel.lower()
    exact:List[object] = [
        d for d in matches
        if (str(getattr(d, "name", "")).lower() == low_sel
            or short_device_name(str(getattr(d, "name", "") or "")) == low_sel)]
    if exact:
        # An exact device name (or its short list spelling) wins over a substring hit:
        # `fpga:xc7z020` names that device, not the first part whose name merely
        # contains it (`xc7z020i`).
        matches = exact
    if not matches:
        # A misspelled BACKEND reaches here as a device name, because a bare device name is
        # a documented spelling (`k["opencl:gfx1036"]`, `k["gfx1036"]`) and the selector
        # parser falls back to reading the whole string as one. The refusal is right -- nothing
        # matches -- but saying "no cuda device matches 'cuuda'" on a machine that never asked
        # for cuda names the wrong cause, so the message says what a backend is spelled like
        # and which one this launch was resolving against (K-26).
        raise ValueError(
            f"no {backend} device matches '{device_sel}'; available: "
            + ", ".join(d.name for d in devices)
            + f". '{device_sel}' is not a backend name either (a backend is one of "
            + ", ".join(DEFAULT_BACKEND_ORDER)
            + f"); it was read as a device name of '{backend}', which is what this launch "
              f"was resolving against. Check the spelling of both.")
    if index >= len(matches):
        raise ValueError(f"device match index {index} out of range for '{sel}' ({len(matches)} matches)")
    return matches[index], matches[index].name


def get_device(selector:str)->object:
    """Return the Device object for a "backend:device" selector string (the backend's own Device class).

    The backend part supports aliases (opencl/ocl/cl, cuda/cu, hip/rocm/amd); the device part is an
    index or a name/vendor/arch substring ("name:ordinal" disambiguates); with only the device part,
    the default backend (probed, in DEFAULT_BACKEND_ORDER's platform-dependent
    order) is used.
    """
    backend:Optional[str]
    device_sel:Optional[str]
    backend, device_sel = _parse_selector(selector)
    if backend is None:
        backend = _default_backend()
    return _resolve_device(backend, device_sel)[0]
