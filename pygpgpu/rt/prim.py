"""``rt.Prim`` / ``rt.PrimHit``: custom primitives and their local hit records.

A custom primitive is an ordinary Python object with three methods:

* ``bounds()`` -- host-side local-space AABB, returning ``(lower, upper)``;
* ``intersect(ray)`` -- device-side closest-hit test returning ``PrimHit | None``;
* ``any_hit(ray)`` -- device-side occlusion test returning ``bool``.

Inheriting :class:`Prim` is optional; ``Instance`` validates the three callable
methods by duck typing.  ``PrimHit`` carries only the primitive-local answer; the
framework fills the uniform :class:`rt.Hit` record from it, the ray and the instance
context (world position, world normal, ids and the hit flag).
"""
from __future__ import annotations

import ctypes
from typing import Dict, Optional, Tuple

import numpy as np
from typing_extensions import Protocol

from ..vec_types import float2, float3


class PrimLike(Protocol):
    """The duck-typed contract ``Instance`` accepts for custom primitive geometry."""

    dirty: bool

    def bounds(self) -> Tuple[object, object]: ...

    def intersect(self, ray: object) -> "Optional[PrimHit]": ...

    def any_hit(self, ray: object) -> bool: ...


# Duck-typed primitives with __slots__ may refuse the metadata attributes; the
# fallback keeps the strong reference so an id can never be reused under a stale epoch.
_PRIM_STATE_FALLBACK: Dict[int, Tuple[object, int, bool]] = {}


def _observe_dirty(prim: object, epoch: int, seen: bool) -> Tuple[int, bool]:
    dirty = bool(getattr(prim, "dirty", False))
    if dirty and not seen:
        epoch += 1
        seen = True
    elif not dirty:
        seen = False
    return epoch, seen


def prim_dirty_epoch(prim: object) -> int:
    """The dirty epoch of ``prim`` for reconciliation and rebuild tracking.

    A fresh ``dirty`` flag bumps the epoch once. Clearing ``dirty`` after a rebuild
    keeps the epoch, so a second scene or device whose cached state still carries an
    older epoch still sees a pending rebuild.
    """
    epoch = int(getattr(prim, "_pygpgpu_prim_epoch", 0))
    seen = bool(getattr(prim, "_pygpgpu_prim_seen_dirty", False))
    epoch, seen = _observe_dirty(prim, epoch, seen)
    try:
        setattr(prim, "_pygpgpu_prim_epoch", epoch)
        setattr(prim, "_pygpgpu_prim_seen_dirty", seen)
        return epoch
    except AttributeError:
        key = id(prim)
        existing = _PRIM_STATE_FALLBACK.get(key)
        if existing is not None and existing[0] is prim:
            epoch, seen = _observe_dirty(prim, existing[1], existing[2])
        _PRIM_STATE_FALLBACK[key] = (prim, epoch, seen)
        return epoch


def clear_prim_dirty(prim: object) -> None:
    """Clear ``prim.dirty`` after its device structure was rebuilt."""
    if not bool(getattr(prim, "dirty", False)):
        return
    try:
        setattr(prim, "dirty", False)
    except AttributeError as error:
        raise TypeError(
            f"custom primitive of type {type(prim).__name__} has dirty=True but its "
            f"dirty attribute cannot be cleared: {error}") from None
    # A framework-managed seen marker stays true only while dirty is true.
    try:
        setattr(prim, "_pygpgpu_prim_seen_dirty", False)
    except AttributeError:
        existing = _PRIM_STATE_FALLBACK.get(id(prim))
        if existing is not None and existing[0] is prim:
            _PRIM_STATE_FALLBACK[id(prim)] = (prim, existing[1], False)


class Prim:
    """Base class for custom primitives; duck typing is accepted without inheriting.

    ``dirty`` marks the primitive as changed so the next scene rebuild packs its data and
    re-runs ``bounds()``.  ``update()`` is the convenience spelling for ``dirty = True``.
    """

    dirty: bool = False

    def update(self) -> None:
        """Mark this primitive changed so the next launch rebuilds its structure."""
        self.dirty = True

    def bounds(self) -> Tuple[object, object]:
        """Host-side local-space AABB, as ``(lower, upper)``."""
        raise NotImplementedError(
            "a custom primitive must implement bounds() returning (lower, upper)")

    def intersect(self, ray: object) -> "Optional[PrimHit]":
        """Device-side closest-hit test, answer a local ``PrimHit`` or ``None``."""
        raise NotImplementedError(
            "a custom primitive must implement intersect(ray) -> PrimHit | None")

    def any_hit(self, ray: object) -> bool:
        """Device-side occlusion test, answer whether the ray hits the primitive."""
        raise NotImplementedError(
            "a custom primitive must implement any_hit(ray) -> bool")


def _components(value: object, count: int, what: str) -> Tuple[float, ...]:
    """``value`` as ``count`` float components (vector, sequence or numpy row)."""
    x = getattr(value, "x", None)
    y = getattr(value, "y", None)
    z = getattr(value, "z", None)
    if (count == 3 and isinstance(x, (int, float, np.number))
            and isinstance(y, (int, float, np.number))
            and isinstance(z, (int, float, np.number))):
        return float(x), float(y), float(z)
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (count,):
        raise ValueError(
            f"a PrimHit's {what} must have {count} components, got shape {array.shape}")
    return tuple(float(array[index]) for index in range(count))


class _PrimHitLayout(ctypes.Structure):
    """The fixed device layout of a local primitive hit."""

    _fields_ = [
        ("t", ctypes.c_float),
        ("normal", float3),
        ("uv", float2),
        ("_hit", ctypes.c_uint32),
    ]


class PrimHit(_PrimHitLayout):
    """The primitive-local result ``Prim.intersect`` answers.

    ``t`` is the ray parameter, ``normal`` the local-space geometric normal and ``uv``
    the optional two-component surface coordinate (zero when omitted).  The private
    ``_hit`` field is the device-side presence flag: a returned ``PrimHit`` sets it, a
    ``return None`` lowers to the zero record.
    """

    def __init__(self, t: float, normal: object,
                 uv: Optional[object] = None) -> None:
        ctypes.Structure.__init__(self)
        self.t = float(t)
        self.normal = normal
        self.uv = (0.0, 0.0) if uv is None else uv
        self._hit = 1

    @property
    def normal(self) -> np.ndarray:  # type: ignore[override]
        record = _PrimHitLayout.normal.__get__(self)
        return np.array([record.x, record.y, record.z], dtype=np.float64)

    @normal.setter
    def normal(self, value: object) -> None:
        nx, ny, nz = _components(value, 3, "normal")
        _PrimHitLayout.normal.__set__(self, float3(nx, ny, nz))

    @property
    def uv(self) -> np.ndarray:  # type: ignore[override]
        record = _PrimHitLayout.uv.__get__(self)
        return np.array([record.x, record.y], dtype=np.float64)

    @uv.setter
    def uv(self, value: object) -> None:
        u, v = _components(value, 2, "uv")
        _PrimHitLayout.uv.__set__(self, float2(u, v))

    def __repr__(self) -> str:
        return (f"PrimHit(t={self.t:g}, normal={self.normal.tolist()}, "
                f"uv={self.uv.tolist()})")


def prim_hit_dtype() -> np.dtype:
    """The numpy dtype of the local hit record the device callbacks carry."""
    return np.dtype(PrimHit)


def prim_hit_miss() -> PrimHit:
    """A zero local hit record, the device-side spelling of ``return None``."""
    record = PrimHit(0.0, (0.0, 0.0, 0.0), (0.0, 0.0))
    record._hit = 0
    return record


_REQUIRED_METHODS: Tuple[str, ...] = ("bounds", "intersect", "any_hit")


def missing_prim_methods(value: object) -> Tuple[str, ...]:
    """The required custom-primitive methods ``value`` does not provide callably."""
    base_methods = {Prim.bounds, Prim.intersect, Prim.any_hit}
    missing = []
    for name in _REQUIRED_METHODS:
        method = getattr(value, name, None)
        if not callable(method):
            missing.append(name)
            continue
        function = getattr(method, "__func__", method)
        if function in base_methods:
            missing.append(name)
    return tuple(missing)


def validate_prim(value: object, where: str = "geometry") -> PrimLike:
    """Validate the duck-typed custom primitive contract and return ``value``."""
    missing = missing_prim_methods(value)
    if missing:
        raise TypeError(
            f"{where} must provide callable bounds, intersect and any_hit methods for a "
            f"custom primitive, but {type(value).__name__} is missing "
            f"{', '.join(missing)}")
    from typing import cast

    return cast(PrimLike, value)


def read_prim_hit(value: object) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    """Read ``(t, normal, uv)`` off a host-guest ``PrimHit`` (or compatible object).

    A callback may return any object with ``t``, ``normal`` and optional ``uv``
    attributes; the framework validates the numbers and builds the uniform ``Hit``.
    """
    if value is None:
        return None
    for required in ("t", "normal"):
        if not hasattr(value, required):
            raise TypeError(
                f"a custom primitive's intersect() must return rt.PrimHit or None; "
                f"the returned {type(value).__name__} has no '{required}' attribute")
    t = float(getattr(value, "t"))
    normal = np.asarray(_components(getattr(value, "normal"), 3, "normal"),
                        dtype=np.float64)
    raw_uv = getattr(value, "uv", None)
    if raw_uv is None:
        uv = np.zeros(2, dtype=np.float64)
    else:
        uv = np.asarray(_components(raw_uv, 2, "uv"), dtype=np.float64)
    return t, normal, uv


__all__ = [
    "Prim", "PrimHit", "PrimLike", "missing_prim_methods", "prim_hit_dtype",
    "prim_hit_miss", "read_prim_hit", "validate_prim",
]
