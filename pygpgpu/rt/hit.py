"""``rt.Hit``: one ray intersection, carried through a kernel body.

The record has a fixed layout the device and the host agree on, and that layout is
expressed the way this package already expresses structure values -- a ``ctypes``
structure whose ``np.dtype`` is the device record. A kernel that writes ``h.t`` or reads
``h.normal`` therefore goes through the ordinary structure-member path, with no special
case in the translator.

A miss is ``hit == False``, ``t == inf`` and both ids ``0xFFFFFFFF``. ``if h:`` is the
miss test, in a kernel body as well as on the host.
"""
from __future__ import annotations

import ctypes
from typing import Tuple

import numpy as np

from ..vec_types import float3

# The id a hit answers when the ray missed. A real instance or primitive id is a uint32,
# so every id a caller can construct is excluded by this one spelling.
MISS = 0xFFFFFFFF


class Hit(ctypes.Structure):
    """One ray intersection: the record a ``trace`` call answers.

    Fields, in the order the device layout fixes them:

    ``hit``      whether the ray intersected (1.0 stands in for a bool on the device)
    ``t``        ray parameter; ``inf`` on a miss
    ``position`` world-space hit point
    ``normal``   world-space geometric normal, face-forwarded
    ``prim_id``  triangle index within its geometry; ``0xFFFFFFFF`` on a miss
    ``uv``       barycentrics: ``P = (1-u-v)P0 + uP1 + vP2``
    ``inst_id``  the instance's ``id``; ``0xFFFFFFFF`` on a miss
    """

    _fields_ = [
        # `float` rather than `_Bool`: the device record has one layout, and a C `_Bool`
        # field is not one every backend's structure writer handles (OpenCL kernels
        # cannot take a bool argument, and the CUDA binding has no bool entry).
        ("hit", ctypes.c_float),
        ("t", ctypes.c_float),
        ("position", ctypes.c_float * 3),
        ("normal", ctypes.c_float * 3),
        ("prim_id", ctypes.c_uint32),
        ("uv", ctypes.c_float * 2),
        ("inst_id", ctypes.c_uint32),
    ]

    def __bool__(self) -> bool:
        return bool(self.hit)

    def __repr__(self) -> str:
        if not self.hit:
            return "Hit(miss)"
        return (f"Hit(t={self.t:g}, position={list(self.position)}, "
                f"normal={list(self.normal)}, prim_id={self.prim_id}, "
                f"inst_id={self.inst_id})")


# A miss, in the one spelling the device helper and the oracle both produce. `ctypes`
# zero-fills a structure, and a zero `t` would be a hit at the ray origin, so the default is
# set explicitly wherever a miss is built.
def miss() -> Hit:
    """A ``Hit`` describing "the ray missed", matching the device helper's record."""
    record = Hit()
    record.hit = 0.0
    record.t = float("inf")
    record.prim_id = MISS
    record.inst_id = MISS
    return record


def _hit(hit: bool, t: float, position: object, normal: object,
         prim_id: int, inst_id: int, uv: object) -> Hit:
    """Build a ``Hit`` from python/numpy values, as the device helper fills it."""
    record = Hit()
    record.hit = 1.0 if hit else 0.0
    record.t = float(t)
    position_values = np.asarray(position, dtype=np.float32).reshape(3)
    normal_values = np.asarray(normal, dtype=np.float32).reshape(3)
    uv_values = np.asarray(uv, dtype=np.float32).reshape(2)
    for axis in range(3):
        record.position[axis] = float(position_values[axis])
        record.normal[axis] = float(normal_values[axis])
    for axis in range(2):
        record.uv[axis] = float(uv_values[axis])
    record.prim_id = int(prim_id)
    record.inst_id = int(inst_id)
    return record


def _components3(value: object, what: str) -> Tuple[float, float, float]:
    """Three real components from a vector, sequence, or numpy row."""
    axes = (getattr(value, "x", None), getattr(value, "y", None),
            getattr(value, "z", None))
    x, y, z = axes
    if (isinstance(x, (int, float, np.number))
            and isinstance(y, (int, float, np.number))
            and isinstance(z, (int, float, np.number))):
        return float(x), float(y), float(z)
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,):
        raise ValueError(
            f"a Ray's {what} must have three components, got shape {array.shape}")
    return float(array[0]), float(array[1]), float(array[2])


class _RayVector(np.ndarray):
    """A host ray's vector field: a numpy row with friendly ``x``/``y``/``z`` names."""

    @property
    def x(self) -> float:  # type: ignore[override]
        return float(self[0])

    @property
    def y(self) -> float:  # type: ignore[override]
        return float(self[1])

    @property
    def z(self) -> float:  # type: ignore[override]
        return float(self[2])


def _ray_vector(array: np.ndarray) -> _RayVector:
    return array.view(_RayVector)


class _RayLayout(ctypes.Structure):
    """The fixed device layout of a ray: four fields, no padding surprises."""

    _fields_ = [
        ("origin", float3),
        ("direction", float3),
        ("tmin", ctypes.c_float),
        ("tmax", ctypes.c_float),
    ]


class Ray(_RayLayout):
    """A ray: an origin, a direction, and the window it is allowed to hit in.

    The same fixed record travels on the host and in a kernel body, exactly like
    ``Hit``. The four fields are ``origin``/``direction`` (``float3``),
    ``tmin`` (default ``1e-3``) and ``tmax`` (default ``+inf``). On the host the two
    vectors read as numpy float64 arrays (the pre-record API); on the device they
    are ``float3`` values.
    """

    def __init__(self, origin: object, direction: object,
                 tmin: float = 1e-3, tmax: float = float("inf")) -> None:
        ctypes.Structure.__init__(self)
        self.origin = origin
        self.direction = direction
        self.tmin = float(tmin)
        self.tmax = float(tmax)

    @property
    def origin(self) -> np.ndarray:
        record = _RayLayout.origin.__get__(self)
        return _ray_vector(np.array([record.x, record.y, record.z], dtype=np.float64))

    @origin.setter
    def origin(self, value: object) -> None:
        ox, oy, oz = _components3(value, "origin")
        _RayLayout.origin.__set__(self, float3(ox, oy, oz))

    @property
    def direction(self) -> np.ndarray:
        record = _RayLayout.direction.__get__(self)
        return _ray_vector(np.array([record.x, record.y, record.z], dtype=np.float64))

    @direction.setter
    def direction(self, value: object) -> None:
        dx, dy, dz = _components3(value, "direction")
        _RayLayout.direction.__set__(self, float3(dx, dy, dz))

    def at(self, t: float) -> np.ndarray:
        """The point at distance ``t`` along the ray."""
        return self.origin + self.direction * float(t)

    def __repr__(self) -> str:
        origin = self.origin
        direction = self.direction
        return (f"Ray(origin=({origin[0]:g}, {origin[1]:g}, {origin[2]:g}), "
                f"direction=({direction[0]:g}, {direction[1]:g}, {direction[2]:g}), "
                f"tmin={self.tmin:g}, tmax={self.tmax:g})")


# The numpy dtype of the record. `np.dtype(cls)` on a ctypes structure answers a structured
# dtype with the same layout, which is exactly what the translator registers as the device
# type; this layout is not any vector, so the declaration stays a structure.
def hit_dtype() -> np.dtype:
    return np.dtype(Hit)


def ray_dtype() -> np.dtype:
    return np.dtype(Ray)


__all__ = ["Hit", "MISS", "Ray", "hit_dtype", "miss", "ray_dtype"]
