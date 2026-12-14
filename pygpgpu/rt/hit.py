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

import numpy as np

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


class Ray:
    """A ray: an origin, a direction, and the window it is allowed to hit in.

    Host-side only in v1 -- a kernel body spells the two vectors out as ``trace`` arguments
    rather than building this object -- but it is the value the oracle and the AD layer
    think in, and the type v2's intersection callbacks receive.
    """

    __slots__ = ("origin", "direction", "tmin", "tmax")

    def __init__(self, origin: object, direction: object,
                 tmin: float = 1e-3, tmax: float = float("inf")) -> None:
        self.origin = np.asarray(origin, dtype=np.float64)
        self.direction = np.asarray(direction, dtype=np.float64)
        self.tmin = float(tmin)
        self.tmax = float(tmax)

    def at(self, t: float) -> np.ndarray:
        """The point at distance ``t`` along the ray."""
        return self.origin + self.direction * t

    def __repr__(self) -> str:
        return f"Ray(origin={self.origin}, direction={self.direction})"


# The numpy dtype of the record. `np.dtype(cls)` on a ctypes structure answers a structured
# dtype with the same layout, which is exactly what the translator registers as the device
# type; this layout is not any vector, so the declaration stays a structure.
def hit_dtype() -> np.dtype:
    return np.dtype(Hit)


__all__ = ["Hit", "MISS", "Ray", "hit_dtype", "miss"]
