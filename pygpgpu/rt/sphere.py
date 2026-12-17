"""Built-in ``rt.Sphere`` custom primitive using the ``Prim`` / ``PrimHit`` contract."""
from __future__ import annotations

import numpy as np

from .prim import Prim, PrimHit
from ..vec_types.funcs import sqrt


class Sphere(Prim):
    """An analytic sphere primitive: local-space sphere centered at ``center``."""

    def __init__(self, center: object, radius: float) -> None:
        array = np.asarray(center, dtype=np.float32).reshape(-1)
        if array.shape != (3,):
            raise ValueError(f"Sphere center must have three components, got {array.shape}")
        value = float(radius)
        if not (value > 0.0):
            raise ValueError(f"Sphere radius must be positive, got {radius}")
        self.center = array
        self.radius = value

    def bounds(self):
        r = self.radius
        return self.center - r, self.center + r

    def intersect(self, ray):
        ox = ray.origin[0] - self.center[0]
        oy = ray.origin[1] - self.center[1]
        oz = ray.origin[2] - self.center[2]
        dx = ray.direction[0]
        dy = ray.direction[1]
        dz = ray.direction[2]
        b = ox * dx + oy * dy + oz * dz
        c = ox * ox + oy * oy + oz * oz - self.radius * self.radius
        disc = b * b - c
        if disc < 0.0:
            return None
        t = -b - sqrt(disc)
        if t < ray.tmin or t > ray.tmax:
            return None
        nx = (ox + dx * t) / self.radius
        ny = (oy + dy * t) / self.radius
        nz = (oz + dz * t) / self.radius
        return PrimHit(t=t, normal=(nx, ny, nz), uv=(0.5, 0.5))

    def any_hit(self, ray):
        return self.intersect(ray) is not None


__all__ = ["Sphere"]
