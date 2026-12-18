"""Host-side custom primitive traversal: the oracle reference for ``rt.Prim`` scenes."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .hit import Ray
from .prim import read_prim_hit
from .scene import Scene


def _ray_vectors(origin: object, direction: object) -> Tuple[np.ndarray, np.ndarray]:
    from .oracle import _ray_vector

    return _ray_vector(origin, "origin"), _ray_vector(direction, "direction")


def _local_ray(inverse: np.ndarray, origin: np.ndarray, direction: np.ndarray,
               tmin: float, tmax: float) -> Tuple[Ray, float]:
    """Transform a world ray into primitive-local space.

    The local direction is normalized so the callback's ray parameter ``t`` stays a
    unit-direction parameter (non-uniform scaling would otherwise change its length and
    break callbacks that assume a unit ray direction).  The world parameter is
    ``t_local / scale`` and the window is scaled to match.  Answers ``(ray, scale)``.
    """
    local_origin = inverse[:3, :3] @ origin + inverse[:3, 3]
    raw_direction = inverse[:3, :3] @ direction
    scale = float(np.linalg.norm(raw_direction))
    if scale > 0.0:
        local_direction = raw_direction / scale
    else:
        local_direction = raw_direction
    local_tmin = tmin * scale if scale > 0.0 else tmin
    local_tmax = tmax * scale if scale > 0.0 else tmax
    return (Ray(local_origin, local_direction, tmin=local_tmin, tmax=local_tmax),
            scale)


def _world_normal(inverse: np.ndarray, local_normal: np.ndarray,
                  direction: np.ndarray) -> np.ndarray:
    normal = inverse[:3, :3].T @ local_normal
    length = float(np.linalg.norm(normal))
    if length > 0.0:
        normal = normal / length
    if float(np.dot(normal, direction)) > 0.0:
        normal = -normal
    return normal


def nearest_prim(scene: Scene, origin: object, direction: object,
                 tmin: float, tmax: float, best_t: float = float("inf")
                 ) -> "Optional[Tuple[float, np.ndarray, np.ndarray, np.ndarray, int, int]]":
    """The nearest custom primitive hit inside the window (or None).

    Answers ``(t, position, normal, uv, prim_id, inst_id)``. The traversal order is
    instances in scene order and primitives in their list order; exact ties keep the
    earlier hit, matching the device helper's strict ``t < best_t`` update.
    """
    o, d = _ray_vectors(origin, direction)
    best: "Optional[Tuple[float, np.ndarray, np.ndarray, np.ndarray, int, int]]" = None
    limit = float(best_t)
    for position, instance in enumerate(scene):
        prims = instance.geometry_prims()
        if not prims:
            continue
        matrix = np.asarray(instance.transform, dtype=np.float64)
        try:
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                f"Instance transform at position {position} is singular and cannot be "
                f"inverted: {error}") from None
        instance_id = instance.resolved_id(position)
        for prim_id, prim in enumerate(prims):
            ray, scale = _local_ray(inverse, o, d, float(tmin), float(tmax))
            local = read_prim_hit(prim.intersect(ray))
            if local is None:
                continue
            local_t, local_normal, uv = local
            t = local_t / scale if scale > 0.0 else local_t
            if not (float(tmin) <= t <= float(tmax)):
                continue
            if not (t < limit):
                continue
            limit = t
            world_normal = _world_normal(inverse, local_normal, d)
            hit_position = o + d * t
            best = (t, hit_position, world_normal, uv, prim_id, instance_id)
    return best


def any_hit_prim(scene: Scene, origin: object, direction: object,
                 tmin: float, tmax: float) -> bool:
    """Whether any custom primitive's ``any_hit`` accepts the ray in the window."""
    o, d = _ray_vectors(origin, direction)
    for position, instance in enumerate(scene):
        prims = instance.geometry_prims()
        if not prims:
            continue
        matrix = np.asarray(instance.transform, dtype=np.float64)
        try:
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            continue
        for prim in prims:
            ray, _scale = _local_ray(inverse, o, d, float(tmin), float(tmax))
            if bool(prim.any_hit(ray)):
                return True
    return False


__all__ = ["any_hit_prim", "nearest_prim"]
