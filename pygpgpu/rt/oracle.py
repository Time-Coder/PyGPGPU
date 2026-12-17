"""The ``python`` backend's traversal: a brute-force oracle over a scene's own bytes.

Every other backend traverses an accelerated structure; this one does not. It reads the
scene's triangles straight out of the adopted-or-copied buffers and walks them all, which
is slow by design and correct by construction -- the point of an oracle is to be an
*independent* answer, not a fast one. Any device backend whose acceleration structure
disagrees with this file is wrong.

The two entry points answer what the device builtins answer, through the same ``Hit``:

* :func:`trace` -- the nearest triangle inside ``[tmin, tmax]``;
* :func:`trace_any` -- whether any triangle is inside the window (a shadow ray's "blocked").

The constants and the barycentric formula are the contract's, written once here.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .hit import Hit, Ray, _hit, miss
from .scene import Scene
from .triangles import Triangles

# Barycentric weights below this are floating-point noise, not a hit point on the triangle.
_EDGE_EPS = 1e-7


def _host(array: object) -> np.ndarray:
    """A plain numpy view of ``array`` that is current on the host.

    A ``pygpgpu.numpy`` array may hold its newest bytes on a device; asking it to become
    current first is what keeps the oracle reading what a device would upload.
    """
    ensure = getattr(array, "_ensure_host_bytes", None)
    if ensure is not None:
        ensure()
    return np.asarray(array)


def _triangles_of(geometry: Triangles) -> np.ndarray:
    """The geometry's vertices reshaped to one ``(T, 3, 3)`` block of triangles."""
    vertices = _host(geometry.vertices)
    indices = geometry.indices
    if indices is None:
        return vertices.reshape(-1, 3, 3).astype(np.float64)
    return vertices[_host(indices).astype(np.int64)].astype(np.float64)


def _world_triangles(scene: Scene) -> "Tuple[np.ndarray, np.ndarray, np.ndarray]":
    """Every triangle in the scene, already in world space, with its ids.

    Returns ``(triangles, instance_ids, primitive_ids)``. A scene with no instances answers
    three empty arrays, which the two traces treat as "nothing to hit".

    A winding-reversing transform (a negative determinant -- a mirror) flips which side of
    a triangle is its front, so its two trailing corners are swapped and the geometric
    normal keeps meaning "the face's own normal" in world space.
    """
    blocks: List[np.ndarray] = []
    instance_ids: List[np.ndarray] = []
    primitive_ids: List[np.ndarray] = []
    for position, instance in enumerate(scene):
        if instance.geometry_prims() is not None:
            continue
        geometry = instance.geometry
        if not isinstance(geometry, Triangles):
            continue
        local = _triangles_of(geometry)
        if local.shape[0] == 0:
            continue
        matrix = np.asarray(instance.transform, dtype=np.float64)
        world = local @ matrix[:3, :3].T + matrix[:3, 3]
        if np.linalg.det(matrix[:3, :3]) < 0.0:
            world = world[:, ::-1, :]
        blocks.append(world)
        instance_ids.append(np.full(world.shape[0], instance.resolved_id(position),
                                    dtype=np.uint32))
        primitive_ids.append(np.arange(world.shape[0], dtype=np.uint32))
    if not blocks:
        return (np.zeros((0, 3, 3), dtype=np.float64), np.zeros(0, np.uint32),
                np.zeros(0, np.uint32))
    return (np.concatenate(blocks), np.concatenate(instance_ids),
            np.concatenate(primitive_ids))


def _nearest(origin: np.ndarray, direction: np.ndarray, triangles: np.ndarray,
             tmin: float = 0.0, tmax: float = float("inf")) -> "Tuple[int, float, np.ndarray]":
    """Moller-Trumbore, vectorized over every triangle at once.

    Answers ``(index, t, uv)`` for the nearest hit inside ``[tmin, tmax]``, with ``index``
    ``-1`` and ``t`` ``inf`` when the ray misses. The ray direction is not normalized, so
    ``t`` keeps the caller's parameterization. Exact ties break on the lowest triangle
    index, which is the oracle's documented tie rule.

    The window is part of the search, not a check afterwards: a triangle BEHIND the origin
    intersects the infinite line (at a negative ``t``) and, without the lower bound here,
    would win ``argmin`` over the real hit in front of it.
    """
    v0 = triangles[:, 0]
    edge1 = triangles[:, 1] - v0
    edge2 = triangles[:, 2] - v0
    pvec = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, pvec)
    # A ray parallel to a triangle's plane misses it; guarding the determinant keeps the
    # division from producing a silent infinity.
    valid = np.abs(determinant) > 1e-12
    inv = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=valid)
    tvec = origin - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv
    qvec = np.cross(tvec, edge1)
    v = (qvec @ direction) * inv
    t = np.einsum("ij,ij->i", edge2, qvec) * inv
    inside = (valid & (u >= -_EDGE_EPS) & (v >= -_EDGE_EPS)
              & (u + v <= 1.0 + _EDGE_EPS) & (t >= tmin) & (t <= tmax))
    if not inside.any():
        return -1, float("inf"), np.zeros(2, dtype=np.float64)
    distances = np.where(inside, t, np.inf)
    index = int(np.argmin(distances))
    if not np.isfinite(distances[index]):
        return -1, float("inf"), np.zeros(2, dtype=np.float64)
    return index, float(t[index]), np.array([u[index], v[index]], dtype=np.float64)


def _ray_vector(value: object, what: str) -> np.ndarray:
    """A ray's origin or direction as a plain float64 ``(3,)``.

    A ``pygf`` vector is a structured scalar whose dtype cannot be cast to ``float64``
    directly (``np.asarray`` is patched process-wide, and the cast is refused as unsafe), so
    its three components are read by attribute. Anything else -- an array, a tuple, a row of
    a ``(N, 3)`` buffer -- converts as usual.
    """
    components = getattr(value, "x", None), getattr(value, "y", None), getattr(value, "z", None)
    if all(component is not None for component in components):
        return np.array([float(component) for component in components  # type: ignore[arg-type]
                         if component is not None], dtype=np.float64)
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,):
        raise ValueError(f"a ray's {what} must have three components, got shape {array.shape}")
    return array


def _ray_window(origin: object, direction: Optional[object],
                tmin: Optional[float], tmax: Optional[float]) -> Tuple[object, object, float, float]:
    """``(origin, direction, tmin, tmax)`` from either spelling.

    A ``Ray`` carries its own window, so no second argument is accepted with it; the
    origin/direction shorthand keeps the explicit ``tmin=1e-3`` / ``tmax=+inf`` defaults.
    """
    if isinstance(origin, Ray):
        if direction is not None or tmin is not None or tmax is not None:
            raise TypeError(
                "trace(scene, ray) takes only the scene and the ray: a Ray carries its own "
                "origin, direction, tmin and tmax")
        return origin.origin, origin.direction, float(origin.tmin), float(origin.tmax)
    if direction is None:
        raise TypeError(
            "trace(scene, origin, direction) needs a direction, or pass one rt.Ray as "
            "trace(scene, ray)")
    return (origin, direction,
            1e-3 if tmin is None else float(tmin),
            float("inf") if tmax is None else float(tmax))


def trace(scene: Scene, origin: object, direction: Optional[object] = None,
          tmin: Optional[float] = None, tmax: Optional[float] = None) -> Hit:
    """The nearest hit of a ray against the scene, or a miss."""
    origin, direction, tmin, tmax = _ray_window(origin, direction, tmin, tmax)
    o = _ray_vector(origin, "origin")
    d = _ray_vector(direction, "direction")
    triangles, instance_ids, primitive_ids = _world_triangles(scene)
    hit = miss()
    best_t = float("inf")
    if triangles.shape[0] != 0:
        index, t, uv = _nearest(o, d, triangles, float(tmin), float(tmax))
        if index >= 0:
            best_t = float(t)
            surface = o + d * t
            # The geometric normal is edge(1,2) x edge(1,3) -- the winding's own normal,
            # which is the opposite of Moller-Trumbore's (edge1 x edge2) ordering.
            normal = np.cross(triangles[index, 2] - triangles[index, 1],
                              triangles[index, 0] - triangles[index, 1])
            length = np.linalg.norm(normal)
            normal = normal / length if length > 0 else normal
            # Face-forward: a normal pointing along the ray is flipped.
            if np.dot(normal, d) > 0:
                normal = -normal
            hit = _hit(True, float(t), surface, normal, int(primitive_ids[index]),
                       int(instance_ids[index]), uv)
    from .oracle_prims import nearest_prim

    prim = nearest_prim(scene, o, d, float(tmin), float(tmax), best_t)
    if prim is not None:
        t, surface, normal, uv, prim_id, inst_id = prim
        hit = _hit(True, float(t), surface, normal, int(prim_id), int(inst_id), uv)
    return hit


def trace_any(scene: Scene, origin: object, direction: Optional[object] = None,
              tmin: Optional[float] = None, tmax: Optional[float] = None) -> bool:
    """Whether any triangle or custom primitive blocks the ray inside the window."""
    origin, direction, tmin, tmax = _ray_window(origin, direction, tmin, tmax)
    triangles, _instance_ids, _primitive_ids = _world_triangles(scene)
    if triangles.shape[0] != 0:
        index, _t, _uv = _nearest(_ray_vector(origin, "origin"),
                                  _ray_vector(direction, "direction"), triangles,
                                  float(tmin), float(tmax))
        if index >= 0:
            return True
    from .oracle_prims import any_hit_prim

    return any_hit_prim(scene, origin, direction, float(tmin), float(tmax))


__all__ = ["trace", "trace_any"]
