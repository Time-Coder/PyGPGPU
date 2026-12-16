"""Element-wise traversal over a scene, the reference the OptiX answers are checked against.

``trace_linear`` walks the scene's triangles for each ray through the interpreter's
Möller-Trumbore test. It needs no OptiX install and no GPU, runs on every platform, and
answers the same ``Hit`` records ``trace_optix`` does -- which is what makes the two
comparable in a test.

It is slow by design: a scene of a million triangles answers one ray in a million steps.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .hit import hit_dtype
from .oracle import trace

if TYPE_CHECKING:
    from .scene import Scene


def trace_linear(scene: "Scene", origins: np.ndarray, directions: np.ndarray,
                 tmin: float = 1e-3, tmax: float = float("inf")) -> np.ndarray:
    """One ``Hit`` record per ray, walked over the scene's triangles.

    ``tmin``/``tmax`` are the ray's search window, the same pair ``trace`` takes: a shadow
    ray is ``trace_linear(scene, o, d, tmin=eps, tmax=distance_to_light)``, and a hit past
    ``tmax`` is a miss.
    """
    origins = np.ascontiguousarray(np.asarray(origins, dtype=np.float32).reshape(-1, 3))
    directions = np.ascontiguousarray(
        np.asarray(directions, dtype=np.float32).reshape(-1, 3))
    if origins.shape[0] != directions.shape[0]:
        raise ValueError(
            f"origins and directions must have the same count, got {origins.shape[0]} and "
            f"{directions.shape[0]}")
    records = np.zeros(origins.shape[0], dtype=hit_dtype())
    for index in range(origins.shape[0]):
        hit = trace(scene, origins[index], directions[index], tmin=float(tmin),
                    tmax=float(tmax))
        records["hit"][index] = 1.0 if hit else 0.0
        records["t"][index] = hit.t
        records["prim_id"][index] = int(hit.prim_id)
        records["inst_id"][index] = int(hit.inst_id)
        for axis in range(3):
            records["position"][index][axis] = float(hit.position[axis])
            records["normal"][index][axis] = float(hit.normal[axis])
        for axis in range(2):
            records["uv"][index][axis] = float(hit.uv[axis])
    return records


__all__ = ["trace_linear"]
