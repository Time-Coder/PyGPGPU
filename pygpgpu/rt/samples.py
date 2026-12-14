"""Sample geometry for the ray-tracing layer: unit meshes built from plain numpy.

The samples are small enough to read at a glance and big enough to expose every axis of
the hit record (instancing, barycentrics, face-forwarded normals). They are shared by the
plan's later milestones, so a demo kernel and a test that checks the same triangle agree
by construction instead of by coincidence.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

# A unit cube centred on the origin, outward-facing per face, as twelve triangles. Kept
# as explicit vertices (no shared corners) so the face indices can be read off the table.
_CORNERS = np.array([
    (-1.0, -1.0, -1.0), (1.0, -1.0, -1.0), (1.0, 1.0, -1.0), (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
], dtype=np.float32)

# Six faces, each two triangles, wound counter-clockwise when seen from outside.
_FACES = np.array([
    (0, 2, 1), (0, 3, 2),   # -z
    (4, 5, 6), (4, 6, 7),   # +z
    (0, 5, 4), (0, 1, 5),   # -y
    (3, 6, 2), (3, 7, 6),   # +y
    (0, 7, 3), (0, 4, 7),   # -x
    (1, 6, 5), (1, 2, 6),   # +x
], dtype=np.uint32)


def cube() -> Tuple[np.ndarray, np.ndarray]:
    """``(vertices, indices)`` for a unit cube scaled by 0.5: corners at +/- 0.5."""
    vertices = np.ascontiguousarray(_CORNERS * np.float32(0.5), dtype=np.float32)
    return vertices, _FACES.copy()


def quad() -> Tuple[np.ndarray, np.ndarray]:
    """A single quad in the z = 0 plane, spanning [-1, 1] on x and y."""
    vertices = np.array([
        (-1.0, -1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0),
    ], dtype=np.float32)
    indices = np.array([(0, 1, 2), (0, 2, 3)], dtype=np.uint32)
    return vertices, indices


def unit_triangle() -> Tuple[np.ndarray, np.ndarray]:
    """The canonical right triangle: ``(0,0,0) (1,0,0) (0,1,0)``.

    Every barycentric coordinate on it is a plain coordinate, which is what makes it the
    fixture for the ``uv`` contract.
    """
    vertices = np.array([
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
    ], dtype=np.float32)
    indices = np.array([(0, 1, 2)], dtype=np.uint32)
    return vertices, indices
