"""A scene's triangles as they already sit in device memory.

An ``rt.Triangles`` adopts a contiguous ``pygpgpu.numpy`` vertex buffer, and such an
array keeps its own copy on every device it was used on. When the array's bytes are
CURRENT on the device a launch is about to trace on, the acceleration structure can be
built on that buffer directly: no download to the host, no second upload. This module
answers whether that is the case for one scene, and names the buffer.

The answer is narrow on purpose, because every condition below is one where the
world-space flatten and the device buffer would otherwise disagree:

* the scene holds exactly ONE triangle instance, and its transform is the identity --
  the flatten applies the transform on the host, so a moved or rotated instance is not
  the buffer's bytes;
* the vertex buffer is an adopted array of the device-resident layer, and that array's
  binding on ``(backend, device)`` is current (nothing changed on the host or on another
  device since it was copied, and no copy is still queued);
* the index buffer is readable on the host: it is small, and naming triangles by index
  needs no vertex gather -- the device buffer is read through the index rows.

Anything else answers None, and the caller falls back to the host flatten it always ran.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .instance import IDENTITY, Instance
from .scene import Scene
from .triangles import INDEX_DTYPE, Triangles


def _is_identity(matrix: np.ndarray) -> bool:
    """Whether a transform leaves every vertex byte where the buffer holds it.

    The comparison is exact: the flatten computes ``local @ M[:3, :3].T + M[:3, 3]`` in
    float32, and only the identity reproduces the buffer bit for bit (a unit scale with
    a zero translation is the identity; anything else re-rounds every coordinate).
    """
    return bool(np.array_equal(matrix, IDENTITY))


def _adopted_buffer(geometry: Triangles, backend: str, device: object) -> Optional[object]:
    """The resident device buffer of an adopted vertex array, or None."""
    if not geometry.vertices_adopted:
        return None
    vertices: object = geometry.vertices
    resident = getattr(vertices, "resident_binding", None)
    if resident is None:
        return None
    return resident(backend, device)


def _index_rows(geometry: Triangles) -> Optional[np.ndarray]:
    """The ``(T, 3)`` uint32 index rows, or None when they cannot be had on the host."""
    indices: Optional[np.ndarray] = geometry.indices
    if indices is None:
        return None
    ensure = getattr(indices, "_ensure_host_bytes", None)
    if ensure is not None:
        ensure()
    rows: np.ndarray = np.asarray(indices)
    if rows.dtype != INDEX_DTYPE or rows.ndim != 2 or rows.shape[1] != 3:
        return None
    return np.ascontiguousarray(rows, dtype=INDEX_DTYPE)


class DeviceGeometry:
    """One scene's triangles, already in the device memory a build can name."""

    __slots__ = ("buffer", "address", "indices", "triangle_count", "vertex_count")

    def __init__(self, buffer: object, address: int, indices: Optional[np.ndarray],
                 triangle_count: int, vertex_count: int) -> None:
        # The binding's buffer object, referenced for as long as the structure built
        # on it lives: the array may replace or release its binding, and the device
        # memory goes with the object nobody holds.
        self.buffer: object = buffer
        self.address: int = address
        # ``None`` for a triangle soup (the rows are ``0..3T`` in order); the caller
        # uploads or generates whatever index buffer its API needs.
        self.indices: Optional[np.ndarray] = indices
        self.triangle_count: int = triangle_count
        self.vertex_count: int = vertex_count

    def index_rows(self) -> np.ndarray:
        """The ``(T, 3)`` uint32 rows the geometry names, soup or indexed."""
        if self.indices is not None:
            return self.indices
        return np.arange(self.triangle_count * 3, dtype=INDEX_DTYPE).reshape(-1, 3)


def device_address(buffer: object) -> int:
    """The raw device address of one device-resident array's buffer.

    CUDA's and HIP's object bases hash to the handle they wrap, which is the one
    spelling both answer for a ``c_void_p`` and an ``int`` handle alike.
    """
    return int(hash(buffer))


def scene_device_geometry(scene: Scene, backend: str,
                          device: object) -> Optional[DeviceGeometry]:
    """``scene``'s triangles as resident device memory on ``(backend, device)``, or None.

    The conditions are the module's: one triangle instance at the identity, an adopted
    vertex array current on that device. A scene that also carries custom primitives
    still answers (its triangles are what this names); a scene with no triangle
    instance answers None.
    """
    triangle: Optional[Instance] = None
    for instance in scene:
        if instance.geometry_prims() is not None:
            continue
        if triangle is not None or not isinstance(instance.geometry, Triangles):
            return None
        triangle = instance
    if triangle is None:
        return None
    geometry: object = triangle.geometry
    if not isinstance(geometry, Triangles):
        return None
    if not _is_identity(triangle.transform):
        return None
    buffer: Optional[object] = _adopted_buffer(geometry, backend, device)
    if buffer is None:
        return None
    vertices: np.ndarray = geometry.vertices
    if vertices.dtype != np.float32 or not bool(vertices.flags["C_CONTIGUOUS"]):
        return None
    return DeviceGeometry(buffer, device_address(buffer), _index_rows(geometry),
                          geometry.triangle_count, geometry.vertex_count)


__all__ = ["DeviceGeometry", "device_address", "scene_device_geometry"]
