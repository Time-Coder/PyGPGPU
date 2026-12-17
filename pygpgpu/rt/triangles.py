"""``rt.Triangles``: a triangle build input, adopted or copied.

A ``Triangles`` is the smallest thing an acceleration structure builder can consume: a
``(N, 3)`` ``float32`` vertex buffer and an optional ``(M, 3)`` ``uint32`` index buffer.
It is not a mesh model -- there are no normals, UV sets, groups or materials -- because
the ray-tracing layer deliberately owns none of those facts.

Ownership (``adopt-or-copy``)
-----------------------------
The constructor validates, then either **adopts** the caller's array or takes a copy:

* an array that is already a contiguous ``pygpgpu.numpy`` array of the exact dtype is
  **adopted**: ``tri.vertices is your_array``, and writing through it writes the scene.
* everything else (plain numpy, a different dtype, a non-contiguous view, a list) is
  **copied** into a normalized contiguous buffer the scene owns; writing the caller's
  original afterwards does not change the scene.

The dtype is validated exactly, never silently converted -- a ``float64`` array is refused
with the ``astype`` spelling. Continuity is not a precondition for the copy path (a
strided input is copied contiguously); a non-contiguous ``pygpgpu.numpy`` array falls back
to the copy path rather than being ``ascontiguousarray``'d, because that would produce a
new object the caller's later writes could not reach.

Known boundary: a write that bypasses numpy's protocol (``tri.vertices.view(np.ndarray)``,
mutating ``.base``) is not tracked on the adopted path. Write through the array's own
indexing, or with ``np.copyto``, so the change is recorded.
"""
from __future__ import annotations

from typing import Optional, Tuple, cast
from typing_extensions import Protocol

import numpy as np

VERTEX_DTYPE = np.dtype(np.float32)
INDEX_DTYPE = np.dtype(np.uint32)
# What a sampler answers per pixel: `(i, j)` in a figure's terms -- j is the row.
UV_DTYPE = np.dtype([("u", np.float32), ("v", np.float32)])
DECLARED_DTYPE = np.dtype([("inst", np.uint32), ("prim", np.uint32)])


def _gnp_class() -> type:
    """The class of the device-resident array layer, imported where it is used.

    It is a package FACADE member (``pygpgpu.numpy.ndarray`` is the module), so the class
    is one level deeper; importing it at module level would pull the whole array layer in
    whenever ``rt`` is imported.
    """
    from ..numpy.ndarray import ndarray as _GnpArray
    return _GnpArray


def _is_gnp_array(value: object) -> bool:
    """Whether ``value`` is an array of the device-resident layer (``pygpgpu.numpy``)."""
    return isinstance(value, _gnp_class())


class _GnpState(Protocol):
    """The one fact ``rt`` reads off a device-resident array: the epoch of its family.

    The array class is the facade member described above; this protocol states the single
    attribute accessed, so the epoch read does not depend on the class' full surface.
    """
    _state: "_GnpFamily"


class _GnpFamily(Protocol):
    epoch: int


def _adoptable(value: object) -> bool:
    """Whether ``value`` is a contiguous device-resident array, i.e. one we can adopt."""
    return (_is_gnp_array(value) and isinstance(value, np.ndarray)
            and bool(value.flags["C_CONTIGUOUS"]))


def _as_gnp(value: object) -> "_GnpState":
    """Narrow an adopted value to the array layer's epoch carrier (checked by the caller)."""
    return cast("_GnpState", value)


def _numpy_view(value: object) -> np.ndarray:
    """The numpy view of an adopted array; it aliases the same bytes, never a copy."""
    assert isinstance(value, np.ndarray)
    return value


def _validate_vertices(array: np.ndarray, where: str) -> None:
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(
            f"{where} must have shape (N, 3): one row of x, y, z per vertex, got "
            f"{array.shape}")
    if array.dtype != VERTEX_DTYPE:
        raise ValueError(
            f"{where} must be float32 (the width a device triangle input reads), got "
            f"{array.dtype}; convert with .astype(np.float32)")
    if array.shape[0] == 0:
        raise ValueError(f"{where} is empty: a triangle build input needs vertices")


def _validate_indices(array: np.ndarray, vertex_count: int) -> None:
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(
            f"indices must have shape (M, 3): one row of three vertex indices per "
            f"triangle, got {array.shape}")
    if array.dtype != INDEX_DTYPE:
        raise ValueError(
            f"indices must be uint32, got {array.dtype}; convert with "
            f".astype(np.uint32)")
    if array.shape[0] == 0:
        raise ValueError("indices is empty: a geometry needs at least one triangle")
    if int(array.max()) >= vertex_count:
        raise ValueError(
            f"indices name vertex {int(array.max())} but the buffer holds "
            f"{vertex_count} vertices")


class _Owned:
    """One validated array plus the version that says when it last changed.

    ``array`` is always the array object the caller handed over -- for an adopted input
    that is their own array (so they can keep writing through it), for a copied one it is
    the copy the scene owns. ``adopted`` records which of the two produced it.
    """

    __slots__ = ("array", "adopted", "version")

    def __init__(self, array: np.ndarray, adopted: bool, version: int) -> None:
        self.array = array
        self.adopted = adopted
        self.version = version


class Triangles:
    """A triangle soup: ``(N, 3)`` float32 vertices and optional ``(M, 3)`` uint32 indices.

    Without indices the vertices are read three at a time (a triangle soup). With them,
    each row names three vertices. Construct it once and edit it in place; the scene
    notices the change at its next launch (``version`` moves), the same way writing a
    ``@kernel`` argument's array does.
    """

    def __init__(self, vertices: object, indices: Optional[object] = None) -> None:
        self._version = 0
        self._vertices = self._own_vertices(vertices)
        self._indices: Optional[_Owned] = None
        if indices is not None:
            self._indices = self._own_indices(indices)

    # -- ownership --

    def _own_vertices(self, vertices: object) -> _Owned:
        # `np.asarray` on a `pygpgpu.numpy` array answers a PLAIN view, so the adoption
        # test has to be made on the caller's own object, before any normalization.
        if _adoptable(vertices):
            array = _numpy_view(vertices)
            _validate_vertices(array, "vertices")
            return _Owned(array, True, self._version)
        array = np.asarray(vertices)
        _validate_vertices(array, "vertices")
        return _Owned(np.array(array, dtype=VERTEX_DTYPE, order="C", copy=True),
                      False, self._version)

    def _own_indices(self, indices: object) -> _Owned:
        if _adoptable(indices):
            array = _numpy_view(indices)
            _validate_indices(array, self.vertex_count)
            return _Owned(array, True, self._version)
        array = np.asarray(indices)
        _validate_indices(array, self.vertex_count)
        return _Owned(np.array(array, dtype=INDEX_DTYPE, order="C", copy=True),
                      False, self._version)

    # -- public state --

    @property
    def vertices(self) -> np.ndarray:
        """The vertex buffer the builder reads (``(N, 3)`` float32)."""
        return self._vertices.array

    @vertices.setter
    def vertices(self, vertices: object) -> None:
        self._vertices = self._own_vertices(vertices)
        self._touch()

    @property
    def indices(self) -> Optional[np.ndarray]:
        """The index buffer the builder reads, or ``None`` for a triangle soup."""
        return None if self._indices is None else self._indices.array

    @indices.setter
    def indices(self, indices: Optional[object]) -> None:
        if indices is None:
            self._indices = None
        else:
            self._indices = self._own_indices(indices)
        self._touch()

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def triangle_count(self) -> int:
        indices = self.indices
        if indices is None:
            return self.vertex_count // 3
        return int(indices.shape[0])

    @property
    def vertices_adopted(self) -> bool:
        """Whether ``vertices`` *is* the array the caller passed (no copy was made)."""
        return self._vertices.adopted

    @property
    def indices_adopted(self) -> bool:
        return self._indices is not None and self._indices.adopted

    @property
    def version(self) -> int:
        """Moves whenever the geometry changed; the scene rebuilds when it does."""
        return self._version

    def _touch(self) -> None:
        self._version += 1

    def _revision(self) -> Tuple[object, ...]:
        """Everything that decides whether the scene must rebuild this geometry.

        The object identities catch a reassignment, the family epochs catch an in-place
        write on either ownership path, and ``version`` catches what the epochs miss (a
        non-``pygpgpu.numpy`` array's contents, a reassignment that happens to land on an
        equally shaped object). Reading an array's epoch needs no device.
        """
        gnp_class = _gnp_class()
        vertices = self.vertices
        parts: list = [id(vertices)]
        if isinstance(vertices, gnp_class):
            parts.append(_as_gnp(vertices)._state.epoch)
        indices = self.indices
        if indices is None:
            parts.append(None)
        else:
            parts.append(id(indices))
            if isinstance(indices, gnp_class):
                parts.append(_as_gnp(indices)._state.epoch)
        parts.append(self._version)
        return tuple(parts)

    def __repr__(self) -> str:
        mode = "adopted" if self.vertices_adopted else "copied"
        return (f"Triangles({self.triangle_count} triangles, {mode} vertices)")


__all__ = ["Triangles", "VERTEX_DTYPE", "INDEX_DTYPE"]
