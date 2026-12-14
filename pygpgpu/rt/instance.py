"""``rt.Instance``: one occurrence of a geometry, with a world transform and an id.

An instance is the whole of what a unified scene adds to a geometry: where it is, which
id a kernel sees for it in ``Hit.inst_id``, and which mask it belongs to. It is not a scene
graph node -- hierarchy belongs to the caller's own scene model (a USD stage, a glTF
loader), which flattens to world transforms before handing them here.

The transform is snapshotted: assigning a matrix copies its 64 bytes, so a later edit of
the caller's ``M`` does not silently move the instance. The convention is the package's
own -- ``p' = M @ p``, column vector on the right. (USD's ``GfMatrix4d`` is the transpose
of this; an adapter must transpose before handing it over.)
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .triangles import Triangles

IDENTITY = np.eye(4, dtype=np.float32)


def _snapshot_transform(transform: Optional[object]) -> np.ndarray:
    if transform is None:
        return IDENTITY.copy()
    array = np.asarray(transform)
    if array.shape != (4, 4):
        raise ValueError(
            f"transform must be a 4x4 matrix (p' = M @ p), got shape {array.shape}")
    if array.dtype.kind not in "fiu":
        raise ValueError(f"transform must hold real numbers, got dtype {array.dtype}")
    return np.array(array, dtype=np.float32, order="C", copy=True)


def _check_id(instance_id: Optional[int]) -> None:
    if instance_id is None:
        return
    value = int(instance_id)
    if value < 0 or value > 0xFFFFFFFE:
        raise ValueError(
            f"id must fit uint32 and must not be 0xFFFFFFFF (reserved for a miss), "
            f"got {instance_id}")


class Instance:
    """One placement of a :class:`Triangles` in the scene."""

    def __init__(self, geometry: Triangles, transform: Optional[object] = None,
                 id: Optional[int] = None, mask: int = 0xFF) -> None:
        if not isinstance(geometry, Triangles):
            raise TypeError(
                f"Instance() takes an rt.Triangles as its geometry, got "
                f"{type(geometry).__name__}")
        _check_id(id)
        mask_value = int(mask)
        if mask_value < 0 or mask_value > 0xFF:
            raise ValueError(f"mask must fit 8 bits (0..255), got {mask}")
        self.geometry = geometry
        self._transform = _snapshot_transform(transform)
        self._transform_version = 0
        self.id = id
        self.mask = mask_value

    @property
    def transform(self) -> np.ndarray:
        """The world matrix (``p' = M @ p``); the scene refits when this changes."""
        return self._transform

    @transform.setter
    def transform(self, transform: Optional[object]) -> None:
        self._transform = _snapshot_transform(transform)
        self._transform_version += 1

    @property
    def transform_version(self) -> int:
        """Moves on every transform assignment; the scene refits (not rebuilds) on it."""
        return self._transform_version

    def resolved_id(self, position: int) -> int:
        """The id a kernel sees: the caller's, or this instance's position when omitted."""
        return position if self.id is None else int(self.id)

    def __repr__(self) -> str:
        return (f"Instance({self.geometry!r}, id={self.id}, "
                f"transform_version={self._transform_version})")


__all__ = ["Instance", "IDENTITY"]
