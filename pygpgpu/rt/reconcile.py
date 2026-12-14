"""What a scene knows about itself between builds: the reconciliation state machine.

A scene has no ``build()`` and no ``update()``. The launch reads a snapshot of three
constant-time facts and decides what to do with it -- rebuild, refit, or nothing -- and
this module is that decision, kept backend-neutral and device-free so it can be tested
without a GPU.

The facts, in the order they are checked (the cheapest refutation first):

1. **structure** -- the instance list (its length, and which ``Triangles`` object each
   entry names). A change here is a new scene's worth of work: rebuild.
2. **geometry** -- per distinct geometry, its :meth:`Triangles._revision`: object
   identities, the ``pygpgpu.numpy`` family epochs, and the version counter. A moved
   revision means the triangles changed: rebuild.
3. **instance** -- every ``Instance.transform_version``. Only transforms moved:
   refit. (A refit is a cheaper update that keeps the structure and re-bounds the
   leaves; it is only valid when the topology, and so the triangles, are untouched.)
4. **nothing** -- the snapshot is unchanged; the device structure is current.
"""
from __future__ import annotations

from enum import Enum
from typing import List, Sequence, Tuple

from .instance import Instance


class Action(Enum):
    """What a launch has to do to the device structure this call."""

    NONE = "none"
    REFIT = "refit"
    REBUILD = "rebuild"


class SceneState:
    """The scene facts one ``(backend, device)`` structure was last built from."""

    __slots__ = ("structure", "geometries", "transforms", "built")

    def __init__(self) -> None:
        self.structure: Tuple[object, ...] = ()
        self.geometries: Tuple[Tuple[object, ...], ...] = ()
        self.transforms: Tuple[int, ...] = ()
        self.built = False

    @staticmethod
    def snapshot(instances: Sequence[Instance]) -> "SceneState":
        """The facts a build depends on, read without touching a device."""
        state = SceneState()
        state.structure = tuple(id(instance.geometry) for instance in instances)
        seen: dict = {}
        geometries: List[Tuple[object, ...]] = []
        for instance in instances:
            geometry = instance.geometry
            key = id(geometry)
            if key in seen:
                continue
            seen[key] = len(geometries)
            geometries.append(geometry._revision())
        state.geometries = tuple(geometries)
        state.transforms = tuple(instance.transform_version for instance in instances)
        state.built = True
        return state

    def classify(self, current: "SceneState") -> Action:
        """Compare what was built against what the scene holds now."""
        if not self.built:
            return Action.REBUILD
        if self.structure != current.structure:
            return Action.REBUILD
        if self.geometries != current.geometries:
            return Action.REBUILD
        if self.transforms != current.transforms:
            return Action.REFIT
        return Action.NONE

    def adopt(self, current: "SceneState") -> None:
        """Record that the device structure now reflects ``current``."""
        self.structure = current.structure
        self.geometries = current.geometries
        self.transforms = current.transforms
        self.built = True


__all__ = ["Action", "SceneState"]
