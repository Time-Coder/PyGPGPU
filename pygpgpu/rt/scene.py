"""``rt.Scene``: the value a kernel's ``trace(scene, ...)`` traverses.

A scene is a list of :class:`Instance` -- geometry, world transform, id, mask -- and
nothing else. It is a *host* object: it builds a per-``(backend, device)`` accelerated
structure lazily at the first launch that uses it (the ownership model ``Image`` follows),
and it carries no device handles until then.

There is no ``build()`` and no ``update()``. A launch reconciles the scene against what was
built last time (:mod:`pygpgpu.rt.reconcile`) and drives the result: a changed geometry
rebuilds, a moved transform refits, nothing rebuilds nothing. Editing in place -- writing
an adopted ``pygpgpu.numpy`` vertex buffer, or assigning ``instance.transform`` -- is the
whole update API. Changing the *set* of instances is not an in-place edit: construct a new
``Scene`` around the new list, which is cheap and stays host-only until its first launch.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterator, List, Optional, Sequence

from .instance import Instance
from .prim import clear_prim_dirty
from .reconcile import Action, SceneState

if TYPE_CHECKING:
    from .hit import Hit


class Scene:
    """A list of instances a kernel can traverse."""

    def __init__(self, instances: Optional[Sequence[Instance]] = None) -> None:
        entries: List[Instance] = []
        for index, instance in enumerate(instances or ()):
            if not isinstance(instance, Instance):
                raise TypeError(
                    f"Scene() takes rt.Instance entries, got a "
                    f"{type(instance).__name__} at position {index}")
            entries.append(instance)
        self._instances: List[Instance] = entries
        # One reconciliation state per (backend, device): the same scene on a second
        # device builds a second structure the first time that device launches.
        self._states: Dict[object, SceneState] = {}
        # The device-side structure per (backend, device), created by whoever builds it.
        self._bindings: Dict[object, object] = {}
        # Custom primitive host packing per (backend, device), rebuilt/refitted with the
        # structure and reused between launches whose scene facts did not change.
        self._prim_packs: Dict[object, object] = {}

    # -- contents --

    @property
    def instances(self) -> List[Instance]:
        """The instances, in the order the builder sees them (ids default to position)."""
        return list(self._instances)

    def __len__(self) -> int:
        return len(self._instances)

    def __iter__(self) -> Iterator[Instance]:
        return iter(self._instances)

    @property
    def empty(self) -> bool:
        return not self._instances

    def instance_ids(self) -> List[int]:
        """Every instance's resolved id, in order."""
        return [instance.resolved_id(index)
                for index, instance in enumerate(self._instances)]

    def trace(self, origin: object, direction: Optional[object] = None,
              tmin: Optional[float] = None, tmax: Optional[float] = None) -> "Hit":
        """Host-side shorthand for ``trace(self, origin, direction, tmin, tmax)``.

        Inside a ``@kernel`` body the same spelling is lowered to the device builtin; on
        the ``python`` backend (or ordinary Python) it walks the scene through the oracle.
        ``scene.trace(ray)`` accepts an :class:`rt.Ray` instead of origin/direction.
        """
        from . import oracle  # noqa: PLC0415 (import cycle)

        return oracle.trace(self, origin, direction, tmin, tmax)

    def trace_any(self, origin: object, direction: Optional[object] = None,
                  tmin: Optional[float] = None, tmax: Optional[float] = None) -> bool:
        """Host-side shorthand for ``trace_any(self, origin, direction, tmin, tmax)``."""
        from . import oracle  # noqa: PLC0415 (import cycle)

        return oracle.trace_any(self, origin, direction, tmin, tmax)

    # -- reconciliation --

    @staticmethod
    def _key(backend: str, device: object) -> tuple:
        """The key one device's state is stored under.

        The device is normalized to something hashable and stable: an OpenCL device's ``id``
        is a ``c_void_p``, which cannot be a dict key, and two objects standing for one
        device have to name the same entry. The name is what identifies a device across
        those objects, and the backend keeps two devices of the same model apart.
        """
        name = getattr(device, "name", None)
        if isinstance(name, str) and name:
            return (backend, type(device).__name__, name)
        inner = getattr(device, "device", device)
        identifier = getattr(inner, "id", None)
        value = getattr(identifier, "value", identifier)
        try:
            hash(value)
        except TypeError:
            value = repr(value)
        return (backend, type(device).__name__, value)

    def reconcile(self, backend: str, device: object) -> Action:
        """What a launch on this device has to do, and record that it has to do it.

        The state is created on first use, so the first launch on a device answers
        ``REBUILD``: the first launch *is* the build. The caller performs the work and
        then calls :meth:`reconciled` with the same key.
        """
        key = self._key(backend, device)
        state = self._states.get(key)
        if state is None:
            return Action.REBUILD
        return state.classify(SceneState.snapshot(self._instances))

    def reconciled(self, backend: str, device: object) -> None:
        """Record that the device structure now reflects the scene's current facts.

        The snapshot is taken before clearing the primitives' ``dirty`` flags: the
        epoch the rebuild consumed is recorded per cached state, so another scene or
        device that still holds an older epoch keeps its pending rebuild.
        """
        key = self._key(backend, device)
        self._states[key] = SceneState.snapshot(self._instances)
        for instance in self._instances:
            for prim in instance.geometry_prims() or ():
                clear_prim_dirty(prim)

    def prim_pack(self, backend: str, device: object,
                  type_map: Optional[Dict[str, str]] = None) -> object:
        """The cached custom-primitive packing for this device and type map, if any."""
        from .prim_pack import type_map_key

        return self._prim_packs.get((self._key(backend, device),
                                     type_map_key(type_map)))

    def set_prim_pack(self, backend: str, device: object, pack: object,
                      type_map: Optional[Dict[str, str]] = None) -> None:
        from .prim_pack import type_map_key

        key = type_map_key(type_map)
        if not key:
            key = str(getattr(pack, "type_map_key", "") or "")
        self._prim_packs[(self._key(backend, device), key)] = pack

    def binding(self, backend: str, device: object,
                type_map: Optional[Dict[str, str]] = None) -> object:
        from .prim_pack import type_map_key

        return self._bindings.get((self._key(backend, device),
                                   type_map_key(type_map)))

    def set_binding(self, backend: str, device: object, handle: object,
                    type_map: Optional[Dict[str, str]] = None) -> None:
        """Attach the built device structure, so the kernel binding can find it."""
        from .prim_pack import type_map_key

        self._bindings[(self._key(backend, device), type_map_key(type_map))] = handle

    def __repr__(self) -> str:
        return f"Scene({len(self._instances)} instances)"


__all__ = ["Scene", "Action", "SceneState"]
