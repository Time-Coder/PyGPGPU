"""A scene argument at launch time: the four arrays one launch passes in its place.

A kernel never receives the ``rt.Scene`` object. The launch flattens it into exactly what the
traversal helper reads:

``vertices``   ``float32 (3T, 3)`` -- every instance's triangles, in world space
``indices``    ``uint32 (T, 3)``  -- row *i* names vertex rows ``3i``, ``3i+1``, ``3i+2``
``instances``  ``uint32 (T,)``    -- the instance id each triangle belongs to
``count``      the triangle count

World space at flatten time is what makes the device traversal a plain Moller-Trumbore loop:
the instance transform is applied once per launch on the host, never per ray on the device.
A winding-reversing transform (a mirror -- negative determinant) swaps the last two corners
of each triangle, exactly as the oracle does, so the face's own normal keeps its meaning.

The four arrays take the scene's POSITION in the argument list, because everything
downstream (``plan.full``, ``prefix_names``, ``shape_sources``, ``work_size_dims``) addresses
arguments by position.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ...rt.instance import IDENTITY
from ...rt.reconcile import Action
from ...rt.scene import Scene
from ..device_builtins.rt import (
    scene_functable_parameter_name,
    scene_handle_parameter_name,
    scene_parameter_names,
    scene_prim_desc_parameter_name,
)


def _host_bytes(array: object) -> np.ndarray:
    """A host view of an adopted array whose newest bytes may sit on a device."""
    ensure = getattr(array, "_ensure_host_bytes", None)
    if ensure is not None:
        ensure()
    return np.asarray(array)


def as_host_array(array: object) -> np.ndarray:
    """A plain, current host array for a flattened value.

    ``flattened_arrays`` may answer the geometry's own device-resident object; a
    consumer that reads bytes on the host (an API taking a host pointer) goes through
    here, so it never reads a stale host copy of content a device holds newer.
    """
    return _host_bytes(array)


def _is_identity(matrix: np.ndarray) -> bool:
    """Whether an instance transform leaves every vertex byte where the buffer holds it.

    The comparison is exact: the world-space product below re-rounds every coordinate
    unless the matrix is the identity, and only the identity reproduces the caller's
    buffer bit for bit -- which is what lets an adopted buffer stand in for it.
    """
    return bool(np.array_equal(matrix, IDENTITY))


def _world_triangles(instance: object) -> np.ndarray:
    """One triangle instance's vertices in world space, as a ``(3T, 3)`` block.

    An identity transform answers the geometry's OWN vertex object when it is already a
    contiguous float32 soup: the world-space triangles are those bytes, so nothing is
    computed, copied or pulled to the host. The object may be an adopted
    ``pygpgpu.numpy`` array whose newest bytes sit on a device -- which is the point: a
    consumer that binds it on that device reuses the resident copy, and one that needs
    host bytes asks the array for them (``_host_bytes``).
    """
    geometry: object = instance.geometry
    vertices: object = geometry.vertices
    matrix = np.asarray(instance.transform, dtype=np.float32)
    if _is_identity(matrix) and geometry.indices is None \
            and isinstance(vertices, np.ndarray) \
            and vertices.dtype == np.float32 and bool(vertices.flags["C_CONTIGUOUS"]):
        return vertices
    values = np.asarray(_host_bytes(vertices), dtype=np.float32)
    indices = geometry.indices
    if indices is not None:
        order = np.asarray(_host_bytes(indices), dtype=np.int64)
        local = values[order].reshape(-1, 3, 3)
    else:
        local = values.reshape(-1, 3, 3)
    world = local @ matrix[:3, :3].T + matrix[:3, 3]
    if np.linalg.det(matrix[:3, :3].astype(np.float64)) < 0.0:
        world = world[:, ::-1, :]
    return world.astype(np.float32).reshape(-1, 3)


def flattened_arrays(scene: Scene) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """``(vertices, indices, instances, count)`` for one launch.

    ``vertices`` is the world-space triangle soup. For a scene with one identity triangle
    instance it is the geometry's own vertex object -- an adopted ``pygpgpu.numpy``
    array stays one, so a consumer on the device holds its bytes can bind it without a
    copy (see :mod:`pygpgpu.rt.device_geometry`). Every other scene answers a fresh
    contiguous float32 array.
    """
    worlds: List[np.ndarray] = []
    instance_ids: List[np.ndarray] = []
    for position, instance in enumerate(scene):
        if instance.geometry_prims() is not None:
            continue
        world = _world_triangles(instance)
        worlds.append(world)
        instance_ids.append(np.full(world.shape[0] // 3, instance.resolved_id(position),
                                    dtype=np.uint32))
    if not worlds:
        return (np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32),
                np.zeros(0, dtype=np.uint32), 0)
    if len(worlds) == 1:
        # One instance: its own block is the answer (already ``(3T, 3)``).
        triangles = worlds[0]
    else:
        triangles = np.concatenate(worlds, axis=0)
    count = int(triangles.shape[0] // 3)
    indices_out = np.arange(count * 3, dtype=np.uint32).reshape(count, 3)
    return (triangles, indices_out, np.concatenate(instance_ids), count)


def _prim_pack_for(scene: Scene, backend: str, device: object, action: Action,
                   type_map=None) -> object:
    from ...rt import prim_pack

    previous = scene.prim_pack(backend, device, type_map)
    if not isinstance(previous, prim_pack.ScenePrimPack):
        previous = None
    pack = prim_pack.build_prim_pack(scene, backend, action, previous, type_map)
    scene.set_prim_pack(backend, device, pack, type_map)
    return pack


def commit_scene_states(pending: object) -> None:
    """Adopt the reconciled scene state and clear dirty flags after a successful launch.

    ``pending`` is the per-call list the flatten step recorded (scene, backend,
    device) entries in.  Calling it only after the launch succeeded is what makes a
    translation, compile or device-build failure keep a primitive's ``dirty`` flag.
    """
    if not isinstance(pending, list) or not pending:
        return
    entries = list(pending)
    pending.clear()
    for scene, backend, device in entries:
        scene.reconciled(backend, device)


def scene_action(scene: Scene, backend: str, device: object) -> Action:
    """What this launch needs for ``scene`` on that device, recording that it is done."""
    action = scene.reconcile(backend, device)
    if action is not Action.NONE:
        scene.reconciled(backend, device)
    return action


def parameter_names(func: object, self_param: str = "") -> List[str]:
    """The names of the parameters ``func`` takes, receiver excluded when present."""
    code = func.__code__
    names: List[str] = list(code.co_varnames[:code.co_argcount])
    if self_param and names and names[0] == self_param:
        names = names[1:]
    return names


def flatten_scene_value(value: Scene, name: str, backend: str, device: object,
                        manifest_sink: object = None,
                        type_map=None,
                        pending_sink: object = None):
    """Flatten one ``rt.Scene`` under ``name`` and return ``(values, names)``."""
    from ...rt import prim_pack

    flattened: List[object] = []
    flattened_names: List[str] = []
    action = value.reconcile(backend, device)
    if action is not Action.NONE and isinstance(pending_sink, list):
        pending_sink.append((value, backend, device))
    has_prims = prim_pack.scene_has_prims(value)
    pack = _prim_pack_for(value, backend, device, action, type_map) if has_prims else None
    if backend in ("hip", "metal"):
        if backend == "hip":
            from ...rt import hiprt_scene as scene_backend
            handle = scene_backend.scene_handle(
                value, action, backend, device,
                type_map=type_map if pack is not None else None)
        else:
            from ...rt import metal_scene as scene_backend
            handle = scene_backend.scene_handle(value, action, backend, device)
        vertices, indices, instances, count = flattened_arrays(value)
        if count == 0:
            vertices = np.zeros((1, 3), dtype=np.float32)
            indices = np.zeros((1, 3), dtype=np.uint32)
            instances = np.zeros(1, dtype=np.uint32)
        flattened.extend((vertices, indices, instances, count))
        flattened_names.extend(scene_parameter_names(name))
        flattened.append(np.uint64(handle))
        flattened_names.append(scene_handle_parameter_name(name))
    else:
        vertices, indices, instances, count = flattened_arrays(value)
        if count == 0:
            vertices = np.zeros((1, 3), dtype=np.float32)
            indices = np.zeros((1, 3), dtype=np.uint32)
            instances = np.zeros(1, dtype=np.uint32)
        flattened.extend((vertices, indices, instances, count))
        flattened_names.extend(scene_parameter_names(name))
    if pack is not None:
        manifest = prim_pack.with_scene_manifest(pack, name)
        if isinstance(manifest_sink, dict):
            manifest_sink[name] = manifest
        for param_name, param_value in prim_pack.pack_to_values(pack, name):
            flattened.append(param_value)
            flattened_names.append(param_name)
        if backend == "hip" and getattr(manifest, "classes", None):
            from ...rt import hiprt_scene as scene_backend
            binding = scene_backend.scene_binding(
                value, backend, device, type_map=type_map)
            table = int(binding.func_table) if binding is not None else 0
            desc = int(binding.prim_desc) if binding is not None else 0
            flattened.append(np.uint64(table))
            flattened_names.append(scene_functable_parameter_name(name))
            flattened.append(np.uint64(desc))
            flattened_names.append(scene_prim_desc_parameter_name(name))
    return flattened, flattened_names


def flatten_scene_arguments(func: object, self_param: str, args: List[object],
                            backend: str, device: object,
                            manifest_sink: object = None,
                            type_map=None,
                            pending_sink: object = None):
    """Replace every scene argument by its four arrays, and answer the names too.

    Answers ``(values, names)``. ``names`` has one entry per value, in the same order, and
    the translator MUST use it: it pairs names with ``param_types`` by position, so a
    scene that became four values without four names shifted every later parameter onto the
    wrong type (``o`` answering ``uint`` because the scene's index buffer took its place).

    A scene carrying custom ``rt.Prim`` geometry appends its packed primitive arrays and
    per-class data parameters after the triangle arrays (and after the HIP/Metal handle);
    its compile manifest is recorded in ``manifest_sink[name]`` when a sink is supplied.
    A scene whose reconciliation state changed is recorded in ``pending_sink``; callers
    commit those states through :func:`commit_scene_states` only after the launch
    succeeds, so a failed translation or device build never clears a primitive's dirty
    flag early.
    """
    names = parameter_names(func, self_param)
    flattened: List[object] = []
    flattened_names: List[str] = []
    for position, value in enumerate(args):
        name = names[position] if position < len(names) else f"arg{position}"
        if not isinstance(value, Scene):
            flattened.append(value)
            flattened_names.append(name)
            continue
        scene_values, scene_names = flatten_scene_value(
            value, name, backend, device, manifest_sink=manifest_sink,
            type_map=type_map, pending_sink=pending_sink)
        flattened.extend(scene_values)
        flattened_names.extend(scene_names)
    return flattened, flattened_names


__all__ = ["as_host_array", "commit_scene_states", "flatten_scene_arguments",
           "flatten_scene_value",
           "flattened_arrays", "parameter_names", "scene_action"]
