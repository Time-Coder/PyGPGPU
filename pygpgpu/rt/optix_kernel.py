"""Host side of a ``@kernel`` trace body lowered to an OptiX raygen program.

The compiled entry carries the generated raygen source (its Params struct, the translated
body and the closest-hit/miss programs). This module owns the launch: it compiles the
program to OptiX IR once per source, builds/caches the pipeline and acceleration structures
per scene revision, packs the kernel's launch arguments into the ``Params`` block, runs
``optixLaunch`` and copies the written buffers home.

A launch whose arguments the raygen cannot bind -- an ``np.void`` pointer, an empty scene,
an unsupported field -- is rejected by :func:`supports_launch_reason` so the ordinary CUDA
kernel runs as the fallback, with its reason recorded in ``launch_meta['optix_reason']``.
"""
from __future__ import annotations

import hashlib
import threading
from typing import Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
from typing_extensions import Protocol

from . import optix_codegen, optix_ir_cache
from .optix_codegen import DEFAULT_ARCH
from .optix_bind import (
    bind_pointer,
    scene_field_groups,
    schema_from_meta,
    set_scalar,
    support_reason,
)
from .optix_kernel_params import _Schema, _Unsupported, can_lower
from .optix_memory import _Allocations, _alloc, _free, _upload
from .optix_tracer import OptixTracer
from .prim_manifest import ScenePrimPack
from .reconcile import SceneState
from .scene import Scene


class _DeviceContext(Protocol):
    id: object

    def make_current(self) -> None: ...


class _DeviceLike(Protocol):
    default_context: _DeviceContext


class _OptixPlan(Protocol):
    launch_meta: Dict[str, object]
    launch_args: List[object]
    scene_arguments: object
    device_obj: _DeviceLike
    flat_items: int


def program_source(header_lines: Sequence[str], helper_pieces: Sequence[str],
                   declarations: Sequence[str], kernel_body: str,
                   scene_count: int = 1,
                   prim_scenes: Sequence[int] = (),
                   prim_programs: Sequence[str] = ()) -> str:
    """The complete OptiX program source for one compiled kernel entry."""
    return optix_codegen.traced_program_source(
        header_lines, helper_pieces, declarations, kernel_body,
        scene_count=scene_count, prim_scenes=prim_scenes,
        prim_programs=prim_programs)


class _Entry:
    """One compiled program's pipeline for one scene revision on one device.

    ``adopted`` holds the device-resident vertex buffers the acceleration structures
    were built on: a reference is what keeps that memory alive for the pipeline's life,
    because the arrays that own it may replace or release their bindings at any time.
    """

    __slots__ = ("tracer", "instances", "adopted")

    def __init__(self, tracer: OptixTracer, instances: List[int],
                 adopted: Optional[List[object]] = None) -> None:
        self.tracer = tracer
        self.instances = instances
        self.adopted: List[object] = list(adopted or ())

    def release(self) -> None:
        self.tracer.release()
        for address in self.instances:
            _free(address)
        self.instances = []
        self.adopted = []


_ENTRIES: Dict[Tuple[object, ...], _Entry] = {}
_ENTRY_LOCK = threading.RLock()
# Shared with OptixTracer and keyed by the full compilation key (source, arch,
# includes, SDK headers and toolchain), persisted under __optixcache__.
_IR_CACHE: Dict[str, bytes] = optix_ir_cache.MEMORY_CACHE


def _ir_for(source: str, source_dir: str, arch: str = DEFAULT_ARCH,
            include_dir: Optional[str] = None,
            cache_dir: Optional[str] = None) -> bytes:
    """Verified OptiX IR from memory, ``__optixcache__`` or one ``nvcc --optix-ir`` run."""
    return optix_ir_cache.cached_optix_ir(
        source, include_dirs=[source_dir] if source_dir else None,
        include_dir=include_dir, arch=arch, cache_dir=cache_dir,
        memory_cache=_IR_CACHE)


def _context_handle(device_obj: _DeviceLike) -> int:
    context = device_obj.default_context
    context.make_current()
    raw = getattr(context.id, "value", context.id)
    return int(raw) if isinstance(raw, int) else 0


def _release_stale(digest: str, context_handle: int, versions: tuple) -> None:
    stale = [key for key in _ENTRIES
             if key[0] == digest and key[2] == context_handle and key[1] != versions]
    for key in stale:
        entry = _ENTRIES.pop(key)
        entry.release()


def _scene_version(scene: Scene) -> tuple:
    """What the cached OptiX pipeline for one scene depends on."""
    state = SceneState.snapshot(scene.instances)
    return (id(scene), state.structure, state.geometries, state.transforms)


def _scenes_of(scene_arguments: object) -> List[Tuple[str, Scene]]:
    if not isinstance(scene_arguments, list):
        return []
    scenes: List[Tuple[str, Scene]] = []
    for entry in scene_arguments:
        if not (isinstance(entry, tuple) and len(entry) == 2):
            return []
        name, scene = entry
        if not isinstance(name, str) or not isinstance(scene, Scene):
            return []
        scenes.append((name, scene))
    return scenes


def _prim_class_counts(meta: Dict[str, object], scene_count: int) -> List[int]:
    raw = meta.get("optix_prim_scene_classes")
    if not isinstance(raw, list):
        return [0] * scene_count
    counts: List[int] = []
    for index in range(scene_count):
        value = raw[index] if index < len(raw) else 0
        counts.append(int(value) if isinstance(value, int) else 0)
    return counts


def _custom_scenes(scenes: List[Tuple[str, Scene]], class_counts: List[int],
                   device_obj: _DeviceLike,
                   type_map: Optional[Dict[str, str]] = None
                   ) -> List[Optional[Tuple[np.ndarray, np.ndarray, int]]]:
    """Per-scene ``(bounds, class_ids, class_count)`` tuples from the launch packs."""
    result: List[Optional[Tuple[np.ndarray, np.ndarray, int]]] = []
    for index, (_name, scene) in enumerate(scenes):
        classes = class_counts[index] if index < len(class_counts) else 0
        if classes <= 0:
            result.append(None)
            continue
        pack = scene.prim_pack("cuda", device_obj, type_map)
        if not isinstance(pack, ScenePrimPack) or pack.manifest is None:
            result.append(None)
            continue
        result.append((pack.bounds, pack.class_ids, classes))
    return result


def _entry_for(source: str, source_dir: str, schema: _Schema,
               scenes: List[Tuple[str, Scene]], device_obj: _DeviceLike,
               callables: List[str],
               prim_classes: Optional[List[int]] = None,
               type_map: Optional[Dict[str, str]] = None) -> _Entry:
    context_handle = _context_handle(device_obj)
    versions = tuple(_scene_version(scene) for _name, scene in scenes)
    digest = hashlib.md5(source.encode("utf-8")).hexdigest()
    class_counts = prim_classes or [0] * len(scenes)
    custom_scenes = _custom_scenes(scenes, class_counts, device_obj, type_map)
    custom_sig = tuple(
        None if entry is None else int(entry[2])
        for entry in custom_scenes)
    from .prim_pack import type_map_key
    map_key = type_map_key(type_map)
    key = (digest, versions, context_handle, tuple(callables), custom_sig, map_key)
    with _ENTRY_LOCK:
        entry = _ENTRIES.get(key)
        if entry is not None:
            return entry
        _release_stale(digest, context_handle, versions)
        ir = _ir_for(source, source_dir)
        from ..kernel.decorator.rt_scene import as_host_array, flattened_arrays
        from .device_geometry import scene_device_geometry

        scene_triangles: List[np.ndarray] = []
        instance_tables: List[np.ndarray] = []
        adopted: List[object] = []
        adopted_addresses: List[int] = []
        for _name, scene in scenes:
            vertices, _indices, instances, count = flattened_arrays(scene)
            # A vertex buffer already resident on this device is the build input itself:
            # the structure is built on it and its host bytes are never pulled back. The
            # OptiX build indexes a triangle soup, so an indexed geometry (whose rows
            # name N vertices, not 3T) still uploads the gathered world-space triangles.
            resident = scene_device_geometry(scene, "cuda", device_obj)
            address = 0
            if resident is not None and resident.indices is None and int(count) > 0:
                address = resident.address
                adopted.append(resident.buffer)
                # The native build never reads an adopted scene's slice of the host
                # array; a zero block of the right size keeps the concatenation's
                # per-scene offsets intact without a single byte of the array's.
                vertices = np.zeros((int(count) * 3, 3), dtype=np.float32)
            elif int(count) == 0:
                # OptiX needs a non-empty triangle GAS even when the scene's geometry is
                # entirely custom primitives (traversed by the generated prim helper). A
                # degenerate triangle has zero area and never intersects a ray.
                vertices = np.zeros((3, 3), dtype=np.float32)
            else:
                vertices = as_host_array(vertices)
            adopted_addresses.append(address)
            scene_triangles.append(vertices)
            instance_tables.append(np.ascontiguousarray(instances, dtype=np.uint32))
        tracer = OptixTracer(
            source, None, launch_params_size=schema.size,
            device_context=context_handle, ir=ir,
            include_dirs=[source_dir] if source_dir else None,
            scene_triangles=scene_triangles, callable_entries=callables,
            custom_scenes=custom_scenes, adopted_vertices=adopted_addresses)
        instance_addresses: List[int] = []
        try:
            for table in instance_tables:
                address = _alloc(int(table.nbytes))
                instance_addresses.append(address)
                _upload(address, table)
        except BaseException:
            tracer.release()
            for address in instance_addresses:
                _free(address)
            raise
        entry = _Entry(tracer, instance_addresses, adopted)
        _ENTRIES[key] = entry
        return entry


def supports_launch_reason(plan: _OptixPlan, phase_index: int = 0,
                           launch_args: Optional[Sequence[object]] = None) -> Tuple[bool, str]:
    """Whether this call's values can be packed for the compiled OptiX raygen."""
    meta = plan.launch_meta
    if not isinstance(meta, dict):
        return False, ""
    values: Sequence[object] = plan.launch_args if launch_args is None else launch_args
    return support_reason(meta, list(values), plan.scene_arguments, phase_index)


def supports_launch(plan: _OptixPlan, phase_index: int = 0) -> bool:
    """Whether this call's values can be packed for the compiled OptiX raygen."""
    return supports_launch_reason(plan, phase_index)[0]


def _schema_for_plan(meta: Dict[str, object], phase_index: int = 0) -> _Schema:
    schema, error = schema_from_meta(meta, phase_index)
    if schema is None:
        raise _Unsupported(error or "the compiled entry has no OptiX Params schema")
    return schema


def _field_map(scene_names: List[str]) -> "tuple[set, dict]":
    zero_fields: set = set()
    instance_fields: Dict[str, int] = {}
    for index, scene_name in enumerate(scene_names):
        vertices, indices, instances, _count = scene_field_groups(scene_name)
        zero_fields.add(vertices)
        zero_fields.add(indices)
        instance_fields[instances] = index
    return zero_fields, instance_fields


def launch(plan: _OptixPlan, phase_index: int = 0,
           launch_args: Optional[Sequence[object]] = None) -> None:
    """Run one trace kernel (or one pass of it) as an ``optixLaunch``."""
    meta = plan.launch_meta
    source = meta.get("optix_source")
    phase_sources = meta.get("optix_phase_sources")
    if isinstance(phase_sources, list) and phase_sources:
        if phase_index >= len(phase_sources) or not isinstance(
                phase_sources[phase_index], str):
            raise RuntimeError(
                f"the compiled entry has no OptiX program source for phase {phase_index}")
        source = phase_sources[phase_index]
    if not isinstance(source, str):
        raise RuntimeError("the compiled entry has no OptiX program source")
    schema = _schema_for_plan(meta, phase_index)
    args = list(plan.launch_args if launch_args is None else launch_args)
    scenes = _scenes_of(plan.scene_arguments)
    if not scenes:
        raise RuntimeError("the compiled entry has no OptiX scene argument")
    scene_names = [name for name, _scene in scenes]
    phase_flags = meta.get("optix_phase_pointer_flags")
    raw_flags: object = meta.get("optix_pointer_flags") or {}
    if isinstance(phase_flags, list) and phase_index < len(phase_flags):
        raw_flags = phase_flags[phase_index]
    pointer_flags = cast(Dict[str, Tuple[bool, bool]], raw_flags)
    source_dir = str(meta.get("optix_source_dir") or "")
    raw_callables = meta.get("optix_callables")
    callables: List[str] = ([item for item in raw_callables if isinstance(item, str)]
                            if isinstance(raw_callables, list) else [])
    prim_classes = _prim_class_counts(meta, len(scenes))
    raw_type_map: object = getattr(plan, "rt_prim_type_map", None)
    type_map = (cast(Dict[str, str], raw_type_map)
                if isinstance(raw_type_map, dict) else None)
    entry = _entry_for(source, source_dir, schema, scenes, plan.device_obj, callables,
                       prim_classes, type_map)
    params = schema.structure()
    for index in range(len(scenes)):
        setattr(params, optix_codegen.scene_handle_field(index),
                entry.tracer.traversable_at(index))
        setattr(params, optix_codegen.scene_triangles_field(index),
                entry.tracer.vertices_at(index))
    if any(value > 0 for value in prim_classes):
        for index in range(len(scenes)):
            setattr(params, optix_codegen.scene_custom_handle_field(index),
                    entry.tracer.custom_traversable_at(index))
    zero_fields, instance_fields = _field_map(scene_names)
    allocations = _Allocations()
    try:
        for field, value in zip(schema.fields, args):
            if field.name in zero_fields:
                setattr(params, field.name, 0)
                continue
            if field.name in instance_fields:
                setattr(params, field.name, entry.instances[instance_fields[field.name]])
                continue
            if field.pointer:
                bind_pointer(params, field, value, pointer_flags, allocations)
            else:
                set_scalar(params, field, value)
        width = max(int(plan.flat_items), 1)
        entry.tracer.launch(bytes(params), width=width)
        allocations.download_all()
    finally:
        allocations.free_all()


__all__ = ["can_lower", "launch", "program_source", "supports_launch",
           "supports_launch_reason"]
