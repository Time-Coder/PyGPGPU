"""``rt.trace_optix``: trace rays through a scene on the RT cores.

This is the OptiX entry point that does not need a ``@kernel`` body. It builds the raygen
program, the pipeline and the scene's acceleration structure, launches, and answers the hits
as records -- which is what a renderer's inner loop needs, and what the RT cores are for.

The element-wise counterpart, ``rt.trace_linear``, walks the same scene with the interpreter's
Möller-Trumbore test; it is the reference these answers are checked against, and it works
without an OptiX install.

    hits = rt.trace_optix(scene, origins, directions, tmin=1e-3)

``origins`` and ``directions`` are ``(N, 3)`` float32 arrays and the answer is an ``(N,)``
record array with the fields ``rt.Hit`` answers.
"""
from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Optional

import numpy as np

from .hit import Hit, hit_dtype

if TYPE_CHECKING:
    from .optix_tracer import OptixTracer
    from .scene import Scene

#: The raygen program: one work item per ray, the hit fields written to four output buffers.
_PROGRAM = """
#include <optix.h>

struct Params
{
    OptixTraversableHandle handle;
    const float* origins;
    const float* directions;
    float* distances;
    unsigned int* primitives;
    unsigned int* instances;
};

__constant__ Params params;

extern "C" __global__ void __raygen__main()
{
    const unsigned int index = optixGetLaunchIndex().x;
    const float3 origin = make_float3(params.origins[index * 3 + 0],
                                      params.origins[index * 3 + 1],
                                      params.origins[index * 3 + 2]);
    const float3 direction = make_float3(params.directions[index * 3 + 0],
                                         params.directions[index * 3 + 1],
                                         params.directions[index * 3 + 2]);
    unsigned int distance = __float_as_uint(1e30f);
    unsigned int primitive = 0xFFFFFFFFu;
    unsigned int instance = 0xFFFFFFFFu;
    unsigned int hit_flag = 0u;
    optixTrace(params.handle, origin, direction, 1e-3f, 1e30f, 0.0f,
               OptixVisibilityMask(0xFF), OPTIX_RAY_FLAG_NONE, 0, 1, 0,
               distance, primitive, instance, hit_flag);
    params.distances[index] = hit_flag ? __uint_as_float(distance) : 1e30f;
    params.primitives[index] = hit_flag ? primitive : 0xFFFFFFFFu;
    params.instances[index] = 0xFFFFFFFFu;
}

extern "C" __global__ void __closesthit__main()
{
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(optixGetPrimitiveIndex());
    // `optixGetInstanceId` reports an instance accel structure's id, which a single-GAS scene
    // (this backend's shape) does not have -- it answers 0xFFFFFFFF. The triangle's own
    // instance is recovered from the primitive index instead, on the host.
    optixSetPayload_3(1u);
}

extern "C" __global__ void __miss__main()
{
    optixSetPayload_3(0u);
}
"""

#: The launch parameter block: the traversable handle (8 bytes, 8-aligned) followed by five
#: device pointers. OptiX compares this against the structure the program declares and
#: refuses the module when they differ, so it is computed rather than written down.
_PARAM_SIZE = 8 + 5 * 8


def available() -> "tuple[bool, str]":
    """Whether the RT cores can be used here, and the reason when they cannot."""
    from . import optix_native, optix_probe

    if not optix_probe.sdk_include_dirs():
        return False, "no OptiX SDK headers (set OPTIX_PATH to the SDK root)"
    report = optix_probe.probe()
    if not report["usable"]:
        return False, f"the OptiX runtime answered {report.get('result_name')}"
    return optix_native.is_buildable()


def _device_context() -> int:
    from ..cuda.oop.devices import Devices

    context = Devices[0].default_context
    context.make_current()
    handle = getattr(context.id, "value", context.id)
    return int(handle)


#: The pipelines built so far, keyed by the scene's identity and its reconciliation epoch.
#: Building one costs the BVH plus a module compile, which is seconds on a large scene, so a
#: second call on an unchanged scene has to reuse it -- that reuse is what makes
#: `trace_optix` usable inside a render loop.
_PIPELINES: "dict[tuple, OptixTracer]" = {}


def _scene_version(scene: "Scene") -> tuple:
    """What the pipeline depends on: the scene identity and every geometry's revision."""
    from .reconcile import SceneState

    state = SceneState.snapshot(scene.instances)
    return (id(scene), state.structure, state.geometries, state.transforms)

def _pipeline_for(scene: "Scene") -> "OptixTracer":
    """The ``OptixTracer`` for ``scene``, built once and reused while the scene is unchanged.

    The key is a snapshot of the scene's own reconciliation facts: a moved instance or a
    rewritten buffer changes it, so the next call rebuilds against the new geometry.
    """
    from .optix_tracer import OptixTracer

    key = _scene_version(scene)
    cached = _PIPELINES.get(key)
    if cached is not None:
        return cached
    # A scene that changed under a previous key leaves its tracer behind; releasing it here
    # keeps one scene from holding two BVHs.
    for stale in [name for name in _PIPELINES if name[0] == id(scene)]:
        _PIPELINES.pop(stale).release()
    tracer = OptixTracer(_PROGRAM, scene_triangles(scene), launch_params_size=_PARAM_SIZE,
                         device_context=_device_context())
    _PIPELINES[key] = tracer
    return tracer

#: The per-scene device buffers a repeated call reuses. Each entry is ``(address, size)``,
#: so a batch larger than the last one replaces the buffer and a smaller one reuses it.
_BUFFERS: "dict[int, dict[str, tuple[int, int]]]" = {}


def _buffers_for(scene_id: int, rays: int) -> "dict[str, int]":
    """The five device buffers one scene's calls reuse, grown to ``rays`` when needed."""
    entry = _BUFFERS.setdefault(scene_id, {})
    wanted = {"origins": rays * 12, "directions": rays * 12, "distances": rays * 4,
              "primitives": rays * 4, "instances": rays * 4}
    addresses: "dict[str, int]" = {}
    for name, nbytes in wanted.items():
        current, size = entry.get(name, (0, 0))
        if current == 0 or size < nbytes:
            if current:
                _free(current)
            current, size = _alloc(max(nbytes, 4)), nbytes
            entry[name] = (current, size)
        addresses[name] = current
    return addresses


def forget(scene: "Scene") -> None:
    """Drop the cached pipeline and buffers for ``scene``."""
    for stale in [name for name in _PIPELINES if name[0] == id(scene)]:
        _PIPELINES.pop(stale).release()
    for address, _size in _BUFFERS.pop(id(scene), {}).values():
        _free(address)


def _cuda() -> object:
    """The CUDA driver singleton, whose entry points are bound at first use.

    It is typed ``object`` on purpose: the driver table is built by a metaclass from a
    signature table, so the entry points do not exist as attributes until the module imports
    them. The three calls this file makes are checked by running, which the tests do.
    """
    from ..cuda.driver import CUDA

    return CUDA


def _alloc(nbytes: int) -> int:
    slot = ctypes.c_uint64(0)
    _cuda().cuMemAlloc_v2(ctypes.byref(slot), nbytes)  # ty: ignore[unresolved-attribute]
    return int(slot.value)


def _upload(address: int, values: np.ndarray) -> None:
    data = np.ascontiguousarray(values)
    _cuda().cuMemcpyHtoD_v2(  # ty: ignore[unresolved-attribute]
        ctypes.c_uint64(address), ctypes.c_void_p(data.ctypes.data), data.nbytes)


def _download(address: int, values: np.ndarray) -> None:
    _cuda().cuMemcpyDtoH_v2(  # ty: ignore[unresolved-attribute]
        ctypes.c_void_p(values.ctypes.data), ctypes.c_uint64(address), values.nbytes)


def _free(address: int) -> None:
    _cuda().cuMemFree_v2(ctypes.c_uint64(address))  # ty: ignore[unresolved-attribute]


def scene_triangles(scene: "Scene") -> np.ndarray:
    """The scene's triangles in world space, as the ``(3T, 3)`` array the builder reads."""
    from ..kernel.decorator.rt_scene import flattened_arrays

    vertices = flattened_arrays(scene)[0]
    return np.ascontiguousarray(vertices, dtype=np.float32)


def triangle_instances(scene: "Scene") -> np.ndarray:
    """The instance id each world-space triangle belongs to, one per triangle.

    A single-GAS scene has no instance acceleration structure, so the raygen cannot ask
    OptiX which instance a hit belongs to. The same flattening that produced the triangles
    produced this mapping, so the host completes the record with it.
    """
    from ..kernel.decorator.rt_scene import flattened_arrays

    return np.asarray(flattened_arrays(scene)[2], dtype=np.uint32).reshape(-1)


#: The instance-ownership table per scene, computed alongside the pipeline: it is derived
#: from the same flattening, so rebuilding it per call would repeat work the BVH already
#: implied.
_OWNERS: "dict[tuple, np.ndarray]" = {}


def _owners_for(scene: "Scene") -> np.ndarray:
    key = _scene_version(scene)
    owners = _OWNERS.get(key)
    if owners is None:
        owners = triangle_instances(scene)
        # One entry per scene, so a scene that changed does not accumulate tables.
        for stale in [name for name in _OWNERS if name[0] == id(scene)]:
            _OWNERS.pop(stale, None)
        _OWNERS[key] = owners
    return owners


def trace_optix(scene: "Scene", origins: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Trace one ray per row through ``scene`` on the RT cores.

    Answers an ``(N,)`` array of ``rt.Hit`` records: ``t`` is ``inf`` and both ids
    ``0xFFFFFFFF`` for a miss, which is the same record ``trace_linear`` answers.
    """
    usable, reason = available()
    if not usable:
        raise RuntimeError(f"the OptiX backend is not usable here: {reason}")

    origins = np.ascontiguousarray(np.asarray(origins, dtype=np.float32).reshape(-1, 3))
    directions = np.ascontiguousarray(
        np.asarray(directions, dtype=np.float32).reshape(-1, 3))
    if origins.shape[0] != directions.shape[0]:
        raise ValueError(
            f"origins and directions must have the same count, got {origins.shape[0]} and "
            f"{directions.shape[0]}")
    rays = int(origins.shape[0])
    if rays == 0:
        return np.zeros(0, dtype=hit_dtype())

    tracer = _pipeline_for(scene)
    slots = _buffers_for(id(scene), rays)
    _upload(slots["origins"], origins)
    _upload(slots["directions"], directions)

    block = ctypes.create_string_buffer(_PARAM_SIZE)
    ctypes.memmove(block, ctypes.byref(ctypes.c_uint64(tracer.traversable)), 8)
    for offset, name in enumerate(("origins", "directions", "distances", "primitives",
                                   "instances"), start=1):
        ctypes.memmove(ctypes.addressof(block) + 8 * offset,
                       ctypes.byref(ctypes.c_uint64(slots[name])), 8)
    tracer.launch(block.raw, width=rays)

    distances = np.zeros(rays, np.float32)
    primitives = np.zeros(rays, np.uint32)
    instances = np.zeros(rays, np.uint32)
    _download(slots["distances"], distances)
    _download(slots["primitives"], primitives)
    _download(slots["instances"], instances)

    return _records(distances, primitives, instances, origins, directions,
                    _owners_for(scene))


def _records(distances: np.ndarray, primitives: np.ndarray, instances: np.ndarray,
             origins: np.ndarray, directions: np.ndarray,
             owners: Optional[np.ndarray] = None) -> np.ndarray:
    """The ``Hit`` records for a launch's four output buffers.

    Built field by field from plain arrays: assigning into a structured array's sub-fields one
    axis at a time costs more than the traversal itself at a few hundred thousand rays, so
    each field is computed whole and written once.
    """
    dtype = hit_dtype()
    records = np.zeros(distances.shape[0], dtype=dtype)
    hit = distances < 1e29
    hit_flags = (distances < 1e29).astype(np.float32)
    t_values = np.where(hit, distances, np.float32("inf"))
    positions = origins + directions * t_values[:, None]
    positions[~hit] = 0.0
    prims = np.where(hit, primitives, np.uint32(0xFFFFFFFF))
    resolved = instances
    if owners is not None and owners.size:
        # The triangle index is a position in the flattened world-space list, so it addresses
        # the instance table directly.
        resolved = np.full(primitives.shape, np.uint32(0xFFFFFFFF), dtype=np.uint32)
        inside = hit & (primitives < owners.size)
        resolved[inside] = owners[primitives[inside]]
    inst_values = np.where(hit, resolved, np.uint32(0xFFFFFFFF))

    # Assembled as a record array in one allocation, each field already the width the record
    # stores: assigning a bool into the float field costs a conversion of its own.
    records = np.empty(hit.shape[0], dtype=hit_dtype())
    records["hit"] = hit_flags
    records["t"] = t_values
    records["position"] = positions
    records["prim_id"] = prims
    records["inst_id"] = inst_values
    return records


def as_hits(records: np.ndarray) -> "list[Hit]":
    """The record array as a list of ``rt.Hit`` values, for callers that want objects."""
    hits: list = []
    for record in records:
        hit = Hit()
        hit.hit = float(record["hit"])
        hit.t = float(record["t"])
        hit.prim_id = int(record["prim_id"])
        hit.inst_id = int(record["inst_id"])
        for axis in range(3):
            hit.position[axis] = float(record["position"][axis])
        hits.append(hit)
    return hits


__all__ = ["as_hits", "available", "trace_optix", "scene_triangles"]


