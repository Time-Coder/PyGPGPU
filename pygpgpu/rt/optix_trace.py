"""``rt.trace_optix``: trace rays through a scene on the RT cores.

This is the OptiX entry point that does not need a ``@kernel`` body. It builds the raygen
program, the pipeline and the scene's acceleration structure, launches, and answers the hits
as records -- which is what a renderer's inner loop needs, and what the RT cores are for.

The element-wise counterpart, ``rt.trace_linear``, walks the same scene with the interpreter's
Möller-Trumbore test; it is the reference these answers are checked against, and it works
without an OptiX install.

    hits = rt.trace_optix(scene, origins, directions, tmin=1e-3, tmax=float("inf"))

``origins`` and ``directions`` are ``(N, 3)`` float32 arrays and the answer is an ``(N,)``
record array with the fields ``rt.Hit`` answers. ``tmin``/``tmax`` are the search window,
the same pair ``rt.trace`` takes, so a shadow-ray batch is
``trace_optix(scene, o, d, tmax=distance_to_the_light)``.
"""
from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Optional

import numpy as np

from .hit import Hit, hit_dtype

if TYPE_CHECKING:
    from .optix_tracer import OptixTracer
    from .scene import Scene

#: The raygen program: one work item per ray, the hit fields written to five output buffers.
_PROGRAM = """
#include <optix.h>

struct Params
{
    OptixTraversableHandle handle;
    const float* triangles;
    const float* origins;
    const float* directions;
    float* distances;
    unsigned int* primitives;
    float* normals;
    float* uvs;
    float tmin;
    float tmax;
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
    // Payload 0 is the distance, 1 the primitive, 2..4 the normal, 5 the hit flag, 6..7 the
    // barycentrics. Eight is the most `optixTrace` carries, and this record needs all eight.
    unsigned int distance = __float_as_uint(1e30f);
    unsigned int primitive = 0xFFFFFFFFu;
    unsigned int normal_x = 0u;
    unsigned int normal_y = 0u;
    unsigned int normal_z = 0u;
    unsigned int hit_flag = 0u;
    unsigned int bary_u = 0u;
    unsigned int bary_v = 0u;
    optixTrace(params.handle, origin, direction, params.tmin, params.tmax, 0.0f,
               OptixVisibilityMask(0xFF), OPTIX_RAY_FLAG_NONE, 0, 1, 0,
               distance, primitive, normal_x, normal_y, normal_z, hit_flag, bary_u, bary_v);
    params.distances[index] = hit_flag ? __uint_as_float(distance) : 1e30f;
    params.primitives[index] = hit_flag ? primitive : 0xFFFFFFFFu;
    params.normals[index * 3 + 0] = hit_flag ? __uint_as_float(normal_x) : 0.0f;
    params.normals[index * 3 + 1] = hit_flag ? __uint_as_float(normal_y) : 0.0f;
    params.normals[index * 3 + 2] = hit_flag ? __uint_as_float(normal_z) : 0.0f;
    params.uvs[index * 2 + 0] = hit_flag ? __uint_as_float(bary_u) : 0.0f;
    params.uvs[index * 2 + 1] = hit_flag ? __uint_as_float(bary_v) : 0.0f;
}

extern "C" __global__ void __closesthit__main()
{
    // The world-space corners, from the vertex list the acceleration structure was built on.
    // The index buffer is the identity, so primitive i owns vertices 3i, 3i+1, 3i+2.
    const unsigned int base = optixGetPrimitiveIndex() * 9;
    const float ax = params.triangles[base + 0];
    const float ay = params.triangles[base + 1];
    const float az = params.triangles[base + 2];
    const float bx = params.triangles[base + 3];
    const float by = params.triangles[base + 4];
    const float bz = params.triangles[base + 5];
    const float cx = params.triangles[base + 6];
    const float cy = params.triangles[base + 7];
    const float cz = params.triangles[base + 8];

    // The reference's own formula: edge(1,2) x edge(1,3), normalized, then face-forwarded.
    // The ordering is load-bearing -- Moller-Trumbore's edge1 x edge2 answers the opposite.
    const float ux = cx - bx, uy = cy - by, uz = cz - bz;
    const float vx = ax - bx, vy = ay - by, vz = az - bz;
    float nx = uy * vz - uz * vy;
    float ny = uz * vx - ux * vz;
    float nz = ux * vy - uy * vx;
    const float length = sqrtf(nx * nx + ny * ny + nz * nz);
    if (length > 0.0f)
    {
        nx /= length;
        ny /= length;
        nz /= length;
    }
    const float3 ray = optixGetWorldRayDirection();
    if (nx * ray.x + ny * ray.y + nz * ray.z > 0.0f)
    {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }

    const float2 bary = optixGetTriangleBarycentrics();
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(optixGetPrimitiveIndex());
    optixSetPayload_2(__float_as_uint(nx));
    optixSetPayload_3(__float_as_uint(ny));
    optixSetPayload_4(__float_as_uint(nz));
    // `optixGetInstanceId` reports an instance accel structure's id, which a single-GAS scene
    // (this backend's shape) does not have -- it answers 0xFFFFFFFF. The triangle's own
    // instance is recovered from the primitive index instead, on the host.
    optixSetPayload_5(1u);
    optixSetPayload_6(__float_as_uint(bary.x));
    optixSetPayload_7(__float_as_uint(bary.y));
}

extern "C" __global__ void __miss__main()
{
    optixSetPayload_5(0u);
}
"""

#: The launch parameter block: the traversable handle (8 bytes, 8-aligned), seven device
#: pointers, then the ray window's two floats (padded to 8). OptiX compares this against the
#: structure the program declares and refuses the module when they differ, so it is computed
#: rather than written down.
_PARAM_SIZE = 8 + 7 * 8 + 8

#: The device's stand-in for an unbounded ray. `optixTrace` takes a float window, so a caller
#: that asked for ``inf`` is given the largest distance a float32 scene can plausibly use.
_NO_BOUND = 1e30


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
    """The six device buffers one scene's calls reuse, grown to ``rays`` when needed."""
    entry = _BUFFERS.setdefault(scene_id, {})
    wanted = {"origins": rays * 12, "directions": rays * 12, "distances": rays * 4,
              "primitives": rays * 4, "normals": rays * 12, "uvs": rays * 8}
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


def trace_optix(scene: "Scene", origins: np.ndarray, directions: np.ndarray,
                tmin: float = 1e-3, tmax: float = float("inf")) -> np.ndarray:
    """Trace one ray per row through ``scene`` on the RT cores.

    ``tmin``/``tmax`` are the ray's search window, the same pair ``trace`` and
    ``trace_linear`` take: a shadow ray is ``trace_optix(scene, o, d, tmax=distance_to_light)``,
    and a hit past ``tmax`` is a miss. ``inf`` is the unbounded spelling; the device takes a
    flat window, so it is given ``1e30`` instead.

    Answers an ``(N,)`` array of ``rt.Hit`` records: ``t`` is ``inf``, both ids
    ``0xFFFFFFFF`` and the normal and ``uv`` zero for a miss, which is the same record
    ``trace_linear`` answers. A hit carries the surface normal (face-forwarded against the ray
    that found it) and the triangle's barycentrics, so a shading pass reads the record without a
    second traversal.
    """
    usable, reason = available()
    if not usable:
        raise RuntimeError(f"the OptiX backend is not usable here: {reason}")

    near, far = _ray_window(tmin, tmax)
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
    # The vertex list is the native half's own build buffer: the closest-hit program reads it
    # for the normal, and a second upload could disagree with what the structure was built on.
    pointers = [tracer.vertices] + [slots[name] for name in
                                    ("origins", "directions", "distances", "primitives",
                                     "normals", "uvs")]
    for offset, address in enumerate(pointers, start=1):
        ctypes.memmove(ctypes.addressof(block) + 8 * offset,
                       ctypes.byref(ctypes.c_uint64(address)), 8)
    # The window follows the eight 8-byte members, as two 4-byte floats.
    ctypes.memmove(ctypes.addressof(block) + 64, ctypes.byref(ctypes.c_float(near)), 4)
    ctypes.memmove(ctypes.addressof(block) + 68, ctypes.byref(ctypes.c_float(far)), 4)
    tracer.launch(block.raw, width=rays)

    distances = np.zeros(rays, np.float32)
    primitives = np.zeros(rays, np.uint32)
    normals = np.zeros(rays * 3, np.float32)
    uvs = np.zeros(rays * 2, np.float32)
    _download(slots["distances"], distances)
    _download(slots["primitives"], primitives)
    _download(slots["normals"], normals)
    _download(slots["uvs"], uvs)

    return _records(distances, primitives, normals.reshape(-1, 3), uvs.reshape(-1, 2),
                    origins, directions, _owners_for(scene))


def _ray_window(tmin: float, tmax: float) -> "tuple[float, float]":
    """The search window the device is given, with ``inf`` folded to the device's bound."""
    near = float(tmin)
    far = float(tmax)
    if not np.isfinite(far):
        far = _NO_BOUND
    if np.isnan(near) or np.isnan(far):
        raise ValueError(f"tmin and tmax must be numbers, got {tmin!r} and {tmax!r}")
    if near < 0.0:
        raise ValueError(f"tmin must not be negative, got {near}")
    if far <= near:
        raise ValueError(f"tmax must be greater than tmin, got tmin={near} and tmax={far}")
    if far > _NO_BOUND:
        # A hit past the device's bound could never be found, and reporting it as a hit
        # would make `t` disagree with the distance the ray actually travelled.
        raise ValueError(
            f"tmax must not exceed {_NO_BOUND:g} (the device's unbounded stand-in), got {far}")
    return near, far


def _records(distances: np.ndarray, primitives: np.ndarray, normals: np.ndarray,
             uvs: np.ndarray, origins: np.ndarray, directions: np.ndarray,
             owners: Optional[np.ndarray] = None) -> np.ndarray:
    """The ``Hit`` records for a launch's output buffers.

    Built field by field from plain arrays: assigning into a structured array's sub-fields one
    axis at a time costs more than the traversal itself at a few hundred thousand rays, so
    each field is computed whole and written once.
    """
    dtype = hit_dtype()
    # The primitive index is written as `0xFFFFFFFF` on a miss and is exact, where a distance
    # threshold would misread a hit beyond it -- which a caller's own `tmax` can produce.
    hit = primitives != np.uint32(0xFFFFFFFF)
    hit_flags = hit.astype(np.float32)
    t_values = np.where(hit, distances, np.float32("inf"))
    # The parameterization multiplies by `t`, so a miss -- which carries `inf` -- would turn its
    # direction into `nan` and raise a numpy warning; a miss's position is zero anyway.
    positions = origins + directions * np.where(hit, distances, np.float32(0.0))[:, None]
    positions[~hit] = 0.0
    prims = np.where(hit, primitives, np.uint32(0xFFFFFFFF))
    # The triangle index is a position in the flattened world-space list, so it addresses the
    # instance table directly.
    resolved = np.full(primitives.shape, np.uint32(0xFFFFFFFF), dtype=np.uint32)
    if owners is not None and owners.size:
        inside = hit & (primitives < owners.size)
        resolved[inside] = owners[primitives[inside]]
    inst_values = np.where(hit, resolved, np.uint32(0xFFFFFFFF))

    # Assembled as a record array in one allocation, each field already the width the record
    # stores: assigning a bool into the float field costs a conversion of its own. The device
    # already zeroed the normal and the barycentrics of a miss, so both travel unchanged.
    records = np.empty(hit.shape[0], dtype=dtype)
    records["hit"] = hit_flags
    records["t"] = t_values
    records["position"] = positions
    records["normal"] = normals
    records["uv"] = uvs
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
            hit.normal[axis] = float(record["normal"][axis])
        for axis in range(2):
            hit.uv[axis] = float(record["uv"][axis])
        hits.append(hit)
    return hits


__all__ = ["as_hits", "available", "trace_optix", "scene_triangles"]


