"""HIP RT host-side custom-primitive resources: buffers, geometry and function table.

The scene binding (``hiprt_scene``) owns the HIP RT context and the scene itself; this
module owns everything the custom ``rt.Prim`` geometry adds to it: the packed primitive
arrays uploaded to device memory, the descriptor block whose first word the kernel
writes its dispatch-function pointer into, the AABB-list geometry built from the
world-space bounds, and the function table entry naming it.
"""
from __future__ import annotations

import ctypes
from ctypes import byref, c_size_t, c_void_p
from typing import Dict, List

import numpy as np
from typing_extensions import Protocol

from . import hiprt
from .prim_manifest import ScenePrimManifest, ScenePrimPack


class PrimBinding(Protocol):
    """The binding state this module reads and updates (owned by ``hiprt_scene``)."""

    context: int
    custom_geometry: int
    func_table: int
    prim_desc: int
    prim_buffers: List[int]
    prim_count: int


def hip_alloc(nbytes: int) -> int:
    if int(nbytes) <= 0:
        return 0
    from ..hip.driver import HIP, CUdeviceptr

    slot = CUdeviceptr(0)
    HIP.hipMalloc(byref(slot), c_size_t(int(nbytes)))
    if not slot.value:
        raise RuntimeError(f"HIP hipMalloc returned no memory for {nbytes} bytes")
    return int(slot.value)


def hip_free(pointer: int) -> None:
    if not pointer:
        return
    from ..hip.driver import HIP, CUdeviceptr

    HIP.hipFree(CUdeviceptr(int(pointer)))


def hip_upload(pointer: int, values: np.ndarray) -> None:
    if not pointer or not values.nbytes:
        return
    from ..hip.driver import HIP, CUdeviceptr

    HIP.hipMemcpyHtoD(CUdeviceptr(int(pointer)), c_void_p(int(values.ctypes.data)),
                      c_size_t(int(values.nbytes)))


def aabb_build_input(aabbs: int, aabb_count: int) -> "hiprt._GeometryBuildInput":
    """A custom-primitive geometry: ``aabb_count`` world AABBs (six floats each)."""
    build_input = hiprt._GeometryBuildInput()
    build_input.type = hiprt.AABB_LIST
    build_input.geomType = 0
    listing = build_input.primitive.aabbList
    listing.aabbs = c_void_p(int(aabbs))
    listing.aabbCount = int(aabb_count)
    listing.aabbStride = 24
    return build_input


def descriptor_names(manifest: ScenePrimManifest) -> List[str]:
    """Descriptor word names in their fixed order (shared with the kernel code)."""
    from .prim_pack import descriptor_field_names

    return descriptor_field_names(manifest)


def _pack_arrays(pack: ScenePrimPack) -> Dict[str, np.ndarray]:
    """Every uploaded primitive array, keyed by its descriptor word name."""
    manifest = pack.manifest
    assert manifest is not None
    uploaded: Dict[str, np.ndarray] = {
        "class_ids": np.ascontiguousarray(pack.class_ids, dtype=np.uint32),
        "inst": np.ascontiguousarray(pack.inst_ids, dtype=np.uint32),
        "pid": np.ascontiguousarray(pack.prim_ids, dtype=np.uint32),
        "inv": np.ascontiguousarray(pack.inverses, dtype=np.float32).reshape(-1),
    }
    for spec in manifest.classes:
        rows = pack.struct_rows[spec.index]
        uploaded[f"data_{spec.index}"] = np.ascontiguousarray(
            rows.view(np.uint8)).reshape(-1)
        for attr in spec.array_attrs:
            uploaded[f"arr_{spec.index}_{attr.name}"] = np.ascontiguousarray(
                pack.array_rows[(spec.index, attr.name)].view(np.uint8)).reshape(-1)
    return uploaded


def upload_prim_data(binding: PrimBinding, pack: ScenePrimPack) -> int:
    """Upload the packed primitive arrays and the descriptor; answers its address."""
    manifest = pack.manifest
    if manifest is None:
        raise ValueError("the primitive pack carries no manifest")
    uploaded = _pack_arrays(pack)
    buffers: List[int] = []
    pointers: Dict[str, int] = {}
    for name, data in uploaded.items():
        target = hip_alloc(max(int(data.nbytes), 8))
        buffers.append(target)
        hip_upload(target, data)
        pointers[name] = target
    names = descriptor_names(manifest)
    words = np.zeros(len(names), dtype=np.uint64)
    for index, name in enumerate(names):
        if name in pointers:
            words[index] = np.uint64(pointers[name])
    descriptor = np.ascontiguousarray(words).view(np.uint8)
    prim_desc = hip_alloc(max(int(descriptor.nbytes), 8))
    hip_upload(prim_desc, descriptor)
    old_buffers = list(binding.prim_buffers)
    old_desc = binding.prim_desc
    binding.prim_buffers = buffers
    binding.prim_desc = prim_desc
    binding.prim_count = int(pack.count)
    for pointer in old_buffers:
        hip_free(pointer)
    if old_desc:
        hip_free(old_desc)
    return prim_desc


def build_custom_geometry(binding: PrimBinding, loaded: ctypes.CDLL, pack: ScenePrimPack,
                          options: "hiprt._BuildOptions") -> int:
    """Create and build the custom-primitive AABB-list geometry."""
    bounds = np.ascontiguousarray(pack.bounds, dtype=np.float32).reshape(-1)
    aabb_buffer = hip_alloc(int(bounds.nbytes))
    binding.prim_buffers.append(aabb_buffer)
    hip_upload(aabb_buffer, bounds.view(np.uint8))
    geometry_input = aabb_build_input(aabb_buffer, int(pack.count))
    geometry = c_void_p(0)
    hiprt.check(loaded.hiprtCreateGeometry(
        c_void_p(binding.context), byref(geometry_input), options, byref(geometry)),
        "hiprtCreateGeometry (custom)")
    binding.custom_geometry = int(geometry.value or 0)
    temporary_size = c_size_t(0)
    hiprt.check(loaded.hiprtGetGeometryBuildTemporaryBufferSize(
        c_void_p(binding.context), byref(geometry_input), options, byref(temporary_size)),
        "hiprtGetGeometryBuildTemporaryBufferSize (custom)")
    temporary = hip_alloc(int(temporary_size.value))
    try:
        hiprt.check(loaded.hiprtBuildGeometry(
            c_void_p(binding.context), hiprt.BUILD, byref(geometry_input), options,
            c_void_p(temporary), None, c_void_p(binding.custom_geometry)),
            "hiprtBuildGeometry (custom)")
    finally:
        hip_free(temporary)
    return binding.custom_geometry


def _set_func_table(binding: PrimBinding, loaded: ctypes.CDLL, descriptor: int) -> int:
    data_set = hiprt._FuncDataSet(c_void_p(int(descriptor)), None)
    hiprt.check(loaded.hiprtSetFuncTable(
        c_void_p(binding.context), c_void_p(binding.func_table), 0, 0, data_set),
        "hiprtSetFuncTable")
    return binding.func_table


def create_func_table(binding: PrimBinding, loaded: ctypes.CDLL, descriptor: int) -> int:
    table = c_void_p(0)
    hiprt.check(loaded.hiprtCreateFuncTable(
        c_void_p(binding.context), 1, 1, byref(table)), "hiprtCreateFuncTable")
    binding.func_table = int(table.value or 0)
    return _set_func_table(binding, loaded, descriptor)


def refit_prim_data(binding: PrimBinding, loaded: ctypes.CDLL, pack: ScenePrimPack,
                    options: "hiprt._BuildOptions") -> None:
    """Re-upload the primitives and refit the AABB geometry in place on ``binding``."""
    descriptor = upload_prim_data(binding, pack)
    bounds = np.ascontiguousarray(pack.bounds, dtype=np.float32).reshape(-1)
    bounds_ptr = hip_alloc(int(bounds.nbytes))
    binding.prim_buffers.append(bounds_ptr)
    hip_upload(bounds_ptr, bounds.view(np.uint8))
    geometry_input = aabb_build_input(bounds_ptr, int(pack.count))
    temporary_size = c_size_t(0)
    hiprt.check(loaded.hiprtGetGeometryBuildTemporaryBufferSize(
        c_void_p(binding.context), byref(geometry_input), options, byref(temporary_size)),
        "hiprtGetGeometryBuildTemporaryBufferSize (custom)")
    temporary = hip_alloc(int(temporary_size.value))
    try:
        hiprt.check(loaded.hiprtBuildGeometry(
            c_void_p(binding.context), hiprt.UPDATE, byref(geometry_input), options,
            c_void_p(temporary), None, c_void_p(binding.custom_geometry)),
            "hiprtBuildGeometry (custom)")
    finally:
        hip_free(temporary)
    _set_func_table(binding, loaded, descriptor)


__all__ = [
    "PrimBinding", "aabb_build_input", "build_custom_geometry", "create_func_table",
    "descriptor_names", "hip_alloc", "hip_free", "hip_upload",
    "refit_prim_data", "upload_prim_data",
]
