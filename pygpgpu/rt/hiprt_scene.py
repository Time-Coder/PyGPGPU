"""Per-scene HIP RT acceleration structures, rebuilt by the launch reconciliation.

One :class:`HiprtSceneBinding` owns the device memory and HIP RT context for one
``(scene, backend, device)`` triple. The scene's triangles are flattened to world
space exactly as ``flattened_arrays`` does for every backend, so the geometry is one
identity-instance triangle mesh; the per-triangle instance id still travels in the
flattened array (looked up by primitive id on the device). A transform-only edit is
an UPDATE of the same geometry and scene, keeping their handles and topology.

A scene carrying custom ``rt.Prim`` geometry adds a second geometry -- an AABB list
built from the packed world-space bounds -- whose primitives are intersected by the
compiled Python callbacks through a HIP RT function table.  The function table's
per-geometry data pointer addresses a primitive descriptor block uploaded here: the
dispatch function slot the kernel fills in, followed by the device addresses of the
uploaded primitive arrays and per-class attribute rows.
"""
from __future__ import annotations

import ctypes
from ctypes import byref, c_size_t, c_void_p
from typing import List, Optional, Tuple

import numpy as np

from . import hiprt
from .hiprt_prims import (
    build_custom_geometry, create_func_table, hip_alloc, hip_free, hip_upload,
    refit_prim_data, upload_prim_data,
)
from .prim_manifest import ScenePrimPack
from .reconcile import Action
from .scene import Scene


def _identity_frame() -> np.ndarray:
    frame = hiprt._FrameSRT()
    frame.rotation[0] = 0.0
    frame.rotation[1] = 0.0
    frame.rotation[2] = 1.0
    frame.rotation[3] = 0.0
    frame.scale[0] = 1.0
    frame.scale[1] = 1.0
    frame.scale[2] = 1.0
    return np.frombuffer(bytes(frame), dtype=np.uint8).copy()


def _geometry_input(vertices: int, indices: int, vertex_count: int,
                    triangle_count: int) -> "hiprt._GeometryBuildInput":
    build_input = hiprt._GeometryBuildInput()
    build_input.type = hiprt.TRIANGLE_MESH
    build_input.geomType = hiprt.INVALID_VALUE
    mesh = build_input.primitive.triangleMesh
    mesh.vertices = c_void_p(int(vertices))
    mesh.vertexCount = int(vertex_count)
    mesh.vertexStride = 12
    mesh.triangleIndices = c_void_p(int(indices))
    mesh.triangleCount = int(triangle_count)
    mesh.triangleStride = 12
    return build_input


def _scene_input(instances: int, frames: int, instance_count: int = 1,
                 frame_count: int = 1) -> "hiprt._SceneBuildInput":
    build_input = hiprt._SceneBuildInput()
    build_input.instances = c_void_p(int(instances))
    build_input.instanceFrames = c_void_p(int(frames))
    build_input.instanceCount = int(instance_count)
    build_input.frameCount = int(frame_count)
    build_input.frameType = 0
    return build_input


class HiprtSceneBinding:
    """One scene's HIP RT context, geometry, scene and device buffers."""

    __slots__ = (
        "context", "geometry", "scene", "vertices", "indices", "instances",
        "frames", "vertex_count", "triangle_count", "handle", "released",
        "custom_geometry", "func_table", "prim_desc", "prim_buffers",
        "prim_count", "custom_instance", "prim_pack",
    )

    def __init__(self) -> None:
        self.context: int = 0
        self.geometry: int = 0
        self.scene: int = 0
        self.vertices: int = 0
        self.indices: int = 0
        self.instances: int = 0
        self.frames: int = 0
        self.vertex_count: int = 0
        self.triangle_count: int = 0
        self.handle: int = 0
        self.released: bool = False
        self.custom_geometry: int = 0
        self.func_table: int = 0
        self.prim_desc: int = 0
        self.prim_buffers: List[int] = []
        self.prim_count: int = 0
        self.custom_instance: int = 0
        self.prim_pack: Optional[ScenePrimPack] = None

    @classmethod
    def build(cls, scene: Scene, device: object) -> "HiprtSceneBinding":
        binding = cls()
        try:
            binding._build(scene, device)
        except BaseException:
            binding.release(swallow=True)
            raise
        return binding

    def _arrays(self, scene: Scene) -> Tuple[np.ndarray, np.ndarray, int]:
        from ..kernel.decorator.rt_scene import flattened_arrays

        vertices, _indices, _instances, count = flattened_arrays(scene)
        triangles = int(count)
        if triangles <= 0:
            return vertices, np.zeros((0, 3), np.uint32), 0
        indices = np.arange(triangles * 3, dtype=np.uint32).reshape(triangles, 3)
        return (np.ascontiguousarray(vertices, dtype=np.float32),
                np.ascontiguousarray(indices, dtype=np.uint32), triangles)

    def _pack(self, scene: Scene, device: object) -> Optional[ScenePrimPack]:
        pack = scene.prim_pack("hip", device)
        if not isinstance(pack, ScenePrimPack):
            return None
        manifest = pack.manifest
        if manifest is None or not manifest.classes or int(pack.count) <= 0:
            return None
        return pack

    def _build(self, scene: Scene, device: object) -> None:
        loaded, reason = hiprt.library()
        if loaded is None:
            raise RuntimeError(f"HIP RT is unavailable: {reason}")
        vertices, indices, triangles = self._arrays(scene)
        pack = self._pack(scene, device)
        if triangles == 0 and pack is None:
            # An empty scene has no acceleration structure; the device helper
            # answers a miss for a null handle.
            self.handle = 0
            return
        context_obj = getattr(device, "default_context", None)
        if context_obj is not None:
            context_obj.make_current()
        self.context = hiprt.create_context(device)
        vertex_count = int(vertices.shape[0])
        self.prim_pack = pack
        options = hiprt._BuildOptions(0, 0)

        instance_bytes = b""
        instance_count = 0
        has_triangles = triangles > 0
        if has_triangles:
            self.vertices = hip_alloc(int(vertices.nbytes))
            self.indices = hip_alloc(int(indices.nbytes))
            hip_upload(self.vertices, vertices)
            hip_upload(self.indices, indices)
            geometry_input = _geometry_input(self.vertices, self.indices,
                                             vertex_count, triangles)
            geometry = c_void_p(0)
            hiprt.check(loaded.hiprtCreateGeometry(
                c_void_p(self.context), byref(geometry_input), options,
                byref(geometry)), "hiprtCreateGeometry")
            self.geometry = int(geometry.value or 0)
            temporary_size = c_size_t(0)
            hiprt.check(loaded.hiprtGetGeometryBuildTemporaryBufferSize(
                c_void_p(self.context), byref(geometry_input), options,
                byref(temporary_size)), "hiprtGetGeometryBuildTemporaryBufferSize")
            temporary = hip_alloc(int(temporary_size.value))
            try:
                hiprt.check(loaded.hiprtBuildGeometry(
                    c_void_p(self.context), hiprt.BUILD, byref(geometry_input), options,
                    c_void_p(temporary), None, c_void_p(self.geometry)),
                    "hiprtBuildGeometry")
            finally:
                hip_free(temporary)
            instance = hiprt._HiprtInstance()
            instance.type = hiprt.INSTANCE_GEOMETRY
            instance.data.geometry = c_void_p(self.geometry)
            instance_bytes = bytes(instance)
            instance_count = 1

        if pack is not None:
            descriptor = upload_prim_data(self, pack)
            custom_geometry = build_custom_geometry(self, loaded, pack, options)
            custom_instance = hiprt._HiprtInstance()
            custom_instance.type = hiprt.INSTANCE_GEOMETRY
            custom_instance.data.geometry = c_void_p(custom_geometry)
            self.custom_instance = instance_count
            instance_bytes = instance_bytes + bytes(custom_instance)
            instance_count += 1
            create_func_table(self, loaded, descriptor)

        instance_size = ctypes.sizeof(hiprt._HiprtInstance)
        self.instances = hip_alloc(instance_size * instance_count)
        self.frames = hip_alloc(ctypes.sizeof(hiprt._FrameSRT) * instance_count)
        hip_upload(self.instances,
                    np.frombuffer(instance_bytes, dtype=np.uint8).copy())
        hip_upload(self.frames, np.tile(_identity_frame(), instance_count))

        scene_input = _scene_input(self.instances, self.frames,
                                   instance_count=instance_count,
                                   frame_count=instance_count)
        scene_handle = c_void_p(0)
        hiprt.check(loaded.hiprtCreateScene(
            c_void_p(self.context), byref(scene_input), options,
            byref(scene_handle)), "hiprtCreateScene")
        self.scene = int(scene_handle.value or 0)
        temporary_size = c_size_t(0)
        hiprt.check(loaded.hiprtGetSceneBuildTemporaryBufferSize(
            c_void_p(self.context), byref(scene_input), options,
            byref(temporary_size)), "hiprtGetSceneBuildTemporaryBufferSize")
        temporary = hip_alloc(int(temporary_size.value))
        try:
            hiprt.check(loaded.hiprtBuildScene(
                c_void_p(self.context), hiprt.BUILD, byref(scene_input), options,
                c_void_p(temporary), None, c_void_p(self.scene)),
                "hiprtBuildScene")
        finally:
            hip_free(temporary)
        self.vertex_count = vertex_count
        self.triangle_count = triangles
        self.handle = self.scene

    def refit(self, scene: Scene, device: object = None) -> None:
        """Update vertex positions/transforms in place, keeping the same handles."""
        if not self.handle:
            return
        loaded, reason = hiprt.library()
        if loaded is None:
            raise RuntimeError(f"HIP RT is unavailable: {reason}")
        vertices, indices, triangles = self._arrays(scene)
        if (triangles != self.triangle_count
                or int(vertices.shape[0]) != self.vertex_count):
            raise RuntimeError(
                "HIP RT refit received a scene whose triangle topology changed; "
                "a rebuild is required")
        options = hiprt._BuildOptions(0, 0)
        if triangles > 0:
            hip_upload(self.vertices, vertices)
            geometry_input = _geometry_input(self.vertices, self.indices,
                                             self.vertex_count, self.triangle_count)
            temporary_size = c_size_t(0)
            hiprt.check(loaded.hiprtGetGeometryBuildTemporaryBufferSize(
                c_void_p(self.context), byref(geometry_input), options,
                byref(temporary_size)), "hiprtGetGeometryBuildTemporaryBufferSize")
            temporary = hip_alloc(int(temporary_size.value))
            try:
                hiprt.check(loaded.hiprtBuildGeometry(
                    c_void_p(self.context), hiprt.UPDATE, byref(geometry_input), options,
                    c_void_p(temporary), None, c_void_p(self.geometry)),
                    "hiprtBuildGeometry")
            finally:
                hip_free(temporary)
        pack = self.prim_pack
        if pack is not None:
            # Transform-only edit: refresh inverses, world bounds and the descriptor's
            # array pointers, then UPDATE the AABB geometry and the function table.
            if device is not None:
                current = self._pack(scene, device)
                if current is not None:
                    pack = current
                    self.prim_pack = current
            refit_prim_data(self, loaded, pack, options)
        instance_count = 1 + (1 if self.custom_geometry else 0)
        scene_input = _scene_input(self.instances, self.frames,
                                   instance_count=instance_count,
                                   frame_count=instance_count)
        temporary_size = c_size_t(0)
        hiprt.check(loaded.hiprtGetSceneBuildTemporaryBufferSize(
            c_void_p(self.context), byref(scene_input), options,
            byref(temporary_size)), "hiprtGetSceneBuildTemporaryBufferSize")
        temporary = hip_alloc(int(temporary_size.value))
        try:
            hiprt.check(loaded.hiprtBuildScene(
                c_void_p(self.context), hiprt.UPDATE, byref(scene_input), options,
                c_void_p(temporary), None, c_void_p(self.scene)),
                "hiprtBuildScene")
        finally:
            hip_free(temporary)

    def release(self, swallow: bool = False) -> None:
        if self.released:
            return
        self.released = True
        first_error: Optional[BaseException] = None
        loaded, _reason = hiprt.library()
        if loaded is not None:
            if self.func_table:
                try:
                    hiprt.check(loaded.hiprtDestroyFuncTable(
                        c_void_p(self.context), c_void_p(self.func_table)),
                        "hiprtDestroyFuncTable")
                except BaseException as error:  # noqa: BLE001 - cleanup all before raise
                    first_error = first_error or error
            if self.scene:
                try:
                    hiprt.check(loaded.hiprtDestroyScene(
                        c_void_p(self.context), c_void_p(self.scene)),
                        "hiprtDestroyScene")
                except BaseException as error:  # noqa: BLE001 - cleanup all before raise
                    first_error = first_error or error
            if self.custom_geometry:
                try:
                    hiprt.check(loaded.hiprtDestroyGeometry(
                        c_void_p(self.context), c_void_p(self.custom_geometry)),
                        "hiprtDestroyGeometry (custom)")
                except BaseException as error:  # noqa: BLE001
                    first_error = first_error or error
            if self.geometry:
                try:
                    hiprt.check(loaded.hiprtDestroyGeometry(
                        c_void_p(self.context), c_void_p(self.geometry)),
                        "hiprtDestroyGeometry")
                except BaseException as error:  # noqa: BLE001
                    first_error = first_error or error
        for pointer in (self.vertices, self.indices, self.instances, self.frames,
                        self.prim_desc):
            try:
                hip_free(pointer)
            except BaseException as error:  # noqa: BLE001
                first_error = first_error or error
        for pointer in self.prim_buffers:
            try:
                hip_free(pointer)
            except BaseException as error:  # noqa: BLE001
                first_error = first_error or error
        if self.context:
            try:
                hiprt.destroy_context(self.context)
            except BaseException as error:  # noqa: BLE001
                first_error = first_error or error
        self.prim_buffers = []
        self.scene = 0
        self.geometry = 0
        self.custom_geometry = 0
        self.func_table = 0
        self.prim_desc = 0
        self.vertices = 0
        self.indices = 0
        self.instances = 0
        self.frames = 0
        self.context = 0
        self.handle = 0
        if first_error is not None and not swallow:
            raise first_error


def scene_handle(scene: Scene, action: Action, backend: str,
                 device: object) -> int:
    """The HIP RT scene handle for ``scene`` on ``device``, building/updating as needed."""
    if backend != "hip":
        return 0
    arch = str(getattr(device, "arch", "") or "")
    usable, _reason = hiprt.available(arch)
    if not usable:
        return 0
    existing = scene.binding(backend, device)
    if not isinstance(existing, HiprtSceneBinding):
        existing = None
    if existing is None or action is Action.REBUILD:
        if existing is not None:
            existing.release(swallow=True)
        binding = HiprtSceneBinding.build(scene, device)
        scene.set_binding(backend, device, binding)
        scene.reconciled(backend, device)
        return binding.handle
    if action is Action.REFIT:
        existing.refit(scene, device)
    scene.reconciled(backend, device)
    return existing.handle


def scene_binding(scene: Scene, backend: str, device: object) -> Optional[HiprtSceneBinding]:
    """The binding currently attached to ``scene`` for this device, if any."""
    value = scene.binding(backend, device)
    return value if isinstance(value, HiprtSceneBinding) else None


__all__ = ["HiprtSceneBinding", "scene_binding", "scene_handle"]
