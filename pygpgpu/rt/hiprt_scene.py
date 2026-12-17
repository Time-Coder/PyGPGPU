"""Per-scene HIP RT acceleration structures, rebuilt by the launch reconciliation.

One :class:`HiprtSceneBinding` owns the device memory and HIP RT context for one
``(scene, backend, device)`` triple. The scene's triangles are flattened to world
space exactly as ``flattened_arrays`` does for every backend, so the geometry is one
identity-instance triangle mesh; the per-triangle instance id still travels in the
flattened array (looked up by primitive id on the device). A transform-only edit is
an UPDATE of the same geometry and scene, keeping their handles and topology.
"""
from __future__ import annotations

import ctypes
from ctypes import byref, c_size_t, c_void_p
from typing import Optional, Tuple

import numpy as np

from . import hiprt
from .reconcile import Action
from .scene import Scene


def _hip_alloc(nbytes: int) -> int:
    if int(nbytes) <= 0:
        return 0
    from ..hip.driver import HIP, CUdeviceptr

    slot = CUdeviceptr(0)
    HIP.hipMalloc(byref(slot), c_size_t(int(nbytes)))
    if not slot.value:
        raise RuntimeError(f"HIP hipMalloc returned no memory for {nbytes} bytes")
    return int(slot.value)


def _hip_free(pointer: int) -> None:
    if not pointer:
        return
    from ..hip.driver import HIP, CUdeviceptr

    HIP.hipFree(CUdeviceptr(int(pointer)))


def _hip_upload(pointer: int, values: np.ndarray) -> None:
    if not pointer or not values.nbytes:
        return
    from ..hip.driver import HIP, CUdeviceptr

    HIP.hipMemcpyHtoD(CUdeviceptr(int(pointer)), c_void_p(int(values.ctypes.data)),
                      c_size_t(int(values.nbytes)))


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


def _scene_input(instances: int, frames: int) -> "hiprt._SceneBuildInput":
    build_input = hiprt._SceneBuildInput()
    build_input.instances = c_void_p(int(instances))
    build_input.instanceFrames = c_void_p(int(frames))
    build_input.instanceCount = 1
    build_input.frameCount = 1
    build_input.frameType = 0
    return build_input


class HiprtSceneBinding:
    """One scene's HIP RT context, geometry, scene and device buffers."""

    __slots__ = (
        "context", "geometry", "scene", "vertices", "indices", "instances",
        "frames", "vertex_count", "triangle_count", "handle", "released",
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

    def _build(self, scene: Scene, device: object) -> None:
        loaded, reason = hiprt.library()
        if loaded is None:
            raise RuntimeError(f"HIP RT is unavailable: {reason}")
        vertices, indices, triangles = self._arrays(scene)
        if triangles == 0:
            # An empty scene has no acceleration structure; the device helper
            # answers a miss for a null handle.
            self.handle = 0
            return
        context_obj = getattr(device, "default_context", None)
        if context_obj is not None:
            context_obj.make_current()
        self.context = hiprt.create_context(device)
        vertex_count = int(vertices.shape[0])
        self.vertices = _hip_alloc(int(vertices.nbytes))
        self.indices = _hip_alloc(int(indices.nbytes))
        self.instances = _hip_alloc(ctypes.sizeof(hiprt._HiprtInstance))
        self.frames = _hip_alloc(ctypes.sizeof(hiprt._FrameSRT))
        _hip_upload(self.vertices, vertices)
        _hip_upload(self.indices, indices)
        frames = _identity_frame()
        _hip_upload(self.frames, frames)

        options = hiprt._BuildOptions(0, 0)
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
        temporary = _hip_alloc(int(temporary_size.value))
        try:
            hiprt.check(loaded.hiprtBuildGeometry(
                c_void_p(self.context), hiprt.BUILD, byref(geometry_input), options,
                c_void_p(temporary), None, c_void_p(self.geometry)),
                "hiprtBuildGeometry")
        finally:
            _hip_free(temporary)

        instance = hiprt._HiprtInstance()
        instance.type = hiprt.INSTANCE_GEOMETRY
        instance.data.geometry = c_void_p(self.geometry)
        instance_bytes = np.frombuffer(bytes(instance), dtype=np.uint8).copy()
        _hip_upload(self.instances, instance_bytes)

        scene_input = _scene_input(self.instances, self.frames)
        scene_handle = c_void_p(0)
        hiprt.check(loaded.hiprtCreateScene(
            c_void_p(self.context), byref(scene_input), options,
            byref(scene_handle)), "hiprtCreateScene")
        self.scene = int(scene_handle.value or 0)
        temporary_size = c_size_t(0)
        hiprt.check(loaded.hiprtGetSceneBuildTemporaryBufferSize(
            c_void_p(self.context), byref(scene_input), options,
            byref(temporary_size)), "hiprtGetSceneBuildTemporaryBufferSize")
        temporary = _hip_alloc(int(temporary_size.value))
        try:
            hiprt.check(loaded.hiprtBuildScene(
                c_void_p(self.context), hiprt.BUILD, byref(scene_input), options,
                c_void_p(temporary), None, c_void_p(self.scene)),
                "hiprtBuildScene")
        finally:
            _hip_free(temporary)
        self.vertex_count = vertex_count
        self.triangle_count = triangles
        self.handle = self.scene

    def refit(self, scene: Scene) -> None:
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
        _hip_upload(self.vertices, vertices)
        options = hiprt._BuildOptions(0, 0)
        geometry_input = _geometry_input(self.vertices, self.indices,
                                         self.vertex_count, self.triangle_count)
        temporary_size = c_size_t(0)
        hiprt.check(loaded.hiprtGetGeometryBuildTemporaryBufferSize(
            c_void_p(self.context), byref(geometry_input), options,
            byref(temporary_size)), "hiprtGetGeometryBuildTemporaryBufferSize")
        temporary = _hip_alloc(int(temporary_size.value))
        try:
            hiprt.check(loaded.hiprtBuildGeometry(
                c_void_p(self.context), hiprt.UPDATE, byref(geometry_input), options,
                c_void_p(temporary), None, c_void_p(self.geometry)),
                "hiprtBuildGeometry")
        finally:
            _hip_free(temporary)
        scene_input = _scene_input(self.instances, self.frames)
        temporary_size = c_size_t(0)
        hiprt.check(loaded.hiprtGetSceneBuildTemporaryBufferSize(
            c_void_p(self.context), byref(scene_input), options,
            byref(temporary_size)), "hiprtGetSceneBuildTemporaryBufferSize")
        temporary = _hip_alloc(int(temporary_size.value))
        try:
            hiprt.check(loaded.hiprtBuildScene(
                c_void_p(self.context), hiprt.UPDATE, byref(scene_input), options,
                c_void_p(temporary), None, c_void_p(self.scene)),
                "hiprtBuildScene")
        finally:
            _hip_free(temporary)

    def release(self, swallow: bool = False) -> None:
        if self.released:
            return
        self.released = True
        first_error: Optional[BaseException] = None
        loaded, _reason = hiprt.library()
        if loaded is not None:
            if self.scene:
                try:
                    hiprt.check(loaded.hiprtDestroyScene(
                        c_void_p(self.context), c_void_p(self.scene)),
                        "hiprtDestroyScene")
                except BaseException as error:  # noqa: BLE001 - cleanup all before raise
                    first_error = first_error or error
            if self.geometry:
                try:
                    hiprt.check(loaded.hiprtDestroyGeometry(
                        c_void_p(self.context), c_void_p(self.geometry)),
                        "hiprtDestroyGeometry")
                except BaseException as error:  # noqa: BLE001
                    first_error = first_error or error
        for pointer in (self.vertices, self.indices, self.instances, self.frames):
            try:
                _hip_free(pointer)
            except BaseException as error:  # noqa: BLE001
                first_error = first_error or error
        if self.context:
            try:
                hiprt.destroy_context(self.context)
            except BaseException as error:  # noqa: BLE001
                first_error = first_error or error
        self.scene = 0
        self.geometry = 0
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
        existing.refit(scene)
    scene.reconciled(backend, device)
    return existing.handle


def scene_binding(scene: Scene, backend: str, device: object) -> Optional[HiprtSceneBinding]:
    """The binding currently attached to ``scene`` for this device, if any."""
    value = scene.binding(backend, device)
    return value if isinstance(value, HiprtSceneBinding) else None


__all__ = ["HiprtSceneBinding", "scene_binding", "scene_handle"]
