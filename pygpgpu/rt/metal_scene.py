"""Metal Ray Tracing acceleration structures, built per scene revision.

A scene's triangles are flattened to world space into one primitive acceleration
structure, exactly the mesh HIP RT and CUDA's linear fallback traverse. The
structure is built once per ``(scene, backend, device)`` and refitted when only
an instance transform changed. On a macOS 11+ Apple GPU the launch binds it to
the generated MSL kernel's ``primitive_acceleration_structure`` argument; where
Metal Ray Tracing is unavailable the helper raises the capability reason and the
translator refuses a tracing body by name.
"""
from __future__ import annotations

import ctypes
import platform
import sys
import threading
from ctypes import c_size_t, c_void_p
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

from .reconcile import Action
from .scene import Scene

if TYPE_CHECKING:
    from ..metal.oop.buffer import Buffer
    from ..metal.oop.context import Context
    from ..metal.oop.device import Device

# MTLAttributeFormatFloat3 = 30, MTLIndexTypeUInt32 = 1, MTLAccelerationStructureUsageRefit = 1.
_ATTRIBUTE_FORMAT_FLOAT3 = 30
_INDEX_TYPE_UINT32 = 1
_STRUCTURE_USAGE_REFIT = 1

_PROBE_LOCK = threading.RLock()
_PROBE: Optional[Tuple[bool, str]] = None


def _objc():
    from ..metal.driver.objc import ObjC

    return ObjC


def available() -> Tuple[bool, str]:
    """Whether Metal Ray Tracing can be used on this machine."""
    global _PROBE
    with _PROBE_LOCK:
        if _PROBE is not None:
            return _PROBE
        if platform.system() != "Darwin" or sys.platform != "darwin":
            _PROBE = (
                False,
                "Metal Ray Tracing requires macOS on an Apple GPU "
                f"(this host is {platform.system() or sys.platform})",
            )
            return _PROBE
        try:
            ObjC = _objc()
            if not ObjC.load():
                _PROBE = (False, f"the Objective-C bridge is unavailable: "
                                 f"{ObjC.unavailable_reason or 'unknown reason'}")
                return _PROBE
            for name in ("MTLPrimitiveAccelerationStructureDescriptor",
                         "MTLAccelerationStructureTriangleGeometryDescriptor"):
                if not ObjC.class_(name):
                    _PROBE = (
                        False,
                        f"Metal Ray Tracing requires macOS 11 or newer "
                        f"(missing {name})",
                    )
                    return _PROBE
            from ..metal.driver.metal import MTL, MetaMetal

            MetaMetal.dll()
            device = MTL.MTLCreateSystemDefaultDevice()
            if not device:
                _PROBE = (False, "no Metal device is available")
                return _PROBE
            supported = bool(ObjC.send(device, "supportsRaytracing", (),
                                      ctypes.c_bool))
            if not supported:
                _PROBE = (False, "this Metal GPU does not support ray tracing")
                return _PROBE
            _PROBE = (True, "")
            return _PROBE
        except BaseException as error:  # noqa: BLE001 - reported as a capability reason
            _PROBE = (False, f"Metal Ray Tracing probe failed: {error}")
            return _PROBE


def reset_cache() -> None:
    """Forget the capability cache (tests simulate an unavailable host)."""
    global _PROBE
    with _PROBE_LOCK:
        _PROBE = None


def _set(obj: int, selector: str, argtypes: tuple, *args: object) -> None:
    _objc().send(obj, selector, argtypes, c_void_p, *args)


def _new_object(class_name: str) -> int:
    ObjC = _objc()
    cls = ObjC.class_(class_name)
    if not cls:
        raise RuntimeError(f"Metal class {class_name} is not available")
    allocated = ObjC.send_ptr(cls, "alloc")
    if not allocated:
        raise RuntimeError(f"Metal could not allocate {class_name}")
    created = ObjC.send_ptr(allocated, "init")
    if created != allocated:
        ObjC.release(allocated)
    if not created:
        raise RuntimeError(f"Metal could not initialize {class_name}")
    return created


def _command_buffer(context: "Context") -> Tuple[object, int]:
    queue = context.create_command_queue()
    return queue, queue.new_command_buffer()


def _finish_command_buffer(command_buffer: int, what: str) -> None:
    ObjC = _objc()
    ObjC.send(command_buffer, "commit", (), c_void_p)
    ObjC.wait_until_completed(command_buffer)
    error = ObjC.send_ptr(command_buffer, "error")
    message = ObjC.describe(error) if error else ""
    ObjC.release(command_buffer)
    if error:
        raise RuntimeError(f"Metal {what} failed: {message}")


class MetalSceneBinding:
    """One scene's Metal primitive acceleration structure and source buffers."""

    __slots__ = ("device_obj", "acceleration", "descriptor", "vertex_buffer",
                 "index_buffer", "triangle_count", "vertex_count", "handle",
                 "released")

    def __init__(self) -> None:
        self.device_obj: "Optional[Device]" = None
        self.acceleration: int = 0
        self.descriptor: int = 0
        self.vertex_buffer: "Optional[Buffer]" = None
        self.index_buffer: "Optional[Buffer]" = None
        self.triangle_count: int = 0
        self.vertex_count: int = 0
        self.handle: int = 0
        self.released: bool = False

    @classmethod
    def build(cls, scene: Scene, device: object) -> "MetalSceneBinding":
        binding = cls()
        try:
            binding._build(scene, device)
        except BaseException:
            binding.release(swallow=True)
            raise
        return binding

    @staticmethod
    def _arrays(scene: Scene) -> Tuple[np.ndarray, np.ndarray, int]:
        from ..kernel.decorator.rt_scene import flattened_arrays

        vertices, _indices, _instances, count = flattened_arrays(scene)
        triangles = int(count)
        if triangles <= 0:
            return (np.zeros((0, 3), dtype=np.float32),
                    np.zeros((0, 3), dtype=np.uint32), 0)
        indices = np.arange(triangles * 3, dtype=np.uint32).reshape(triangles, 3)
        return (np.ascontiguousarray(vertices, dtype=np.float32),
                np.ascontiguousarray(indices, dtype=np.uint32), triangles)

    def _build(self, scene: Scene, device: object) -> None:
        ObjC = _objc()
        from typing import cast

        from ..metal.oop.buffer import Buffer

        device_impl = cast("Device", device)
        vertices, indices, triangles = self._arrays(scene)
        if triangles == 0:
            self.device_obj = device_impl
            self.handle = 0
            return
        context = device_impl.default_context
        self.device_obj = device_impl
        self.triangle_count = triangles
        self.vertex_count = int(vertices.shape[0])
        vertex_buffer = Buffer(context, data=vertices)
        index_buffer = Buffer(context, data=indices)
        self.vertex_buffer = vertex_buffer
        self.index_buffer = index_buffer

        geometry = _new_object("MTLAccelerationStructureTriangleGeometryDescriptor")
        descriptor = _new_object("MTLPrimitiveAccelerationStructureDescriptor")
        acceleration = 0
        array = 0
        try:
            _set(geometry, "setVertexBuffer:", (c_void_p,), vertex_buffer.id)
            _set(geometry, "setVertexBufferOffset:", (c_size_t,), 0)
            _set(geometry, "setVertexStride:", (c_size_t,), 12)
            _set(geometry, "setVertexFormat:", (c_size_t,),
                 _ATTRIBUTE_FORMAT_FLOAT3)
            _set(geometry, "setIndexBuffer:", (c_void_p,), index_buffer.id)
            _set(geometry, "setIndexBufferOffset:", (c_size_t,), 0)
            _set(geometry, "setIndexType:", (c_size_t,), _INDEX_TYPE_UINT32)
            _set(geometry, "setTriangleCount:", (c_size_t,), triangles)
            array = ObjC.send_ptr(objc_class("NSArray"), "arrayWithObject:",
                                  (c_void_p,), geometry)
            if not array:
                raise RuntimeError("Metal could not build the geometry descriptor array")
            array = int(ObjC.retain(int(array)))
            _set(descriptor, "setGeometryDescriptors:", (c_void_p,), array)
            _set(descriptor, "setUsage:", (c_size_t,), _STRUCTURE_USAGE_REFIT)

            sizes = ObjC.struct_result(
                int(device_impl.id),
                "accelerationStructureSizesWithDescriptor:", 3,
                (c_void_p,), descriptor)
            acceleration_size = int(sizes[0])
            build_scratch_size = int(sizes[1])
            if acceleration_size <= 0:
                raise RuntimeError(
                    "Metal accelerationStructureSizesWithDescriptor returned "
                    "a zero-sized structure")
            acceleration = ObjC.send_ptr(
                int(device_impl.id),
                "newAccelerationStructureWithSize:", (c_size_t,), acceleration_size)
            if not acceleration:
                raise RuntimeError("Metal could not create the acceleration structure")
            scratch = Buffer(context, size=max(build_scratch_size, 1))
            _queue, command_buffer = _command_buffer(context)
            encoder = ObjC.send_ptr(command_buffer,
                                    "accelerationStructureCommandEncoder")
            if not encoder:
                ObjC.release(command_buffer)
                raise RuntimeError("Metal could not create the acceleration encoder")
            ObjC.send(
                encoder,
                "buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:",
                (c_void_p, c_void_p, c_void_p, c_size_t), c_void_p,
                acceleration, descriptor, scratch.id, 0)
            ObjC.send(encoder, "endEncoding", (), c_void_p)
            _finish_command_buffer(command_buffer, "acceleration structure build")
            self.acceleration = int(acceleration)
            self.descriptor = int(descriptor)
            self.handle = self.acceleration
            acceleration = 0
            descriptor = 0
        finally:
            if array:
                ObjC.release(array)
            if geometry:
                ObjC.release(geometry)
            if acceleration:
                ObjC.release(acceleration)
            if descriptor:
                ObjC.release(descriptor)

    def refit(self, scene: Scene) -> None:
        if not self.handle:
            return
        ObjC = _objc()
        device_impl = self.device_obj
        vertex_buffer = self.vertex_buffer
        if device_impl is None or vertex_buffer is None:
            raise RuntimeError("Metal scene binding has no device or vertex buffer")
        vertices, indices, triangles = self._arrays(scene)
        if (triangles != self.triangle_count
                or int(vertices.shape[0]) != self.vertex_count):
            raise RuntimeError(
                "Metal acceleration structure refit received a scene whose triangle "
                "topology changed; a rebuild is required")
        context = device_impl.default_context
        host_ptr = vertex_buffer.host_ptr
        if host_ptr is None:
            raise RuntimeError("Metal vertex buffer has no host-visible storage")
        ctypes.memmove(int(host_ptr), int(vertices.ctypes.data), int(vertices.nbytes))
        from ..metal.oop.buffer import Buffer

        sizes = ObjC.struct_result(
            int(device_impl.id),
            "accelerationStructureSizesWithDescriptor:", 3,
            (c_void_p,), self.descriptor)
        refit_scratch_size = max(int(sizes[2]), 1)
        scratch = Buffer(context, size=refit_scratch_size)
        _queue, command_buffer = _command_buffer(context)
        encoder = ObjC.send_ptr(command_buffer,
                                "accelerationStructureCommandEncoder")
        if not encoder:
            ObjC.release(command_buffer)
            raise RuntimeError("Metal could not create the acceleration encoder")
        ObjC.send(
            encoder,
            "refitAccelerationStructure:descriptor:destination:scratchBuffer:"
            "scratchBufferOffset:",
            (c_void_p, c_void_p, c_void_p, c_void_p, c_size_t), c_void_p,
            self.acceleration, self.descriptor, self.acceleration, scratch.id, 0)
        ObjC.send(encoder, "endEncoding", (), c_void_p)
        _finish_command_buffer(command_buffer, "acceleration structure refit")

    def release(self, swallow: bool = False) -> None:
        if self.released:
            return
        self.released = True
        error: Optional[BaseException] = None
        ObjC = _objc()
        try:
            if self.acceleration:
                ObjC.release(self.acceleration)
            if self.descriptor:
                ObjC.release(self.descriptor)
        except BaseException as caught:  # noqa: BLE001
            error = caught
        self.acceleration = 0
        self.descriptor = 0
        self.vertex_buffer = None
        self.index_buffer = None
        self.handle = 0
        if error is not None and not swallow:
            raise error


def objc_class(name: str) -> int:
    return _objc().class_(name)


def scene_handle(scene: Scene, action: Action, backend: str,
                 device: object) -> int:
    """The Metal acceleration-structure handle for ``scene`` on ``device``."""
    if backend != "metal":
        return 0
    usable, _reason = available()
    if not usable:
        return 0
    existing = scene.binding(backend, device)
    if not isinstance(existing, MetalSceneBinding):
        existing = None
    if existing is None or action is Action.REBUILD:
        if existing is not None:
            existing.release(swallow=True)
        binding = MetalSceneBinding.build(scene, device)
        scene.set_binding(backend, device, binding)
        scene.reconciled(backend, device)
        return binding.handle
    if action is Action.REFIT:
        existing.refit(scene)
    scene.reconciled(backend, device)
    return existing.handle


def scene_binding(scene: Scene, backend: str,
                  device: object) -> Optional[MetalSceneBinding]:
    value = scene.binding(backend, device)
    return value if isinstance(value, MetalSceneBinding) else None


__all__ = ["MetalSceneBinding", "available", "reset_cache", "scene_binding",
           "scene_handle"]
