"""The OptiX traversal: a built pipeline, launched through the native half.

One ``OptixTracer`` owns what an ``optixLaunch`` needs -- the module, the two program
groups, the pipeline, the acceleration structure and the shader binding table -- and the
native library (``optix_native.cpp``) owns the OptiX host structures themselves. Python
generates the device program, compiles it to OptiX IR, and hands the IR plus the scene's
triangles to the native side.

The launch is one blocking ``optixLaunch`` followed by a context synchronize: a traced
kernel today is a whole-scene traversal, and the caller reads its output through the
parameter block, so returning before the device finished would hand back zeros.
"""
from __future__ import annotations

import ctypes
import os
import tempfile
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import optix_native
from .optix_codegen import compile_to_optix_ir


def available() -> Tuple[bool, str]:
    """Whether the OptiX RT backend can be used here, and the reason when it cannot."""
    from . import optix_probe

    if not optix_probe.sdk_include_dirs():
        return False, "no OptiX SDK headers (set OPTIX_PATH to the SDK root)"
    report = optix_probe.probe()
    if not report["usable"]:
        return False, f"the OptiX runtime answered {report.get('result_name')}"
    buildable, reason = optix_native.is_buildable()
    return bool(buildable), str(reason)


class OptixTracer:
    """A pipeline plus one scene's acceleration structure, ready to launch."""

    def __init__(self, source: Optional[str], triangles: Optional[np.ndarray],
                 launch_params_size: int,
                 device_context: Optional[int] = None, *,
                 ir: Optional[bytes] = None,
                 include_dirs: Optional[List[str]] = None,
                 scene_triangles: Optional[Sequence[np.ndarray]] = None,
                 callable_entries: Optional[Sequence[str]] = None) -> None:
        sources: List[np.ndarray] = []
        raw_scenes = list(scene_triangles) if scene_triangles is not None else (
            [triangles] if triangles is not None else [])
        if not raw_scenes:
            raise ValueError("an OptixTracer needs at least one scene's triangles")
        triangle_counts: List[int] = []
        for scene_index, triangles_array in enumerate(raw_scenes):
            vertices = np.ascontiguousarray(
                np.asarray(triangles_array, dtype=np.float32).reshape(-1, 3))
            if vertices.shape[0] % 3 != 0:
                raise ValueError(
                    f"scene {scene_index}'s vertices must be a multiple of three, got "
                    f"{vertices.shape[0]}")
            if vertices.shape[0] == 0:
                raise ValueError(f"scene {scene_index} has no triangles")
            sources.append(vertices)
            triangle_counts.append(int(vertices.shape[0] // 3))
        self.library = optix_native.load_library()
        self.launch_params_size = int(launch_params_size)
        self.scene_count = len(sources)
        self._triangle_counts = triangle_counts
        # Keep the per-scene arrays alive for the call; the concatenation is the host
        # pointer handed to the native build.
        self._scene_vertices = sources
        self._vertices = np.ascontiguousarray(np.concatenate(sources, axis=0), dtype=np.float32)
        self.triangle_count = triangle_counts[0]
        self._handle: Optional[int] = None

        if ir is None:
            if source is None:
                raise ValueError("an OptixTracer needs either a program source or its IR")
            ir = self._compile(source, include_dirs)
        else:
            # The caller already compiled this program; only the pipeline and BVH are new,
            # which is what lets a scene rebuild reuse one kernel's own IR.
            ir = bytes(ir)
        counts = np.ascontiguousarray(triangle_counts, dtype=np.uint64)
        pointer = self._vertices.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        count_ptr = counts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        entries: List[str] = [str(entry) for entry in (callable_entries or ())]
        self.callable_entries = entries
        entry_array = ((ctypes.c_char_p * len(entries))(
            *(entry.encode("utf-8") for entry in entries)) if entries else None)
        handle = self.library.pygpgpu_optix_create_scenes(
            ctypes.c_uint64(device_context or 0), ir, ctypes.c_uint64(len(ir)),
            ctypes.c_uint32(self.launch_params_size), ctypes.c_uint32(self.scene_count),
            pointer, count_ptr,
            (ctypes.cast(entry_array, ctypes.POINTER(ctypes.c_char_p))
             if entry_array is not None else ctypes.POINTER(ctypes.c_char_p)()),
            ctypes.c_uint32(len(entries)))
        if not handle:
            raise RuntimeError(self._error("the OptiX pipeline did not build"))
        self._handle = handle

    def _compile(self, source: str, include_dirs: Optional[List[str]] = None) -> bytes:
        """Compile the device program to OptiX IR and read the bytes back."""
        with tempfile.TemporaryDirectory(prefix="pygpgpu_optix_") as scratch:
            ir_path = os.path.join(scratch, "program.optixir")
            compile_to_optix_ir(source, ir_path, include_dirs=include_dirs)
            with open(ir_path, "rb") as handle:
                return handle.read()

    def _error(self, prefix: str) -> str:
        detail = self.library.pygpgpu_optix_error()
        text = detail.decode("utf-8", "replace") if detail else ""
        return f"{prefix}: {text}" if text else prefix

    def traversable_at(self, scene: int) -> int:
        """The traversable handle for scene ``scene``."""
        self._require_live()
        return int(self.library.pygpgpu_optix_traversable_at(self._handle,
                                                             ctypes.c_uint32(scene)))

    @property
    def traversable(self) -> int:
        """The traversable handle scene 0's generated program traces through."""
        return self.traversable_at(0)

    def triangle_count_built_at(self, scene: int) -> int:
        self._require_live()
        return int(self.library.pygpgpu_optix_triangle_count_at(self._handle,
                                                                ctypes.c_uint32(scene)))

    @property
    def triangle_count_built(self) -> int:
        return self.triangle_count_built_at(0)

    def vertices_at(self, scene: int) -> int:
        """The device address of scene ``scene``'s world-space vertex list."""
        self._require_live()
        return int(self.library.pygpgpu_optix_vertices_at(self._handle,
                                                          ctypes.c_uint32(scene)))

    @property
    def vertices(self) -> int:
        return self.vertices_at(0)

    def launch(self, params: bytes, width: int = 1) -> None:
        """Copy the parameter block and run the raygen over ``width`` work items."""
        self._require_live()
        if len(params) != self.launch_params_size:
            raise ValueError(
                f"the launch parameter block is {self.launch_params_size} bytes, got "
                f"{len(params)}")
        block = ctypes.create_string_buffer(params, max(len(params), 1))
        code = self.library.pygpgpu_optix_launch(
            self._handle, ctypes.cast(block, ctypes.c_void_p), ctypes.c_uint32(len(params)),
            ctypes.c_uint32(int(width)))
        if code != 0:
            raise RuntimeError(self._error("optixLaunch failed"))

    def release(self) -> None:
        """Drop the pipeline and its device buffers."""
        if self._handle is not None:
            self.library.pygpgpu_optix_destroy(self._handle)
            self._handle = None

    def _require_live(self) -> None:
        if self._handle is None:
            raise RuntimeError("this OptixTracer has already been released")

    def __enter__(self) -> "OptixTracer":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()

    def __del__(self) -> None:
        # A tracer that was never released still owns the pipeline; the finalizer is the
        # backstop for the tests and the interactive use, where `with` is not always used.
        try:
            self.release()
        except Exception:      # noqa: BLE001 - a finalizer must not raise
            pass


__all__ = ["OptixTracer", "available"]
