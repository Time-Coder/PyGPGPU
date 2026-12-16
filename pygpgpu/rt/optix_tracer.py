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
from typing import Optional

import numpy as np

from . import optix_native
from .optix_codegen import compile_to_optix_ir


class OptixTracer:
    """A pipeline plus one scene's acceleration structure, ready to launch."""

    def __init__(self, source: str, triangles: np.ndarray, launch_params_size: int,
                 device_context: Optional[int] = None) -> None:
        vertices = np.ascontiguousarray(
            np.asarray(triangles, dtype=np.float32).reshape(-1, 3))
        if vertices.shape[0] % 3 != 0:
            raise ValueError(
                f"a scene's vertices must be a multiple of three, got {vertices.shape[0]}")
        self.library = optix_native.load_library()
        self.launch_params_size = int(launch_params_size)
        self.triangle_count = int(vertices.shape[0] // 3)
        self._vertices = vertices
        self._handle: Optional[int] = None

        ir = self._compile(source)
        pointer = vertices.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        handle = self.library.pygpgpu_optix_create(
            ctypes.c_uint64(device_context or 0), ir, ctypes.c_uint64(len(ir)), pointer,
            ctypes.c_uint64(vertices.shape[0]), ctypes.c_uint32(self.launch_params_size))
        if not handle:
            raise RuntimeError(self._error("the OptiX pipeline did not build"))
        self._handle = handle

    def _compile(self, source: str) -> bytes:
        """Compile the device program to OptiX IR and read the bytes back."""
        with tempfile.TemporaryDirectory(prefix="pygpgpu_optix_") as scratch:
            ir_path = os.path.join(scratch, "program.optixir")
            compile_to_optix_ir(source, ir_path)
            with open(ir_path, "rb") as handle:
                return handle.read()

    def _error(self, prefix: str) -> str:
        detail = self.library.pygpgpu_optix_error()
        text = detail.decode("utf-8", "replace") if detail else ""
        return f"{prefix}: {text}" if text else prefix

    @property
    def traversable(self) -> int:
        """The traversable handle the generated program traces through."""
        self._require_live()
        return int(self.library.pygpgpu_optix_traversable(self._handle))

    @property
    def triangle_count_built(self) -> int:
        self._require_live()
        return int(self.library.pygpgpu_optix_triangle_count(self._handle))

    @property
    def vertices(self) -> int:
        """The device address of the world-space vertex list the structure was built from.

        The closest-hit program reads it to answer the geometric normal in the oracle's own
        formula, so a hit record carries the same normal on both paths. It is the build's
        own buffer rather than a second upload, because two copies could drift.
        """
        self._require_live()
        return int(self.library.pygpgpu_optix_vertices(self._handle))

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


__all__ = ["OptixTracer"]
