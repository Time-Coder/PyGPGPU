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
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import optix_ir_cache, optix_native
from .optix_codegen import DEFAULT_ARCH, compile_to_optix_ir

_DEFAULT_COMPILE_TO_OPTIX_IR = compile_to_optix_ir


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


class _CustomHost:
    """The concatenated custom-primitive GPU inputs held during one native build."""

    __slots__ = ("total", "arrays", "kind")

    def __init__(self, total: int, arrays: "Dict[str, np.ndarray]",
                 kind: "Callable[[str], ctypes.c_void_p]") -> None:
        self.total = total
        self.arrays = arrays
        self.kind = kind


def _custom_arrays(custom_scenes: "Optional[Sequence[Optional[Tuple[np.ndarray, np.ndarray, int]]]]",
                   scene_count: int) -> _CustomHost:
    """Concatenate per-scene ``(bounds, class_ids, class_count)`` into GPU inputs."""
    bounds: List[np.ndarray] = []
    counts: List[int] = []
    class_ids: List[np.ndarray] = []
    class_counts: List[int] = []
    for scene in range(scene_count):
        entry = (custom_scenes[scene]
                 if custom_scenes is not None and scene < len(custom_scenes) else None)
        if entry is None:
            bounds.append(np.zeros((0, 6), np.float32))
            counts.append(0)
            class_ids.append(np.zeros((0,), np.uint32))
            class_counts.append(0)
            continue
        scene_bounds, scene_classes, scene_class_count = entry
        aabbs = np.ascontiguousarray(scene_bounds, dtype=np.float32).reshape(-1, 6)
        ids = np.ascontiguousarray(scene_classes, dtype=np.uint32).reshape(-1)
        if aabbs.shape[0] != ids.shape[0]:
            raise ValueError(
                f"scene {scene}'s custom primitive bounds ({aabbs.shape[0]}) and class "
                f"ids ({ids.shape[0]}) disagree")
        bounds.append(aabbs)
        counts.append(int(aabbs.shape[0]))
        class_ids.append(ids)
        class_counts.append(int(scene_class_count))
    total = int(sum(class_counts))
    if total == 0:
        def empty_pointer(name: str) -> ctypes.c_void_p:
            return ctypes.c_void_p()
        return _CustomHost(0, {}, empty_pointer)
    flat_bounds = np.ascontiguousarray(np.concatenate(bounds, axis=0), dtype=np.float32)
    flat_ids = np.ascontiguousarray(np.concatenate(class_ids), dtype=np.uint32)
    count_array = np.ascontiguousarray(counts, dtype=np.uint32)
    class_array = np.ascontiguousarray(class_counts, dtype=np.uint32)
    arrays: Dict[str, np.ndarray] = {
        "bounds": flat_bounds, "counts": count_array, "class_ids": flat_ids,
        "class_counts": class_array,
    }

    def pointer(name: str) -> ctypes.c_void_p:
        array = arrays.get(name)
        if array is None or array.size == 0:
            return ctypes.c_void_p()
        return array.ctypes.data_as(ctypes.c_void_p)

    return _CustomHost(total, arrays, pointer)


class OptixTracer:
    """A pipeline plus one scene's acceleration structure, ready to launch."""

    def __init__(self, source: Optional[str], triangles: Optional[np.ndarray],
                 launch_params_size: int,
                 device_context: Optional[int] = None, *,
                 ir: Optional[bytes] = None,
                 include_dirs: Optional[List[str]] = None,
                 scene_triangles: Optional[Sequence[np.ndarray]] = None,
                 callable_entries: Optional[Sequence[str]] = None,
                 custom_scenes: Optional[Sequence[Optional[Tuple[np.ndarray, np.ndarray, int]]]] = None,
                 adopted_vertices: Optional[Sequence[int]] = None,
                 arch: str = DEFAULT_ARCH,
                 include_dir: Optional[str] = None) -> None:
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
        # ``adopted_vertices[scene]`` names device memory already holding that scene's
        # world-space vertices: its structure is built on that buffer and nothing is
        # uploaded for it (zero, the default, uploads the host array). The caller keeps
        # the buffer alive for as long as the tracer lives.
        self.scene_count = len(sources)
        self._triangle_counts = triangle_counts
        # Keep the per-scene arrays alive for the call; the concatenation is the host
        # pointer handed to the native build.
        self._scene_vertices = sources
        self._vertices = np.ascontiguousarray(np.concatenate(sources, axis=0), dtype=np.float32)
        self.triangle_count = triangle_counts[0]
        self._handle: Optional[int] = None
        custom_host = _custom_arrays(custom_scenes, len(sources))
        self._custom_host = custom_host

        if ir is None:
            if source is None:
                raise ValueError("an OptixTracer needs either a program source or its IR")
            if arch == DEFAULT_ARCH and include_dir is None:
                ir = self._compile(source, include_dirs)
            else:
                ir = self._compile(source, include_dirs, arch=arch, include_dir=include_dir)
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
        prim_kind = custom_host.kind
        adopted = np.ascontiguousarray(
            [int(address) for address in (adopted_vertices or (0,) * self.scene_count)],
            dtype=np.uint64)
        if len(adopted) != self.scene_count:
            raise ValueError(
                f"{len(adopted)} adopted vertex buffers were named for "
                f"{self.scene_count} scenes")
        create = (self.library.pygpgpu_optix_create_scenes_adopt
                  if np.any(adopted) else self.library.pygpgpu_optix_create_scenes)
        adopt_ptr = (adopted.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
                     if np.any(adopted) else None)
        handle = create(
            ctypes.c_uint64(device_context or 0), ir, ctypes.c_uint64(len(ir)),
            ctypes.c_uint32(self.launch_params_size), ctypes.c_uint32(self.scene_count),
            pointer, count_ptr,
            (ctypes.cast(entry_array, ctypes.POINTER(ctypes.c_char_p))
             if entry_array is not None else ctypes.POINTER(ctypes.c_char_p)()),
            ctypes.c_uint32(len(entries)),
            prim_kind("bounds"),
            prim_kind("counts"),
            prim_kind("class_ids"),
            prim_kind("class_counts"),
            ctypes.c_uint32(custom_host.total),
            adopt_ptr)
        if not handle:
            raise RuntimeError(self._error("the OptiX pipeline did not build"))
        self._handle = handle

    def _compile(self, source: str, include_dirs: Optional[List[str]] = None,
                 arch: str = DEFAULT_ARCH,
                 include_dir: Optional[str] = None) -> bytes:
        """Return this program's verified OptiX IR from the shared persistent cache."""
        # Honour monkeypatching of either optix_tracer.compile_to_optix_ir or
        # optix_codegen.compile_to_optix_ir (the cache resolves codegen's lazily).
        compiler = (compile_to_optix_ir
                    if compile_to_optix_ir is not _DEFAULT_COMPILE_TO_OPTIX_IR else None)
        return optix_ir_cache.cached_optix_ir(
            source, include_dirs=include_dirs, include_dir=include_dir, arch=arch,
            compile_fn=compiler)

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

    def custom_traversable_at(self, scene: int) -> int:
        """The custom-primitive GAS handle for scene ``scene`` (0 when none)."""
        self._require_live()
        return int(self.library.pygpgpu_optix_custom_traversable_at(
            self._handle, ctypes.c_uint32(scene)))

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
