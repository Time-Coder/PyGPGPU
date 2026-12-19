"""The unified ray-tracing layer for handwritten ``kernel_import`` sources.

A handwritten ``.cl`` / ``.cu`` / ``.hip`` / ``.metal`` file has no Python AST, so the
generated-kernel translator's scene flattening cannot be involved -- and does not need
to be. The scene is flattened on the HOST, by the same function a ``@kernel`` launch
uses, and the source reads exactly what that function names:

``trace(scene, origin, direction[, tmin[, tmax]])`` and the shadow spelling
``trace_any(...)`` are **not** Python functions here. The kernel declares its scene
parameter as the flattened device parameters and calls the traversal helper:

* the helper name is fixed per backend and is the one the package's own generated
  kernels call: ``__pygpgpu_rt_trace`` (CUDA linear loop), ``__pygpgpu_rt_trace_hiprt``
  (HIP RT) or ``__pygpgpu_rt_trace_metal`` (Metal Ray Tracing);

* a scene ``scene`` is declared, in the source's own parameter list, as the parameters
  ``_rt_vertices_scene`` / ``_rt_indices_scene`` / ``_rt_instances_scene`` /
  ``_rt_count_scene`` (plus ``_rt_handle_scene`` on HIP and Metal, the acceleration
  structure the host builds) -- the exact names and order ``flatten_scene_arguments``
  produces and the Python wrapper expands a passed ``rt.Scene`` into;

* the hit record is whatever the source fills: the helper writes through the record's
  own fields (``&record.t``, ``record.position``, ...) exactly like the Hit record the
  ``@kernel`` translator declares, and the meaning of every field is the frozen Hit
  contract (a miss is ``hit == 0``, ``t == inf``, ids ``0xFFFFFFFF``);

* ray windows are the helper's own: pass ``tmin`` / ``tmax`` (the same inclusive window
  the builtins use); a ``Ray`` value is ``{origin, direction, tmin, tmax}`` and its
  fields are passed as the helper's six ray arguments, or forwarded by a float3 pair.

The Python wrapper finds such a scene in the kernel's DECLARATION -- a parameter
named ``_rt_vertices_<scene>`` -- and maps the three trailing scene parameters
(``_rt_indices_``, ``_rt_instances_``, ``_rt_count_``, the handle) back to the
``rt.Scene`` argument the caller passes, so the stub and the call both stay the
readable ``f(out, scene, rays)``.

Custom ``rt.Prim`` geometry has no handwritten path: the callbacks are Python and only
the generated-kernel path compiles them into a module, so a scene with primitives is
refused at the call boundary with that reason. OpenCL has no traversal at all and is
refused by name.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple



from ..kernel.device_builtins.rt import (
    HIPRT_HELPER,
    METAL_HELPER,
    TRACE_HELPER,
    hiprt_trace_source,
    metal_trace_source,
    trace_source,
)

#: The helper name each backend's module carries (None for OpenCL: no traversal).
HELPER_NAME: Dict[str, Optional[str]] = {
    "cuda": TRACE_HELPER,
    "hip": HIPRT_HELPER,
    "metal": METAL_HELPER,
    "opencl": None,
}

#: The flattened parameter suffixes one scene parameter ``name`` carries, in order:
#: ``(suffix, role)``. The handle exists on HIP (the HIP RT scene) and Metal (the
#: acceleration structure); CUDA's linear traversal needs none.
_SCENE_TAIL: Tuple[str, ...] = ("indices", "instances", "count", "handle")

_HANDLE_BACKENDS: Tuple[str, ...] = ("hip", "metal")

#: The scene's device parameters, as a stub or an error message names them.
def scene_parameters(name: str, backend: str) -> List[str]:
    """The device parameters one handwritten scene ``name`` declares, in order."""
    prefixes = ["vertices", "indices", "instances", "count"]
    if backend in _HANDLE_BACKENDS:
        prefixes.append("handle")
    return [f"_rt_{prefix}_{name}" for prefix in prefixes]


def trace_parameters(name: str) -> Tuple[str, ...]:
    """The flattened names every backend's source declares for scene ``name``."""
    return tuple(scene_parameters(name, "hip")[:3] + ["_rt_count_" + name])


def helper_name(backend: str) -> Optional[str]:
    """The traversal helper's name for ``backend``, or None when it has no traversal."""
    return HELPER_NAME.get(backend)


def trace_layer_source(backend: str) -> Optional[str]:
    """The helper definition a handwritten source's module needs, or None.

    One blank-line-free block, the very text the generated kernels emit (see
    ``kernel/device_builtins/rt.py``); the compiler imports nothing extra for CUDA
    and OpenCL, and HIP's ``hiprt`` substring activates its own include/bitcode path.
    """
    if backend == "cuda":
        return trace_source("cuda")
    if backend == "hip":
        return hiprt_trace_source()
    if backend == "metal":
        return metal_trace_source()
    return None


# ---------- the declaration a handwritten source carries --------------------

class SceneDeclaration:
    """One handwritten scene parameter, recovered from a kernel's declaration.

    ``name`` is the scene's parameter name (``scene`` in ``_rt_vertices_scene``) -- the
    name the host flatten is keyed by. ``indices``, ``instances``, ``count`` and
    ``handle`` are the DECLARED parameters (name, type_str) that follow the vertex
    array; the wrapper maps a caller's ``rt.Scene`` argument onto them.
    """

    __slots__ = ("name", "vertices", "indices", "instances", "count", "handle")

    def __init__(self, name: str, vertices: Tuple[str, str], indices: Tuple[str, str],
                 instances: Tuple[str, str], count: Tuple[str, str],
                 handle: Optional[Tuple[str, str]]) -> None:
        self.name = name
        self.vertices = vertices
        self.indices = indices
        self.instances = instances
        self.count = count
        self.handle = handle


def scene_of_type(type_str: str) -> Optional[str]:
    """The scene name a declared parameter type carries, if it declares one."""
    stripped: str = type_str.strip()
    if stripped == "rt.Scene":
        return "scene"
    return None


def declared_scenes(signature: "Tuple[Tuple[str, str], ...]",
                    backend: str) -> List[SceneDeclaration]:
    """The scene parameters one backend's kernel declaration names.

    A scene is recognized by its flattened names (``_rt_vertices_<scene>`` first or
    ``_rt_count_<scene>`` first): those names ARE the convention, so a source that
    spells them is a tracing source and one that does not is an ordinary handwritten
    kernel whose declaration is left exactly as it was.
    """
    by_name: Dict[str, Tuple[str, str]] = {name: (name, type_str)
                                           for name, type_str in signature}
    scenes: List[SceneDeclaration] = []
    seen: set = set()
    for name, _type_str in signature:
        if not name.startswith("_rt_vertices_"):
            continue
        scene: str = name[len("_rt_vertices_"):]
        if scene in seen:
            continue
        seen.add(scene)
        indices = by_name.get(f"_rt_indices_{scene}")
        instances = by_name.get(f"_rt_instances_{scene}")
        count = by_name.get(f"_rt_count_{scene}")
        if indices is None or instances is None or count is None:
            continue
        handle = by_name.get(f"_rt_handle_{scene}") if backend in _HANDLE_BACKENDS else None
        if backend in _HANDLE_BACKENDS and handle is None:
            continue
        scenes.append(SceneDeclaration(scene, by_name[name],
                                       indices, instances, count, handle))
    return scenes


def trace_names_in(body: str) -> List[str]:
    """The traversal helper names a source's text names (for the stub's re-export check).

    A source that calls ``__pygpgpu_rt_trace*`` / ``__pygpgpu_rt_trace_hiprt`` /
    ``__pygpgpu_rt_trace_metal`` uses the traversal layer; the names are listed so a
    diagnostic can name which helper a source expects.
    """
    found: List[str] = []
    for name in (TRACE_HELPER, HIPRT_HELPER, METAL_HELPER):
        if name in body and name not in found:
            found.append(name)
    return found


# ---------- what the wrapper does with a bound scene ------------------------

def expand_scene_arguments(backend: str, declaration: SceneDeclaration,
                           scene: object, device: object,
                           type_map: Optional[Dict[str, str]] = None
                           ) -> Tuple[List[object], List[object]]:
    """``(flattened values, pending scene states)`` for one handwritten scene argument.

    The values are exactly the ones ``flatten_scene_arguments`` produces (the same
    function, the same names, the same order the source declared), so a handwritten
    source and a generated kernel read the same scene bytes through the same helper.
    The scene is reconciled here (rebuild/refit on HIP, the handle on HIP and Metal):
    running the call IS the reconciliation, the same contract every other launch
    follows. A scene carrying custom ``rt.Prim`` geometry is refused: the callbacks
    are Python and only the generated-kernel path compiles them into a module.
    """
    from ..kernel.decorator.rt_scene import flatten_scene_arguments
    from ..rt.prim_manifest import scene_has_prims
    from ..rt.scene import Scene

    if not isinstance(scene, Scene):
        raise TypeError(
            f"the handwritten {backend} kernel takes scene '{declaration.name}', "
            f"which is declared as that scene's flattened device parameters; the "
            f"argument must be an rt.Scene, got {type(scene).__name__}")
    if scene_has_prims(scene):
        raise NotImplementedError(
            f"the handwritten {backend} kernel takes scene '{declaration.name}', "
            f"which carries custom rt.Prim geometry: custom primitives need their "
            f"Python callbacks compiled into the kernel's module, which a handwritten "
            f"source has no path for; pass a triangle scene, or launch the tracing "
            f"from a @kernel body")

    class _Shape:
        """The one attribute the flatten reads off a function: its parameter list."""

        def __init__(self, names: List[str]) -> None:
            code = type("Code", (), {"co_varnames": tuple(names),
                                     "co_argcount": len(names)})
            self.__code__ = code()

    shim = _Shape(["scene"])
    pending: List[object] = []
    values, names = flatten_scene_arguments(
        shim, "", [scene], backend, device, None, type_map, pending)  # ty: ignore[invalid-argument-type]
    return list(values), pending


__all__ = ["HELPER_NAME", "SceneDeclaration", "declared_scenes",
           "expand_scene_arguments", "helper_name", "scene_of_type",
           "scene_parameters", "trace_layer_source", "trace_names_in",
           "trace_parameters"]
