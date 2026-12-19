# The rt.Scene arguments of a graph node: what a scene parameter becomes on the
# device, and what the executor cache keys a scene on.
#
# A node kernel taking an ``rt.Scene`` never sees the object. The launch flattens it
# into the device parameters the traversal reads (``kernel/decorator/rt_scene.py``) --
# the triangle arrays, a HIP/Metal handle, a custom-primitive pack -- and a graph node
# has to bind exactly those, in the compiled kernel's own parameter order. Everything
# here is a pure function of a node and the call's values, so the CUDA and HIP executors
# share it the way they share `bindings.py`.
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from typing_extensions import Protocol

import numpy as np

from ..rt.prim_manifest import ScenePrimManifest, prim_parameter_names
from ..rt.scene import Scene
from ..rt.triangles import Triangles
from .plan import GraphPlan, GraphNode
from ..kernel.device_builtins.rt import (
    scene_functable_parameter_name,
    scene_handle_parameter_name,
    scene_parameter_names,
    scene_prim_desc_parameter_name,
)

#: The pointer parameters every scene carries, in the order the flatten emits them.
_SCENE_POINTERS: Tuple[str, str, str] = ("vertices", "indices", "instances")

_PRIM_PREFIX = "_rt_prim_"


def is_scene(value: object) -> bool:
    """Whether a graph parameter value is a scene."""
    return isinstance(value, Scene)


class _GraphContext(Protocol):
    """The one context method a scene round calls: a graph-lifetime device buffer."""

    def create_buffer(self, nbytes: int) -> "_GraphBuffer": ...


class _GraphBuffer(Protocol):
    """The one buffer method a scene round calls: upload bytes on the launch stream."""

    id: object

    def set_data(self, stream: object, data: np.ndarray) -> None: ...


class _GraphSceneMixin:
    """The ``rt.Scene`` node arguments of a graph executor's per-call round.

    Composed by the CUDA and HIP executors beside ``_GraphGnpMixin``. A scene's
    device parameters are of two kinds: scalars (the triangle count, the HIP
    handle, the pack's function-table and descriptor pointers), which every
    call fills from a fresh flattening of the node's scene, and pointers (the
    triangle arrays and the pack's arrays), which every call uploads into a
    graph-lifetime buffer of the executor's own -- or, when the flattened array
    is a device-resident ``pygpgpu.numpy`` array, binds through the array's own
    buffer with no copy. The host state is declared here as annotations, the
    pattern the executor mixins established.
    """

    context: _GraphContext
    _stream: object
    plan: GraphPlan
    _scene_buffers: Dict[Tuple[int, str], Tuple[_GraphBuffer, int]]

    def _gnp_upload_target(self) -> Tuple[str, object]:
        raise NotImplementedError  # the executor's own (backend, device)

    def _upload(self, pointer_slot: object, value: object,
                graph_index: Optional[int] = None) -> None:
        """The executor's gnp-aware upload (`_GraphGnpMixin._upload`, which wins the
        MRO: the executors compose `_GraphGnpMixin` before this mixin)."""
        raise NotImplementedError

    def _init_scenes(self) -> None:
        self._scene_buffers: Dict[Tuple[int, str], Tuple[_GraphBuffer, int]] = {}
        self._scene_cache: Dict[Tuple[int, str], Dict[str, object]] = {}
        self._scene_pending: List[object] = []

    def _reset_scene_round(self) -> None:
        """Start a call's scene round: one flattening per (graph parameter, name)."""
        self._scene_cache = {}
        self._scene_pending = []

    def _commit_scene_round(self) -> None:
        """Adopt the scenes' reconciled state once the launch was enqueued."""
        from ..kernel.decorator.rt_scene import commit_scene_states

        commit_scene_states(self._scene_pending)

    def _scene_values(self, node: GraphNode, scene_param: str, graph_index: int,
                      values: object, instance: object) -> Dict[str, object]:
        """This call's flattened values of one node scene, by device parameter name.

        The flatten reconciles the scene first (a rebuild or refit is performed
        here, on HIP through the handle the node then carries), exactly as a
        plain launch does before it; the result is shared by every parameter
        the node derives from the scene.
        """
        from .warmup import node_positional_values  # noqa: PLC0415 (import cycle)

        key: Tuple[int, str] = (graph_index, scene_param)
        cached: Optional[Dict[str, object]] = self._scene_cache.get(key)
        if cached is None:
            positional: List[object] = node_positional_values(
                node, tuple(values), instance, self.plan)  # ty: ignore[invalid-argument-type]
            backend, device = self._gnp_upload_target()
            type_map: Optional[Dict[str, str]] = getattr(
                getattr(node, "kernel", None), "_type_map", None)
            pending: List[object] = []
            cached, pending = flatten_node_scenes(
                node, positional, backend, device, type_map)
            self._scene_cache[key] = cached
            self._scene_pending.extend(pending)
        return cached

    def _scene_scalar(self, node: GraphNode, name: str, scene_param: str,
                      values: object, instance: object) -> object:
        """One scene-derived scalar's value this call."""
        graph_index: int = node.arg_params[scene_param]
        return self._scene_values(node, scene_param, graph_index, values,
                                  instance)[name]

    def _upload_scene_round(self, node: GraphNode, binding: object,
                            values: object, instance: object) -> None:
        """Upload every scene-derived pointer of one node before the launch."""
        for name, scene_param, graph_index in binding.scene_order:  # ty: ignore[unresolved-attribute]
            self._upload_scene(binding.array_pointers[name], node, name,  # ty: ignore[unresolved-attribute]
                               scene_param, graph_index, values, instance)

    def _upload_scene(self, holder: object, node: GraphNode, name: str, scene_param: str,
                      graph_index: int, values: object, instance: object) -> None:
        """Point one scene-derived pointer parameter at this call's bytes.

        A device-resident array binds through its own buffer (nothing travels
        when it is already current on this device); anything else is copied
        into a graph-lifetime buffer the executor owns, sized the first time
        the parameter is filled. The executor cache keys the scene on its
        triangle and primitive counts, so a later call's array always fits the
        buffer the first call sized -- a mismatch is a wiring error, named.
        """
        from .. import numpy as gnp

        value: object = self._scene_values(node, scene_param, graph_index, values,
                                           instance)[name]
        if isinstance(value, gnp.ndarray):
            self._upload(holder, value, None)
            return
        host: np.ndarray = np.ascontiguousarray(np.asarray(value))
        if host.nbytes == 0:
            host = np.zeros((1,), dtype=host.dtype)
        key: Tuple[int, str] = (graph_index, name)
        entry: Optional[Tuple[_GraphBuffer, int]] = self._scene_buffers.get(key)
        if entry is None:
            entry = (self.context.create_buffer(int(host.nbytes)), int(host.nbytes))
            self._scene_buffers[key] = entry
        elif entry[1] != int(host.nbytes):
            raise RuntimeError(
                f"the graph node '{getattr(node, 'name', '?')}' takes a scene whose "
                f"'{name}' array is {host.nbytes} bytes this call but "
                f"{entry[1]} when the graph was instantiated: "
                f"the scene's size changed without its signature")
        entry[0].set_data(self._stream, host)
        raw_id: object = entry[0].id
        address: int = int(str(getattr(raw_id, "value", raw_id)))
        holder[0] = address  # ty: ignore[invalid-assignment]


def scene_params_of(node: object, values: Tuple[object, ...]) -> Dict[str, int]:
    """The node's SCENE parameters: kernel parameter name -> graph parameter index."""
    found: Dict[str, int] = {}
    for kernel_param, graph_index in node.arg_params.items():  # ty: ignore[unresolved-attribute]
        if graph_index < len(values) and is_scene(values[graph_index]):
            found[kernel_param] = graph_index
    return found


def _is_prim_name(name: str, scene: str) -> bool:
    """Whether ``name`` is one of ``scene``'s custom-primitive pack parameters."""
    return name.startswith(_PRIM_PREFIX) and (
        f"_{scene}_" in name or name.endswith(f"_{scene}"))


def scene_device_names(node: object, values: Tuple[object, ...]) -> Dict[str, str]:
    """The node's scene-derived device parameters: device name -> kernel scene parameter.

    The fixed names are the flatten's own spellings; a custom-primitive pack names its
    parameters by the same scene suffix. A name is matched against the node's scene
    parameters only, so a kernel parameter that merely starts like one is untouched.
    """
    names: Dict[str, str] = {}
    for scene_param in scene_params_of(node, values):
        fixed = list(scene_parameter_names(scene_param))
        fixed.append(scene_handle_parameter_name(scene_param))
        fixed.append(scene_functable_parameter_name(scene_param))
        fixed.append(scene_prim_desc_parameter_name(scene_param))
        for name in fixed:
            names[name] = scene_param
    return names


def scene_device_name_of(name: str, node: object,
                         values: Tuple[object, ...]) -> Optional[str]:
    """The kernel scene parameter a device parameter was derived from, or None."""
    owner: Optional[str] = scene_device_names(node, values).get(name)
    if owner is not None:
        return owner
    for scene_param in scene_params_of(node, values):
        if _is_prim_name(name, scene_param):
            return scene_param
    return None


def scene_pointer_names(scene_param: str,
                        manifest: Optional[ScenePrimManifest]) -> List[str]:
    """The pointer parameters one scene parameter flattens to, in declaration order.

    The three triangle arrays always; a custom-primitive pack adds its arrays and
    per-class rows (its count is a scalar, so it is not in the answer).
    """
    names: List[str] = [f"_rt_{part}_{scene_param}" for part in _SCENE_POINTERS]
    if manifest is None:
        return names
    names.extend(name for name in prim_parameter_names(scene_param, manifest)
                 if name != f"{_PRIM_PREFIX}count_{scene_param}")
    return names


def scene_dtypes(scene_param: str) -> Dict[str, "object"]:
    """The element dtype each flattened triangle array must declare."""
    import numpy as np

    return {
        f"_rt_vertices_{scene_param}": np.dtype(np.float32),
        f"_rt_indices_{scene_param}": np.dtype(np.uint32),
        f"_rt_instances_{scene_param}": np.dtype(np.uint32),
    }


def scene_manifest_of(scene: Scene, scene_param: str,
                      backend: str, device: object,
                      type_map: Optional[Dict[str, str]]) -> Optional[ScenePrimManifest]:
    """The compile manifest of ``scene``'s custom primitives, or None when it has none.

    Read through the same packing a launch performs, on the scene's own cached pack, so
    the answer is the manifest the kernel's compiled entry was keyed by -- nothing is
    built or stored here.
    """
    from ..rt import prim_pack
    from ..rt.reconcile import Action

    if not prim_pack.scene_has_prims(scene):
        return None
    previous = scene.prim_pack(backend, device, type_map)
    if not isinstance(previous, prim_pack.ScenePrimPack):
        previous = None
    # `NONE` keeps the scene's own pack when nothing changed (the cheap path); a scene
    # never packed on this device builds one here and the launch stores its own.
    pack = prim_pack.build_prim_pack(scene, backend, Action.NONE, previous, type_map)
    if pack.manifest is None or not pack.manifest.classes:
        return None
    return prim_pack.with_scene_manifest(pack, scene_param)


def scene_signature(scene: Scene, backend: str) -> str:
    """What a graph executor freezes about a scene, for its cache key.

    A graph sizes device buffers and binds a compiled parameter layout when it is
    instantiated, so the key carries what would invalidate either: the triangle count
    (the triangle buffers' size), the primitive count (the pack buffers' size) and the
    primitive classes with their callback sources (the pack's parameter layout, and the
    kernel's own compile identity). What it deliberately leaves out is everything a
    per-call refresh handles -- vertex contents, transforms, instance ids, dirty flags:
    the launch re-flattens the scene before every graph call and reconciles it there.
    """
    from ..rt.prim_pack import _entries_of, _method_function, _source_digest

    triangles = 0
    for instance in scene:
        if instance.geometry_prims() is None:
            geometry = instance.geometry
            if isinstance(geometry, Triangles):
                triangles += int(geometry.triangle_count)
    classes: List[str] = []
    seen: set = set()
    prims = _entries_of(scene)
    for prim, _instance, _position, _prim_id, _instance_id in prims:
        cls = type(prim)
        key = (cls, getattr(prim, "intersect", None), getattr(prim, "any_hit", None))
        if key in seen:
            continue
        seen.add(key)
        intersect, _iself = _method_function(prim, "intersect", cls)
        any_hit, _aself = _method_function(prim, "any_hit", cls)
        classes.append("|".join([f"{cls.__module__}.{cls.__qualname__}",
                                 _source_digest(intersect),
                                 _source_digest(any_hit), backend]))
    return f"Scene|triangles={triangles}|prims={len(prims)}|{'||'.join(classes)}"


def flatten_node_scenes(node: object, positional: List[object], backend: str,
                        device: object, type_map: Optional[Dict[str, str]]
                        ) -> Tuple[Dict[str, object], List[object]]:
    """``(device name -> value, pending scene states)`` for one node's scene arguments.

    The per-call twin of the plain launch's flatten: it reconciles every scene the node
    takes (rebuilding or refitting what changed, on HIP and Metal building the handle)
    and answers the values the node's scene-derived device parameters carry THIS call.
    The pending states are the caller's to commit once the launch has succeeded
    (``rt_scene.commit_scene_states``).
    """
    from ..kernel.decorator.rt_scene import flatten_scene_arguments

    kernel: object = node.kernel  # ty: ignore[unresolved-attribute]
    pending: List[object] = []
    values, names = flatten_scene_arguments(
        getattr(kernel, "raw_func", None), getattr(kernel, "_self_param", ""),
        list(positional), backend, device, None, type_map, pending)
    return dict(zip(names, values)), pending


__all__ = ["flatten_node_scenes", "is_scene", "scene_device_name_of",
           "scene_device_names", "scene_dtypes", "scene_manifest_of",
           "scene_params_of", "scene_pointer_names", "scene_signature"]
