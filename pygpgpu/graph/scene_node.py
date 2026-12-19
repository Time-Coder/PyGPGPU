# The graph-side helpers a scene-bearing node needs, split out of
# `warmup.py` so that module stays inside the file-size budget.
#
# A node kernel that takes an `rt.Scene` is one kernel parameter that the
# launch flattens into the traversal's own device parameters. These helpers
# answer, for one node and one call's values: what its positional arguments
# are, which device pointer names each scene parameter produces (read from the
# scene's primitive manifest), and whether the backend can run it at all --
# OpenCL has no traversal, and the Metal graph executor has no scene binding.
from __future__ import annotations

import inspect
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..kernel import PyKernel
from .plan import CreatedBuffer, GraphNode, GraphPlan
from .scene_binding import (
    scene_manifest_of,
    scene_params_of,
    scene_pointer_names,
)
from .vet import _positional_params

#: Why a graph node's ``trace`` calls never run on OptiX (recorded on the node).
GRAPH_NODE_OPTIX_REASON = (
    "a @graph node is launched as an ordinary CUDA kernel inside a CUDA graph, and "
    "optixLaunch cannot be captured by one: the node's trace calls run the linear "
    "CUDA traversal")


def node_positional_values(node: GraphNode, bound: Tuple[object, ...],
                           instance: object, plan: GraphPlan) -> List[object]:
    """One node's positional argument values, in its kernel's declaration order.

    A mapped graph parameter takes the call's value, a build-time scalar the plan
    snapshotted, an omitted scalar its default, a body creation a fresh array of the
    plan's frozen shape (the oracle's own spelling), and a receiver member the
    instance's value. A method kernel's receiver parameter is absent (the INSTANCE
    supplies it). The warm-up compiles with these and records them on the node; the
    executors rebuild them per call to flatten the node's scenes.
    """
    kernel: PyKernel = node.kernel
    signature_parameters = inspect.signature(kernel.raw_func).parameters
    created_by_name: Dict[str, object] = {created.name: created for created in plan.created}
    values: List[object] = []
    for name in _positional_params(kernel.raw_func):
        if name == kernel._self_param:
            continue
        if name in node.arg_params:
            values.append(bound[node.arg_params[name]])
        elif name in node.arg_members:
            values.append(getattr(instance, node.arg_members[name]))
        elif name in node.arg_created:
            created_holder: object = created_by_name[node.arg_created[name]]
            assert isinstance(created_holder, CreatedBuffer)
            values.append(np.zeros(created_holder.shape, dtype=created_holder.dtype))
        elif name in node.arg_consts:
            values.append(node.arg_consts[name])
        else:
            values.append(signature_parameters[name].default)
    return values


def scene_pointers_of(node: GraphNode, values: Tuple[object, ...], backend: str,
                      device: object) -> Dict[str, List[str]]:
    """Per node SCENE parameter, the pointer names its flattening declares.

    Read from each scene's primitive manifest on this device (the same packing a
    launch keys the kernel's compile by), so the layout match compares a compiled
    entry against exactly the parameters this scene produces.
    """
    type_map: Optional[Dict[str, str]] = getattr(node.kernel, "_type_map", None)
    pointers: Dict[str, List[str]] = {}
    for scene_param, graph_index in scene_params_of(node, values).items():
        scene_value: object = values[graph_index]
        manifest = scene_manifest_of(scene_value, scene_param, backend,  # ty: ignore[invalid-argument-type]
                                     device, type_map)
        pointers[scene_param] = scene_pointer_names(scene_param, manifest)
    return pointers


def refuse_and_name_scene_node(backend: str, node: GraphNode, scenes: Dict[str, int],
                               values: Tuple[object, ...],
                               device_keys: List[str]) -> Dict[str, List[str]]:
    """The scene pointers of a tracing node, after the backends without a graph
    traversal refused it by name.

    OpenCL has no ray traversal at all, and the Metal graph executor binds a node's
    arguments positionally -- a scene's flattened arrays and its acceleration-structure
    handle have no route through it -- so both refuse before anything is compiled for
    them. CUDA and HIP name the pointers and go on.
    """
    if not scenes:
        return {}
    kernel_name: str = node.kernel.raw_func.__name__  # ty: ignore[unresolved-attribute]
    if backend == "opencl":
        raise NotImplementedError(
            f"the graph node '{node.name}' launches '{kernel_name}', which takes an "
            f"rt.Scene, but the opencl backend has no ray traversal implementation: "
            f"trace on cuda or hip, or run the graph on the python backend for the "
            f"serial reference")
    if backend == "metal":
        raise NotImplementedError(
            f"the graph node '{node.name}' launches '{kernel_name}', which takes an "
            f"rt.Scene, and the metal graph executor cannot bind a scene's flattened "
            f"arguments yet: trace from a plain kernel launch on metal, or run the "
            f"graph on the python backend for the serial reference")
    from ..kernel.decorator.devices import _resolve_device

    device: object = _resolve_device(backend, device_keys[0])[0]
    return scene_pointers_of(node, values, backend, device)


__all__ = ["GRAPH_NODE_OPTIX_REASON", "node_positional_values",
           "refuse_and_name_scene_node", "scene_pointers_of"]
