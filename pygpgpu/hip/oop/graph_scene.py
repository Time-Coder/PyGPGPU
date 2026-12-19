# The rt.Scene half of the HIP graph executor's per-node binding.
#
# A node kernel taking an `rt.Scene` declares the scene's flattened device parameters:
# scalars (the triangle count, the HIP RT handle, the primitive pack's function-table
# and descriptor addresses) and pointers (the triangle arrays, the pack's arrays).
# This module owns the two binding steps for them, split from `graph_exec.py` so that
# module stays inside the file-size budget:
#
# * `scene_scalar_source` -- the `("scene", scene_param)` marker a scalar slot carries
#   so the per-call fill reads its value from the node scene's flattening;
# * `bind_scene_pointer` -- the holder a scene-derived pointer parameter names, and
#   the binding table entry the per-call round re-points at the flattened bytes.
from __future__ import annotations

from ctypes import c_void_p, cast, pointer
from typing import Dict, List, Optional, Tuple

from ...graph.scene_binding import scene_device_name_of


def scene_scalar_source(node: object, name: str,
                        first_values: Tuple[object, ...]) -> Optional[object]:
    """The ``("scene", scene_param)`` fill marker for one scalar slot, or None.

    The per-call scalar fill reads a scene-derived scalar (the triangle count, the
    HIP RT handle `_rt_handle_<scene>`, a pack pointer) from the node scene's
    flattening this call -- the same dict the scene's pointers are uploaded from.
    """
    scene_param: Optional[str] = scene_device_name_of(name, node, first_values)
    if scene_param is None:
        return None
    return ("scene", scene_param)


class _NodeScenePointers:
    """The scene-derived pointer parameters one node binding carries.

    The executor's `_kernel_binding` records each one in the binding's
    `scene_order`/`scene_names` (for the per-call upload) and in `array_order` (the
    launch's positional walk counts every non-scalar pointer), and appends the
    holder to `pointers`/`kernel_params` -- all of that is what this helper does.
    """

    __slots__ = ()

    @staticmethod
    def bind(binding: object, node: object, name: str,
             first_values: Tuple[object, ...], kernel_params: List[c_void_p]) -> bool:
        """Record ``name`` as a scene-derived pointer on ``binding``; False if not one."""
        scene_param: Optional[str] = scene_device_name_of(name, node, first_values)
        if scene_param is None:
            return False
        holder: object = pointer(c_void_p(0))
        binding.array_pointers[name] = holder  # ty: ignore[unresolved-attribute]
        binding.pointers = list(binding.pointers) + [holder]  # ty: ignore[unresolved-attribute]
        kernel_params.append(cast(holder, c_void_p))
        binding.scene_order.append((name, scene_param,  # ty: ignore[unresolved-attribute]
                                    node.arg_params[scene_param]))  # ty: ignore[unresolved-attribute]
        binding.scene_names.add(name)  # ty: ignore[unresolved-attribute]
        binding.array_order.append((name, None))  # ty: ignore[unresolved-attribute]
        return True


def scene_match_pointers(node: object, first_values: Tuple[object, ...],
                         device: object) -> Dict[str, List[str]]:
    """The scene pointer names `scene_pointers_of` answers for the HIP match."""
    from ...graph.scene_node import scene_pointers_of

    return scene_pointers_of(node, first_values, "hip", device)  # ty: ignore[invalid-argument-type]


def bind_scene_pointer(binding: object, node: object, name: str,
                       first_values: Tuple[object, ...],
                       kernel_params: List[c_void_p]) -> bool:
    """Record ``name`` as a scene-derived pointer on ``binding``; False if not one."""
    return _NodeScenePointers.bind(binding, node, name, first_values, kernel_params)


__all__ = ["_NodeScenePointers", "bind_scene_pointer", "scene_match_pointers",
           "scene_scalar_source"]
