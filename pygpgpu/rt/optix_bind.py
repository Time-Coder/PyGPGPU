"""Packing kernel arguments into the OptiX raygen ``Params`` block.

The generated raygen program reads its arguments from one ``__constant__ Params``
structure whose layout the ctypes mirror in ``optix_kernel_params`` reproduces byte for
byte. This module decides whether a call's runtime values can be packed into that block
and fills it -- pointers become device addresses, by-value vectors/complex/scalar fields
are written through their ctypes carriers. Every refusal names the argument and the shape
so a linear-CUDA fallback can record its reason in ``launch_meta['optix_reason']``.
"""
from __future__ import annotations

import ctypes
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .optix_kernel_params import _Field, _Schema, _Unsupported, schema_for
from .optix_memory import _Allocations, _alloc, prepare_array_copy, prepare_record_copy
from .scene import Scene


def _declarations_from_meta(meta: Dict[str, object],
                            phase_index: int = 0) -> Optional[List[str]]:
    if not isinstance(meta, dict) or not meta.get("optix_enabled"):
        return None
    phases = meta.get("optix_phase_declarations")
    raw: object = meta.get("optix_declarations")
    if isinstance(phases, list) and phases:
        if phase_index >= len(phases):
            return None
        raw = phases[phase_index]
    if not isinstance(raw, list):
        return None
    declarations: List[str] = []
    for item in raw:
        if not isinstance(item, str):
            return None
        declarations.append(item)
    return declarations


def _scene_count_from_meta(meta: Dict[str, object]) -> int:
    value = meta.get("optix_scene_count", 1)
    if isinstance(value, bool):
        return 1
    if isinstance(value, int):
        return max(value, 1)
    if isinstance(value, str):
        try:
            return max(int(value), 1)
        except ValueError:
            return 1
    return 1


def schema_from_meta(meta: Dict[str, object],
                     phase_index: int = 0) -> Tuple[Optional[_Schema], str]:
    declarations = _declarations_from_meta(meta, phase_index)
    if declarations is None:
        return None, "the compiled entry carries no OptiX program declarations"
    prim_classes: object = meta.get("optix_prim_scene_classes") or []
    prim_scene_count = sum(
        1 for value in prim_classes if isinstance(value, int) and value > 0) \
        if isinstance(prim_classes, list) else 0
    try:
        return schema_for(declarations, _scene_count_from_meta(meta),
                          prim_scene_count), ""
    except _Unsupported as error:
        return None, str(error)


def _scenes_of(scene_arguments: object) -> List[Tuple[str, Scene]]:
    if not isinstance(scene_arguments, list):
        return []
    scenes: List[Tuple[str, Scene]] = []
    for entry in scene_arguments:
        if not (isinstance(entry, tuple) and len(entry) == 2):
            return []
        name, scene = entry
        if not isinstance(name, str) or not isinstance(scene, Scene):
            return []
        scenes.append((name, scene))
    return scenes


def support_reason(meta: Dict[str, object], args: Sequence[object],
                   scene_arguments: object,
                   phase_index: int = 0) -> Tuple[bool, str]:
    """Whether this call's values can be packed for the compiled OptiX raygen."""
    if not isinstance(meta, dict) or not meta.get("optix_enabled"):
        return False, ""
    schema, error = schema_from_meta(meta, phase_index)
    if schema is None:
        return False, error
    if len(args) != len(schema.fields):
        return False, (f"the call has {len(args)} arguments but the OptiX program "
                       f"declares {len(schema.fields)}")
    scenes = _scenes_of(scene_arguments)
    scene_count = _scene_count_from_meta(meta)
    if len(scenes) != scene_count:
        return False, (f"the OptiX program was compiled for {scene_count} scene(s), got "
                       f"{len(scenes)}")
    for name, scene in scenes:
        if len(scene) == 0:
            return False, f"scene '{name}' is empty: OptiX needs at least one triangle"
    for field, value in zip(schema.fields, args):
        reason = _unsupported_value(field, value)
        if reason:
            return False, reason
    return True, ""


def _unsupported_value(field: _Field, value: object) -> str:
    if field.pointer:
        if isinstance(value, np.ndarray):
            return ""
        if isinstance(value, (ctypes.Structure, ctypes.Union, ctypes.Array)):
            return ""
        if isinstance(value, np.void):
            return (f"argument '{field.name}' is an np.void record scalar passed to a "
                    f"pointer parameter: it has no mutable storage for a read-back; pass "
                    f"a one-element structured numpy array instead")
        return (f"argument '{field.name}' is a pointer parameter but the value is "
                f"{type(value).__name__}, not a numpy array or ctypes record")
    if field.kind == "vector":
        if isinstance(value, np.void):
            names = value.dtype.names or ()
            if all(component in names for component in field.components):
                return ""
            return (f"argument '{field.name}' is a {field.ctype.__name__} vector but the "
                    f"record scalar has fields {names!r}, not {field.components!r}")
        if all(hasattr(value, component) for component in field.components):
            return ""
        return (f"argument '{field.name}' is a vector parameter but the value is "
                f"{type(value).__name__}, which has no {field.components} components")
    if field.kind == "image":
        if _is_image(value):
            return ""
        return (f"argument '{field.name}' is an image ({field.ctype.__name__}) parameter but "
                f"the value is {type(value).__name__}, not an Image")
    if field.kind == "complex":
        if isinstance(value, (complex, np.complexfloating)):
            return ""
        if isinstance(value, field.ctype):
            return ""
        return (f"argument '{field.name}' is a complex parameter but the value is "
                f"{type(value).__name__}")
    if not isinstance(value, (int, float, bool, np.number, np.bool_)):
        return (f"argument '{field.name}' is a scalar parameter but the value is "
                f"{type(value).__name__}")
    return ""


def _to_float(value: object) -> float:
    if isinstance(value, (int, float, np.integer, np.floating, bool, np.bool_)):
        return float(value)
    raise TypeError(
        f"expected a number for an OptiX scalar parameter, got {type(value).__name__}")


def _to_int(value: object) -> int:
    if isinstance(value, (int, float, np.integer, np.floating, bool, np.bool_)):
        return int(value)
    raise TypeError(
        f"expected an integer for an OptiX scalar parameter, got {type(value).__name__}")


def _set_vector(params: object, field: _Field, value: object) -> None:
    target = field.ctype()
    convert = _to_float if field.element_kind == "float" else _to_int
    for component in field.components:
        if isinstance(value, np.void):
            part: object = value[component]
        else:
            part = getattr(value, component)
        setattr(target, component, convert(part))
    setattr(params, field.name, target)


def _set_complex(params: object, field: _Field, value: object) -> None:
    target = field.ctype()
    if isinstance(value, field.ctype):
        setattr(target, "re", getattr(value, "re"))
        setattr(target, "im", getattr(value, "im"))
    elif isinstance(value, complex):
        setattr(target, "re", float(value.real))
        setattr(target, "im", float(value.imag))
    elif isinstance(value, np.complexfloating):
        number = complex(value)
        setattr(target, "re", float(number.real))
        setattr(target, "im", float(number.imag))
    else:
        raise TypeError(
            f"expected a complex number for OptiX complex parameter '{field.name}', "
            f"got {type(value).__name__}")
    setattr(params, field.name, target)


def _is_image(value: object) -> bool:
    from ..image import Image

    return isinstance(value, Image)


def _set_image(params: object, field: _Field, value: object) -> None:
    """Bind an Image argument to a CUDA texture/surface handle for the act."""
    from ..image import Image
    from ..kernel.decorator.images import _check_image_address

    if not isinstance(value, Image):
        raise TypeError(
            f"argument '{field.name}' is an image parameter but the value is "
            f"{type(value).__name__}, not an Image")
    _check_image_address(value, "cuda")
    array, texture, surface = value.bind_cuda()
    handle = surface if field.element_kind == "surface" else texture
    raw = getattr(handle, "id", None)
    if raw is None:
        raise RuntimeError(f"CUDA image handle for '{field.name}' has no id")
    value_obj = getattr(raw, "value", raw)
    if not isinstance(value_obj, (int, np.integer)):
        raise TypeError(
            f"CUDA image handle for '{field.name}' is not an integer handle: "
            f"{type(value_obj).__name__}")
    handle_id = int(value_obj)
    setattr(value, "_last_backend", "cuda")
    setattr(params, field.name, ctypes.c_uint64(handle_id))


def set_scalar(params: object, field: _Field, value: object) -> None:
    """Write one by-value field into the Params structure."""
    if field.kind == "vector":
        _set_vector(params, field, value)
    elif field.kind == "complex":
        _set_complex(params, field, value)
    elif field.kind == "image":
        _set_image(params, field, value)
    elif field.kind == "float":
        setattr(params, field.name, _to_float(value))
    else:
        setattr(params, field.name, _to_int(value))


def bind_pointer(params: object, field: _Field, value: object,
                 pointer_flags: Dict[str, Tuple[bool, bool]],
                 allocations: _Allocations) -> None:
    """Allocate device storage for one pointer argument and set its Params field."""
    need_upload, need_readback = pointer_flags.get(field.name, (True, True))
    if isinstance(value, np.ndarray):
        nbytes = int(value.nbytes)
        address = _alloc(nbytes)
        copy = prepare_array_copy(value, address, need_readback, upload=need_upload)
        allocations.add(copy)
        setattr(params, field.name, address)
        return
    if isinstance(value, (ctypes.Structure, ctypes.Union, ctypes.Array)):
        nbytes = int(ctypes.sizeof(value))
        address = _alloc(nbytes)
        copy = prepare_record_copy(value, address, need_readback)
        allocations.add(copy)
        setattr(params, field.name, address)
        return
    raise RuntimeError(f"cannot bind argument '{field.name}' as an OptiX pointer")


def scene_field_groups(scene_name: str) -> Tuple[str, str, str, str]:
    """The four flattened array names one scene became on the device."""
    from ..kernel.device_builtins.rt import scene_parameter_names

    return scene_parameter_names(scene_name)


__all__ = [
    "bind_pointer",
    "schema_from_meta",
    "scene_field_groups",
    "set_scalar",
    "support_reason",
]
