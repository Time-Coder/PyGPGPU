"""Host-side packing and manifests for custom ``rt.Prim`` geometry.

A scene's custom primitives are packed into flat per-primitive arrays once per rebuild:
world-to-local inverse transforms and world-space bounds, class/instance/primitive ids,
one scalar-member structure row per primitive and class, and one per-primitive row per
ndarray attribute of the class.  The manifest records each primitive class and the
callback source digest; the manifest digest is folded into the kernel cache identity.
"""
from __future__ import annotations

import ctypes
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .instance import Instance, invert_instance_transform
from .prim import PrimLike, prim_dirty_epoch, validate_prim
from .prim_manifest import (
    ArrayAttrSpec, PrimClassSpec, ScenePrimManifest, ScenePrimPack,
    manifest_with_scene, pack_to_values, prim_manifest_digest,
    prim_parameter_names, prim_parameter_types, scene_has_prims,
    with_scene_manifest,
)
from .reconcile import Action
from .scene import Scene


def _method_function(value: object, method: str, owner: type) -> Tuple[Callable, str]:
    """The plain Python function behind a primitive's callback method."""
    import inspect

    attribute = getattr(value, method, None)
    if inspect.ismethod(attribute):
        function = attribute.__func__
        code = getattr(function, "__code__", None)
        if code is not None and code.co_argcount >= 2:
            return function, code.co_varnames[0]
        raise TypeError(
            f"custom primitive {owner.__name__}.{method} must take (self, ray)")
    if inspect.isfunction(attribute):
        class_attribute = getattr(owner, method, None)
        if class_attribute is attribute:
            code = getattr(attribute, "__code__", None)
            if code is not None and code.co_argcount >= 2:
                return attribute, code.co_varnames[0]
            raise TypeError(
                f"custom primitive {owner.__name__}.{method} must take (self, ray)")
    raise TypeError(
        f"custom primitive {owner.__name__}.{method} must be a plain Python method "
        f"defined on its class (not a callable object, lambda attribute, or builtin)")


def _source_digest(func: Callable) -> str:
    from ..kernel.source_paths.digest import code_digest

    code = getattr(func, "__code__", None)
    digest = code_digest(code) if code is not None else ""
    identity = f"{getattr(func, '__module__', '')}|{getattr(func, '__qualname__', '')}"
    return f"{identity}|{digest}"


def type_map_key(type_map: Optional[Dict[str, str]]) -> str:
    """The canonical cache key of a kernel's ``int=``/``float=`` device width mapping."""
    if not type_map:
        return ""
    return ",".join(f"{key}={type_map[key]}" for key in sorted(type_map))


def _vector_class_for(dtype: np.dtype, shape: Tuple[int, ...]) -> Optional[type]:
    if len(shape) != 1 or shape[0] not in (2, 3, 4):
        return None
    family = {
        "float32": "float", "float64": "double", "int32": "int",
        "uint32": "uint", "int16": "short", "uint16": "ushort",
        "int8": "char", "uint8": "uchar", "int64": "long", "uint64": "ulong",
    }.get(dtype.name)
    if family is None:
        return None
    from .. import vec_types

    return getattr(vec_types, f"{family}{shape[0]}", None)


def _array_value(value: object, attr: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.fields is not None or array.dtype.kind not in "biufc":
        raise TypeError(
            f"custom primitive attribute '{attr}' is a {array.dtype} array; only "
            f"real/integer/complex numeric arrays can be packed for device callbacks")
    if array.ndim == 0:
        raise TypeError(f"custom primitive attribute '{attr}' is a 0-d array")
    return array


def _classify_attr(value: object, attr: str, type_map: Optional[Dict[str, str]]
                   ) -> Tuple[str, object]:
    """Classify one attribute as scalar/vector ctype or a packed per-prim ndarray."""
    from ..kernel import objects

    if isinstance(value, np.ndarray):
        if value.dtype.fields is not None or value.dtype.kind not in "biufc":
            raise TypeError(
                f"custom primitive attribute '{attr}' has dtype {value.dtype}, which "
                f"has no device representation")
        if value.ndim == 0:
            return "scalar", objects.member_type(value.item(), attr, type_map)
        vector = _vector_class_for(value.dtype, tuple(int(n) for n in value.shape))
        if vector is not None:
            return "vector", vector
        return "array", _array_value(value, attr)
    if isinstance(value, (list, tuple)):
        array = _array_value(value, attr)
        vector = _vector_class_for(array.dtype, tuple(int(n) for n in array.shape))
        if vector is not None:
            return "vector", vector
        return "array", array
    if isinstance(value, (type, Callable)):
        raise TypeError(
            f"custom primitive attribute '{attr}' is a function or class, which has no "
            f"device representation")
    return "scalar", objects.member_type(value, attr, type_map)


def _collect_class_spec(index: int, cls: type, prim: object,
                        type_map: Optional[Dict[str, str]], backend: str
                        ) -> Tuple[PrimClassSpec, Dict[str, type]]:
    from ..kernel import objects, structs
    from ..kernel.translator.receivers import scan_self_attrs

    validate_prim(prim)
    intersect, intersect_self = _method_function(prim, "intersect", cls)
    any_hit, any_hit_self = _method_function(prim, "any_hit", cls)
    attrs: List[str] = []
    for func, self_param in ((intersect, intersect_self), (any_hit, any_hit_self)):
        for name in scan_self_attrs(func, self_param, cls):
            if name not in attrs:
                attrs.append(name)
    scalar_specs: Dict[str, type] = {}
    array_specs: List[ArrayAttrSpec] = []
    for attr in attrs:
        if not hasattr(prim, attr):
            raise AttributeError(
                f"custom primitive {cls.__name__} reads self.{attr} in a callback but "
                f"the instance has no attribute '{attr}'")
        value = getattr(prim, attr)
        kind, info = _classify_attr(value, attr, type_map)
        if kind in ("scalar", "vector"):
            if not isinstance(info, type):
                raise TypeError(
                    f"custom primitive attribute '{attr}' could not be typed as a "
                    f"scalar device member")
            scalar_specs[attr] = info
        else:
            array = info
            assert isinstance(array, np.ndarray)
            dtype = array.dtype
            from ..kernel.translator.type_map import DTYPE_MAP

            elem_type = DTYPE_MAP.get(dtype.name)
            if elem_type is None:
                raise TypeError(
                    f"custom primitive attribute '{attr}' has dtype {dtype}, which "
                    f"cannot be a device callback array")
            shape = tuple(int(n) for n in array.shape)
            array_specs.append(ArrayAttrSpec(attr, dtype, shape, elem_type))
    fields: List[Tuple[str, type]] = []
    if scalar_specs:
        fields = [(name, scalar) for name, scalar in scalar_specs.items()]
    else:
        fields = [("__pygpgpu_pad__", ctypes.c_uint8)]
    structure = objects._structure_for(fields, [], backend)
    dtype = np.dtype(structure)
    structs.register_name_hint(dtype, cls)
    structs.register(dtype)
    layout = ",".join(
        f"{field_name}:{getattr(field_cls, '__name__', field_cls)}"
        for field_name, field_cls in getattr(structure, "_fields_", ()))
    digest = "|".join([
        f"{getattr(cls, '__module__', '')}.{getattr(cls, '__qualname__', cls.__name__)}",
        _source_digest(intersect), _source_digest(any_hit),
        ",".join(f"{name}:{getattr(scalar, '__name__', scalar)}"
                 for name, scalar in sorted(scalar_specs.items())),
        ",".join(f"{spec.name}:{spec.dtype.str}:{spec.shape}"
                 for spec in array_specs),
        layout,
    ])
    spec = PrimClassSpec(index, cls, intersect, intersect_self, any_hit, any_hit_self,
                         list(scalar_specs), array_specs, structure, digest)
    return spec, scalar_specs


def _coerce_member(spec: PrimClassSpec, attr: str, value: object,
                   field_type: object) -> object:
    if isinstance(field_type, type) and issubclass(field_type, ctypes.Structure):
        from ..vec_types.layout import _vector_dtype_name

        if isinstance(value, field_type):
            return value
        vector_dtype = _vector_dtype_name(np.dtype(field_type))
        if vector_dtype is not None:
            components = [float(item) for item in np.asarray(value).reshape(-1)]
            field_names = [entry[0] for entry in getattr(field_type, "_fields_", ())
                           if entry[0] != "_"]
            if len(components) != len(field_names):
                raise ValueError(
                    f"custom primitive attribute '{attr}' needs {len(field_names)} "
                    f"components, got {len(components)}")
            return field_type(*components)
        raise TypeError(
            f"custom primitive attribute '{attr}' is a nested structure, which is not "
            f"supported in a primitive record")
    if isinstance(value, np.generic):
        value = value.item()
    return value


def _hold(prim: object, spec: PrimClassSpec) -> ctypes.Structure:
    holder = spec.struct_class()
    for attr in spec.scalar_attrs:
        value = getattr(prim, attr)
        field_type = spec.field_class(attr)
        setattr(holder, attr, _coerce_member(spec, attr, value, field_type))
    return holder


def _bounds(value: object, cls: type) -> Tuple[np.ndarray, np.ndarray]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(
            f"custom primitive {cls.__name__}.bounds() must return (lower, upper), "
            f"got {value!r}")
    lower = np.asarray(value[0], dtype=np.float64).reshape(-1)
    upper = np.asarray(value[1], dtype=np.float64).reshape(-1)
    if lower.shape != (3,) or upper.shape != (3,):
        raise ValueError(
            f"custom primitive {cls.__name__}.bounds() must return two 3-component "
            f"corners, got {lower.shape} and {upper.shape}")
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        raise ValueError(
            f"custom primitive {cls.__name__}.bounds() returned a non-finite corner")
    if np.any(lower > upper):
        raise ValueError(
            f"custom primitive {cls.__name__}.bounds() returned lower greater than upper")
    return lower, upper


def _world_bounds(lower: np.ndarray, upper: np.ndarray, matrix: np.ndarray
                  ) -> Tuple[np.ndarray, np.ndarray]:
    corners = np.array([[lower[0] if (mask & 1) == 0 else upper[0],
                         lower[1] if (mask & 2) == 0 else upper[1],
                         lower[2] if (mask & 4) == 0 else upper[2]]
                        for mask in range(8)], dtype=np.float64)
    world = corners @ matrix[:3, :3].T + matrix[:3, 3]
    return world.min(axis=0), world.max(axis=0)


def descriptor_field_names(manifest: ScenePrimManifest) -> List[str]:
    """The HIP RT primitive descriptor words, in the order both sides spell them.

    Word 0 is the dispatch-function pointer the kernel writes before traversal; the
    rest are device addresses of the packed arrays and per-class attribute rows.
    """
    names: List[str] = ["_dispatch", "class_ids", "inst", "pid", "inv"]
    for spec in manifest.classes:
        names.append(f"data_{spec.index}")
        for attr in spec.array_attrs:
            names.append(f"arr_{spec.index}_{attr.name}")
    return names


def _entries_of(scene: Scene) -> List[Tuple[PrimLike, Instance, int, int, int]]:
    entries: List[Tuple[PrimLike, Instance, int, int, int]] = []
    for position, instance in enumerate(scene):
        prims = instance.geometry_prims()
        if not prims:
            continue
        instance_id = instance.resolved_id(position)
        for prim_id, prim in enumerate(prims):
            entries.append((validate_prim(
                prim, f"Instance geometry at position {position} primitive {prim_id}"),
                instance, position, prim_id, instance_id))
    return entries


def _live_signature(scene: Scene, backend: str, map_key: str = "",
                    entries: Optional[Sequence[Tuple[PrimLike, Instance, int, int, int]]] = None
                    ) -> str:
    """Signature of the live primitive classes, state and callback source bodies."""
    if entries is None:
        entries = _entries_of(scene)
    seen: set = set()
    pieces: List[str] = []
    for prim, _instance, _position, _prim_id, _instance_id in entries:
        key = (type(prim), getattr(prim, "intersect", None), getattr(prim, "any_hit", None))
        if key in seen:
            continue
        seen.add(key)
        cls = type(prim)
        intersect, iself = _method_function(prim, "intersect", cls)
        any_hit, aself = _method_function(prim, "any_hit", cls)
        pieces.append("|".join([
            f"{cls.__module__}.{cls.__qualname__}",
            _source_digest(intersect), _source_digest(any_hit), iself, aself, backend,
        ]))
    prim_parts = ["|".join([
        type(prim).__name__, str(position), str(prim_id), str(prim_dirty_epoch(prim)),
    ]) for prim, _instance, position, prim_id, _instance_id in entries]
    pieces.append(f"type_map={map_key}")
    pieces.append("prims=" + ",".join(prim_parts))
    return "||".join(pieces)


def build_prim_pack(scene: Scene, backend: str, action: Action,
                    previous: Optional[ScenePrimPack],
                    type_map: Optional[Dict[str, str]] = None) -> ScenePrimPack:
    """Build or refit the packed host data for ``scene``'s custom primitives."""
    entries = _entries_of(scene)
    map_key = type_map_key(type_map)
    signature = _live_signature(scene, backend, map_key, entries)
    rebuild = (previous is None or action is Action.REBUILD
               or previous.signature != signature
               or previous.type_map_key != map_key)
    if not rebuild and previous is not None:
        pack = previous
        pack.entries = entries
        _refresh_transforms(pack, entries)
        return pack
    pack = ScenePrimPack()
    pack.signature = signature
    pack.type_map_key = map_key
    pack.entries = entries
    count = len(entries)
    pack.count = count
    class_ids = np.zeros(count, np.uint32)
    inst_ids = np.zeros(count, np.uint32)
    prim_ids = np.zeros(count, np.uint32)
    inverses = np.zeros((count, 16), np.float32)
    bounds = np.zeros((count, 6), np.float32)
    local_bounds = np.zeros((count, 6), np.float32)
    specs: List[PrimClassSpec] = []
    spec_by_key: Dict[object, PrimClassSpec] = {}
    class_members: Dict[int, List[int]] = {}
    for p, (prim, instance, _position, prim_id, instance_id) in enumerate(entries):
        key = (type(prim), getattr(prim, "intersect", None), getattr(prim, "any_hit", None))
        spec = spec_by_key.get(key)
        if spec is None:
            spec, _scalar_specs = _collect_class_spec(
                len(specs), type(prim), prim, type_map, backend)
            spec_by_key[key] = spec
            specs.append(spec)
            class_members[spec.index] = []
        class_ids[p] = spec.index
        class_members[spec.index].append(p)
        inst_ids[p] = int(instance_id)
        prim_ids[p] = int(prim_id)
        local = _bounds(prim.bounds(), type(prim))
        local_bounds[p, :3] = local[0]
        local_bounds[p, 3:] = local[1]
        matrix = np.asarray(instance.transform, dtype=np.float64)
        inv = invert_instance_transform(matrix, prim, _position)
        inverses[p] = inv.astype(np.float32).reshape(16)
        wmin, wmax = _world_bounds(local[0], local[1], matrix)
        bounds[p, :3] = wmin.astype(np.float32)
        bounds[p, 3:] = wmax.astype(np.float32)
    manifest = ScenePrimManifest(
        "", specs,
        "|".join([f"count={count}", f"type_map={map_key}"]
                 + [spec.source_digest for spec in specs]),
        count=count)
    struct_rows: Dict[int, np.ndarray] = {}
    array_rows: Dict[Tuple[int, str], np.ndarray] = {}
    for spec in specs:
        rows = np.zeros(count, dtype=spec.struct_dtype)
        for p in class_members[spec.index]:
            prim = entries[p][0]
            holder = _hold(prim, spec)
            rows[p] = np.frombuffer(bytes(holder), dtype=spec.struct_dtype)[0]
        struct_rows[spec.index] = rows
        for attr_spec in spec.array_attrs:
            values = np.zeros((count,) + attr_spec.shape, dtype=attr_spec.dtype)
            for p in class_members[spec.index]:
                prim = entries[p][0]
                value = _array_value(getattr(prim, attr_spec.name), attr_spec.name)
                if value.shape != attr_spec.shape:
                    raise ValueError(
                        f"custom primitive {spec.cls.__name__}.{attr_spec.name} has "
                        f"shape {value.shape}, expected {attr_spec.shape} across instances")
                if value.dtype != attr_spec.dtype:
                    raise ValueError(
                        f"custom primitive {spec.cls.__name__}.{attr_spec.name} has "
                        f"dtype {value.dtype}, expected {attr_spec.dtype} across instances")
                values[p] = value
            array_rows[(spec.index, attr_spec.name)] = values
    pack.manifest = manifest
    pack.class_ids = class_ids
    pack.inst_ids = inst_ids
    pack.prim_ids = prim_ids
    pack.inverses = inverses
    pack.bounds = bounds
    pack.local_bounds = local_bounds
    pack.struct_rows = struct_rows
    pack.array_rows = array_rows
    return pack


def _refresh_transforms(pack: ScenePrimPack,
                        entries: Sequence[Tuple[PrimLike, Instance, int, int, int]]) -> None:
    count = pack.count
    if count != len(entries):
        return
    inverses = np.zeros_like(pack.inverses)
    bounds = np.zeros_like(pack.bounds)
    for p, (prim, instance, position, _prim_id, _instance_id) in enumerate(entries):
        matrix = np.asarray(instance.transform, dtype=np.float64)
        inv = invert_instance_transform(matrix, prim, position)
        inverses[p] = inv.astype(np.float32).reshape(16)
        lower = pack.local_bounds[p, :3].astype(np.float64)
        upper = pack.local_bounds[p, 3:].astype(np.float64)
        wmin, wmax = _world_bounds(lower, upper, matrix)
        bounds[p, :3] = wmin.astype(np.float32)
        bounds[p, 3:] = wmax.astype(np.float32)
    pack.inverses = inverses
    pack.bounds = bounds


__all__ = [
    "ArrayAttrSpec", "PrimClassSpec", "ScenePrimManifest", "ScenePrimPack",
    "build_prim_pack", "descriptor_field_names", "manifest_with_scene",
    "pack_to_values", "prim_manifest_digest", "prim_parameter_names",
    "prim_parameter_types", "scene_has_prims", "type_map_key",
    "with_scene_manifest",
]
