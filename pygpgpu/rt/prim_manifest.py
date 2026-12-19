"""Compile-time manifest and packing records for custom ``rt.Prim`` geometry."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .instance import Instance
from .prim import PrimLike
from .scene import Scene


class ArrayAttrSpec:
    """One ndarray attribute of a primitive class, packed per primitive."""

    __slots__ = ("name", "dtype", "shape", "stride", "elem_type")

    def __init__(self, name: str, dtype: np.dtype, shape: Tuple[int, ...],
                 elem_type: str) -> None:
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.stride = int(np.prod(shape)) if shape else 1
        self.elem_type = elem_type


class PrimClassSpec:
    """One concrete primitive class and its callback methods / packed attributes."""

    __slots__ = (
        "index", "cls", "intersect", "intersect_self_param", "any_hit",
        "any_hit_self_param", "scalar_attrs", "array_attrs", "struct_class",
        "struct_dtype", "source_digest", "key",
    )

    def __init__(self, index: int, cls: type,
                 intersect: Callable, intersect_self_param: str,
                 any_hit: Callable, any_hit_self_param: str,
                 scalar_attrs: Sequence[str], array_attrs: Sequence[ArrayAttrSpec],
                 struct_class: type, source_digest: str) -> None:
        self.index = index
        self.cls = cls
        self.intersect = intersect
        self.intersect_self_param = intersect_self_param
        self.any_hit = any_hit
        self.any_hit_self_param = any_hit_self_param
        self.scalar_attrs = tuple(scalar_attrs)
        self.array_attrs = tuple(array_attrs)
        self.struct_class = struct_class
        self.struct_dtype = np.dtype(struct_class)
        self.source_digest = source_digest
        self.key = (cls, intersect, any_hit)

    def field_class(self, name: str) -> Optional[type]:
        for field in getattr(self.struct_class, "_fields_", ()):
            if field[0] == name:
                return field[1]
        return None

    def array_attr(self, name: str) -> Optional[ArrayAttrSpec]:
        for spec in self.array_attrs:
            if spec.name == name:
                return spec
        return None


class ScenePrimManifest:
    """The compile-time description of one scene's custom primitives."""

    __slots__ = ("scene", "classes", "digest", "count")

    def __init__(self, scene: str, classes: Sequence[PrimClassSpec], digest: str,
                 count: int = 0) -> None:
        self.scene = scene
        self.classes = tuple(classes)
        self.digest = digest
        self.count = int(count)

    def class_by_key(self, key: object) -> Optional[PrimClassSpec]:
        for spec in self.classes:
            if spec.key == key:
                return spec
        return None


class ScenePrimPack:
    """The packed per-primitive host data cached per scene/(backend, device, type map)."""

    __slots__ = (
        "manifest", "signature", "type_map_key", "entries", "count", "class_ids",
        "inst_ids", "prim_ids", "inverses", "bounds", "local_bounds", "struct_rows",
        "array_rows",
    )

    def __init__(self) -> None:
        self.manifest: Optional[ScenePrimManifest] = None
        self.signature: str = ""
        self.type_map_key: str = ""
        self.entries: List[Tuple[PrimLike, Instance, int, int, int]] = []
        self.count: int = 0
        self.class_ids: np.ndarray = np.zeros(0, np.uint32)
        self.inst_ids: np.ndarray = np.zeros(0, np.uint32)
        self.prim_ids: np.ndarray = np.zeros(0, np.uint32)
        self.inverses: np.ndarray = np.zeros((0, 16), np.float32)
        self.bounds: np.ndarray = np.zeros((0, 6), np.float32)
        self.local_bounds: np.ndarray = np.zeros((0, 6), np.float32)
        self.struct_rows: Dict[int, np.ndarray] = {}
        self.array_rows: Dict[Tuple[int, str], np.ndarray] = {}


def scene_has_prims(scene: Scene) -> bool:
    """Whether any instance of ``scene`` carries custom primitive geometry."""
    for instance in scene:
        prims = instance.geometry_prims()
        if prims:
            return True
    return False


def manifest_with_scene(manifest: ScenePrimManifest, scene: str) -> ScenePrimManifest:
    if manifest.scene == scene:
        return manifest
    return ScenePrimManifest(scene, manifest.classes, manifest.digest, manifest.count)


def prim_parameter_names(scene: str,
                         manifest: Optional[ScenePrimManifest]) -> List[str]:
    """The flattened device parameter names for a scene's custom primitives."""
    if manifest is None:
        return []
    prefix = "_rt_prim_"
    names = [
        f"{prefix}count_{scene}", f"{prefix}class_{scene}", f"{prefix}inst_{scene}",
        f"{prefix}pid_{scene}", f"{prefix}inv_{scene}", f"{prefix}bounds_{scene}",
    ]
    for spec in manifest.classes:
        names.append(f"{prefix}data_{scene}_{spec.index}")
        for attr in spec.array_attrs:
            names.append(f"{prefix}arr_{scene}_{spec.index}_{attr.name}")
    return names


def prim_parameter_types(manifest: ScenePrimManifest, scene: str
                         ) -> List[Tuple[str, object]]:
    """The device types of ``prim_parameter_names`` in the same order."""
    from ..kernel.translator.notation import PTR
    from ..kernel import structs

    entries: List[Tuple[str, object]] = [
        (f"_rt_prim_count_{scene}", "int"),
        (f"_rt_prim_class_{scene}", (PTR, "uint")),
        (f"_rt_prim_inst_{scene}", (PTR, "uint")),
        (f"_rt_prim_pid_{scene}", (PTR, "uint")),
        (f"_rt_prim_inv_{scene}", (PTR, "float")),
        (f"_rt_prim_bounds_{scene}", (PTR, "float")),
    ]
    for spec in manifest.classes:
        entries.append((f"_rt_prim_data_{scene}_{spec.index}",
                        (PTR, structs.register(spec.struct_dtype, manifest.count))))
        for attr in spec.array_attrs:
            entries.append((f"_rt_prim_arr_{scene}_{spec.index}_{attr.name}",
                            (PTR, attr.elem_type)))
    return entries


def pack_to_values(pack: ScenePrimPack, scene: str) -> List[Tuple[str, object]]:
    """The parameter values paired with their flattened names for one scene."""
    manifest = pack.manifest
    if manifest is None:
        return []
    values: List[Tuple[str, object]] = [
        (f"_rt_prim_count_{scene}", int(pack.count)),
        (f"_rt_prim_class_{scene}", np.ascontiguousarray(pack.class_ids, dtype=np.uint32)),
        (f"_rt_prim_inst_{scene}", np.ascontiguousarray(pack.inst_ids, dtype=np.uint32)),
        (f"_rt_prim_pid_{scene}", np.ascontiguousarray(pack.prim_ids, dtype=np.uint32)),
        (f"_rt_prim_inv_{scene}", np.ascontiguousarray(pack.inverses, dtype=np.float32)),
        (f"_rt_prim_bounds_{scene}", np.ascontiguousarray(pack.bounds, dtype=np.float32)),
    ]
    for spec in manifest.classes:
        values.append((f"_rt_prim_data_{scene}_{spec.index}",
                       pack.struct_rows[spec.index]))
        for attr in spec.array_attrs:
            values.append((f"_rt_prim_arr_{scene}_{spec.index}_{attr.name}",
                           pack.array_rows[(spec.index, attr.name)]))
    return values


def with_scene_manifest(pack: ScenePrimPack, scene: str) -> ScenePrimManifest:
    assert pack.manifest is not None
    return manifest_with_scene(pack.manifest, scene)


def prim_manifest_digest(pack: ScenePrimPack, scene: str) -> str:
    if pack.manifest is None:
        return ""
    return f"{scene}:{pack.manifest.digest}"


__all__ = [
    "ArrayAttrSpec", "PrimClassSpec", "ScenePrimManifest", "ScenePrimPack",
    "manifest_with_scene", "pack_to_values", "prim_manifest_digest",
    "prim_parameter_names", "prim_parameter_types", "scene_has_prims",
    "with_scene_manifest",
]
