"""The Params layout of an OptiX-traced ``@kernel``.

Each generated CUDA parameter declaration is parsed into a field of the raygen's
``Params`` structure. Pointers carry a device address (8 bytes); scalars carry their C
value; by-value vectors carry the components the CUDA ``vector_types.h`` declares. The
ctypes structure here is the host's mirror of the C++ struct the generated program
declares, with explicit byte padding so CUDA's vector alignment rules (``float2`` is
8-byte aligned, ``float4`` 16-byte, three-component vectors naturally aligned) match
byte for byte.
"""
from __future__ import annotations

import ctypes
import threading
from typing import Dict, List, Optional, Sequence, Tuple

from . import optix_codegen


class _Unsupported(Exception):
    """A declaration shape this launcher cannot pack into a Params block."""


_COMPONENT_NAMES: Dict[int, Tuple[str, ...]] = {
    2: ("x", "y"),
    3: ("x", "y", "z"),
    4: ("x", "y", "z", "w"),
}


class _Field:
    __slots__ = ("name", "pointer", "ctype", "kind", "components", "element_kind",
                 "size", "align")

    def __init__(self, name: str, pointer: bool, ctype: type, kind: str,
                 components: Tuple[str, ...] = (), element_kind: str = "",
                 size: int = 0, align: int = 1) -> None:
        self.name = name
        self.pointer = pointer
        self.ctype = ctype
        self.kind = kind
        self.components = components
        self.element_kind = element_kind
        self.size = int(size)
        self.align = int(align)


class _Schema:
    __slots__ = ("structure", "fields", "size")

    def __init__(self, structure: type, fields: List[_Field], size: int) -> None:
        self.structure = structure
        self.fields = fields
        self.size = size


# Scalar C types the raygen's Params can carry by value, with the host conversion kind.
_SCALAR_CTYPES: Dict[str, Tuple["type[ctypes._SimpleCData]", str]] = {
    "float": (ctypes.c_float, "float"),
    "double": (ctypes.c_double, "float"),
    "int": (ctypes.c_int32, "int"),
    "unsigned": (ctypes.c_uint32, "int"),
    "unsigned int": (ctypes.c_uint32, "int"),
    "short": (ctypes.c_int16, "int"),
    "signed short": (ctypes.c_int16, "int"),
    "unsigned short": (ctypes.c_uint16, "int"),
    "long": (ctypes.c_long, "int"),
    "unsigned long": (ctypes.c_ulong, "int"),
    "long long": (ctypes.c_int64, "int"),
    "unsigned long long": (ctypes.c_uint64, "int"),
    "char": (ctypes.c_int8, "int"),
    "signed char": (ctypes.c_int8, "int"),
    "unsigned char": (ctypes.c_uint8, "int"),
    "bool": (ctypes.c_bool, "int"),
    "_Bool": (ctypes.c_bool, "int"),
}

# Component scalar type per CUDA vector family: (ctypes scalar, conversion kind).
_VECTOR_ELEMENTS: Dict[str, Tuple["type[ctypes._SimpleCData]", str]] = {
    "char": (ctypes.c_int8, "int"),
    "uchar": (ctypes.c_uint8, "int"),
    "short": (ctypes.c_int16, "int"),
    "ushort": (ctypes.c_uint16, "int"),
    "int": (ctypes.c_int32, "int"),
    "uint": (ctypes.c_uint32, "int"),
    "long": (ctypes.c_long, "int"),
    "ulong": (ctypes.c_ulong, "int"),
    "longlong": (ctypes.c_int64, "int"),
    "ulonglong": (ctypes.c_uint64, "int"),
    "float": (ctypes.c_float, "float"),
    "double": (ctypes.c_double, "float"),
}

# Names the CUDA headers declare; the translator emits the canonical short spellings.
_VECTOR_FAMILIES: Dict[str, str] = {
    "char": "char", "uchar": "uchar", "short": "short", "ushort": "ushort",
    "int": "int", "uint": "uint", "long": "long", "ulong": "ulong",
    "longlong": "longlong", "ulonglong": "ulonglong",
    "float": "float", "double": "double",
}


class _Complex64(ctypes.Structure):
    _fields_ = [("re", ctypes.c_float), ("im", ctypes.c_float)]


class _Complex128(ctypes.Structure):
    _fields_ = [("re", ctypes.c_double), ("im", ctypes.c_double)]


# CUDA texture/surface handles are opaque 64-bit device-object values.
_HANDLE_TYPES: Dict[str, str] = {
    "cudaTextureObject_t": "texture",
    "cudaSurfaceObject_t": "surface",
}

# Type name -> (ctypes record, component ctypes, kind, size, align).
_COMPLEX_SPECS: Dict[str, Tuple[type, type, str, int, int]] = {
    "c64": (_Complex64, ctypes.c_float, "float", 8, 4),
    "c128": (_Complex128, ctypes.c_double, "float", 16, 8),
}

_VECTOR_CLASSES: Dict[Tuple[str, int], type] = {}
_SCALARS_ONLY: Dict[str, Tuple[type, str, int, int]] = {
    name: (ctype, kind, int(ctypes.sizeof(ctype)), max(1, int(ctypes.sizeof(ctype))))
    for name, (ctype, kind) in _SCALAR_CTYPES.items()
}
_SCHEMAS: Dict[Tuple[Tuple[str, ...], int, bool], _Schema] = {}
_SCHEMA_LOCK = threading.RLock()


def _vector_layout(family: str, width: int) -> Tuple[type, str, Tuple[str, ...], int, int]:
    """``(element ctype, kind, component names, byte size, C++ alignment)``."""
    element, element_kind = _VECTOR_ELEMENTS[_VECTOR_FAMILIES[family]]
    component_size = int(ctypes.sizeof(element))
    if width not in _COMPONENT_NAMES:
        raise _Unsupported(f"unsupported vector width {width} for {family}")
    if width == 2:
        align = 2 * component_size
    elif width == 3:
        align = component_size
    else:
        align = min(4 * component_size, 16)
    return (element, element_kind, _COMPONENT_NAMES[width],
            width * component_size, align)


def _vector_spec(name: str) -> Optional[Tuple[type, str, Tuple[str, ...], int, int]]:
    for family in sorted(_VECTOR_FAMILIES, key=len, reverse=True):
        if not name.startswith(family):
            continue
        suffix = name[len(family):]
        if not suffix.isdigit():
            continue
        width = int(suffix)
        if family == "longlong" and not name.startswith("longlong"):
            continue
        if family == "ulonglong" and not name.startswith("ulonglong"):
            continue
        try:
            return _vector_layout(family, width)
        except _Unsupported:
            return None
    return None


def _vector_class(name: str, components: Tuple[str, ...], element: type) -> type:
    key = (name, len(components))
    cls = _VECTOR_CLASSES.get(key)
    if cls is not None:
        return cls
    fields = [(component, element) for component in components]
    cls = type(f"PyGPGPUOptix{name}", (ctypes.Structure,), {"_fields_": fields})
    _VECTOR_CLASSES[key] = cls
    return cls


def _parse_declaration(declaration: str) -> _Field:
    text = declaration.strip()
    if any(mark in text for mark in (";", "=", "[", "]", "(", ")")):
        raise _Unsupported(f"unsupported OptiX parameter declaration: {declaration!r}")
    try:
        name = optix_codegen.parameter_name(text)
    except ValueError as error:
        raise _Unsupported(str(error)) from None
    if name in (optix_codegen.HANDLE_FIELD, optix_codegen.TRIANGLES_FIELD,
                optix_codegen.HANDLE_LOCAL, optix_codegen.LAUNCH_PARAMS_NAME):
        raise _Unsupported(f"kernel parameter name '{name}' collides with the OptiX prologue")
    for index in range(1, 32):
        if name in (optix_codegen.scene_handle_field(index),
                    optix_codegen.scene_triangles_field(index),
                    optix_codegen.scene_handle_local(index)):
            raise _Unsupported(
                f"kernel parameter name '{name}' collides with the OptiX prologue")
    head = text[:len(text) - len(name)].rstrip()
    if "*" in head:
        return _Field(name, True, ctypes.c_uint64, "pointer", size=8, align=8)
    base = " ".join(token for token in head.split() if token != "const")
    handle = _HANDLE_TYPES.get(base)
    if handle is not None:
        return _Field(name, False, ctypes.c_uint64, "image", (), handle, 8, 8)
    complex_spec = _COMPLEX_SPECS.get(base)
    if complex_spec is not None:
        ctype, _element, kind, size, align = complex_spec
        return _Field(name, False, ctype, "complex", ("re", "im"), kind, size, align)
    vector = _vector_spec(base)
    if vector is not None:
        element, kind, components, size, align = vector
        cls = _vector_class(base, components, element)
        return _Field(name, False, cls, "vector", components, kind, size, align)
    known = _SCALARS_ONLY.get(base)
    if known is None:
        raise _Unsupported(f"unsupported OptiX scalar parameter type '{base}'")
    ctype, kind, size, align = known
    return _Field(name, False, ctype, kind, size=size, align=align)


def _params_fields(scene_count: int, fields: Sequence[_Field],
                   prim_scene_count: int = 0) -> List[Tuple[str, type, int, int]]:
    """``(name, ctype, byte size, alignment)`` for every Params member, in order."""
    entries: List[Tuple[str, type, int, int]] = [
        (optix_codegen.HANDLE_FIELD, ctypes.c_uint64, 8, 8),
        (optix_codegen.TRIANGLES_FIELD, ctypes.c_uint64, 8, 8),
    ]
    for index in range(1, max(scene_count, 1)):
        entries.append((optix_codegen.scene_handle_field(index), ctypes.c_uint64, 8, 8))
        entries.append((optix_codegen.scene_triangles_field(index), ctypes.c_uint64, 8, 8))
    if prim_scene_count > 0:
        for index in range(max(scene_count, 1)):
            entries.append((optix_codegen.scene_custom_handle_field(index),
                            ctypes.c_uint64, 8, 8))
    for field in fields:
        entries.append((field.name, field.ctype, field.size, field.align))
    return entries


def _padded_fields(entries: Sequence[Tuple[str, type, int, int]]) -> List[Tuple[str, type]]:
    """Place every member at its CUDA offset with explicit byte padding members."""
    padded: List[Tuple[str, type]] = []
    cursor = 0
    pad_index = 0
    widest = 1
    for name, ctype, size, align in entries:
        aligned = -(-cursor // align) * align
        if aligned > cursor:
            padded.append((f"_pgpgpu_pad_{pad_index}", ctypes.c_ubyte * (aligned - cursor)))
            pad_index += 1
            cursor = aligned
        padded.append((name, ctype))
        cursor += size
        widest = max(widest, align)
    total = -(-cursor // widest) * widest
    if total > cursor:
        padded.append((f"_pgpgpu_pad_{pad_index}", ctypes.c_ubyte * (total - cursor)))
    return padded


def schema_for(declarations: Sequence[str], scene_count: int = 1,
               prim_scene_count: int = 0) -> _Schema:
    """The cached Params schema for one kernel's rendered parameter declarations."""
    key = (tuple(declarations), max(int(scene_count), 1), int(prim_scene_count) > 0)
    cached = _SCHEMAS.get(key)
    if cached is not None:
        return cached
    fields: List[_Field] = []
    seen = set()
    for declaration in key[0]:
        field = _parse_declaration(declaration)
        if field.name in seen:
            raise _Unsupported(f"duplicate kernel parameter name '{field.name}'")
        seen.add(field.name)
        fields.append(field)
    entries = _params_fields(key[1], fields, key[2])
    structure_fields = _padded_fields(entries)
    structure: "type[ctypes.Structure]" = type(
        "PyGPGPUOptixParams", (ctypes.Structure,), {"_fields_": structure_fields})
    schema = _Schema(structure, fields, int(ctypes.sizeof(structure)))
    with _SCHEMA_LOCK:
        existing = _SCHEMAS.get(key)
        if existing is not None:
            return existing
        _SCHEMAS[key] = schema
    return schema


def can_lower(declarations: Sequence[str], scene_count: int = 1,
              prim_scene_count: int = 0) -> Tuple[bool, str]:
    """Whether a generated parameter list can be packed into an OptiX ``Params`` block."""
    try:
        schema_for(declarations, scene_count, prim_scene_count)
    except _Unsupported as error:
        return False, str(error)
    except Exception as error:  # noqa: BLE001 - an unlowerable shape falls back to CUDA
        return False, str(error)
    return True, ""


__all__ = ["_Field", "_Schema", "can_lower", "schema_for"]
