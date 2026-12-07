"""Complex numbers on the device.

Numpy carries a complex value as a pair of reals, and device code has to do the same: neither
OpenCL C, CUDA C, MSL nor plain C has a complex type. The two structures live in one fixed C
header (`include/complex.h`) that declares both widths and every operation on them, so a
generated source that includes it needs no declaration of its own.

The structures carry **fixed** C names (`c64` / `c128`) rather than the content hashes other
structures get. That is deliberate, for the same reason the quaternion header does it: a hash
cannot be spelled in advance, and the header has to declare the type it operates on. There is
a second reason here, and it is the important one: the member names are numpy's own layout
(`re`, `im`), so a `complex64` array binds to a `c64*` parameter with no conversion at all --
the two layouts are byte-identical. A dtype with any other member names would need a copy.

A generated source chooses which blocks it needs through two macros:
`COMPLEX_NEED_FLOAT` / `COMPLEX_NEED_DOUBLE`. The guards matter because a `double` block only
compiles where the width does -- an OpenCL device without `cl_khr_fp64` rejects a `double`
variable even inside an unused function.

`#include` is expanded by the C preprocessor *before* the backend compiler runs, so the header
is plain text folded into the generated file. The driver never resolves an include path of its
own, which is why the header is copied into the cache beside the sources that include it.

The *host* side of these names is not here: it is ``pygpgpu.vec_types.funcs`` (pygf's element-
wise helpers, which take a complex scalar), and this module only says how a complex value is
spelled on a device.
"""
from __future__ import annotations

import ctypes
import os
from typing import Any, Dict, Optional

import numpy as np

__all__ = [
    "is_complex",
    "complex_dtype_of",
    "complex_type_name",
    "is_complex_type",
    "needs",
    "mixed_needs",
    "wider",
    "wider_dtype",
    "member_names",
    "scalar_width",
    "is_complex_record",
    "record_complex_type_name",
    "Complex64Record",
    "Complex128Record",
    "fixed_member_name",
    "member_class_for_name",
    "member_class",
    "member_dtype",
    "to_member",
    "member_value",
    "HEADER_NAME",
    "HEADER_SOURCE",
    "header_source",
    "include_directory",
    "install_header",
    "include_line",
]

# The member names numpy's complex layout has, in memory order.
_MEMBERS:tuple = ("re", "im")

HEADER_NAME:str = "complex.h"

# The header is four files: this one, the preamble, and the three blocks it
# includes -- the float block, the double block and the mixed block. Each block
# is behind the macro that enables it, so the same guard still selects it.
HEADER_PARTS:tuple = ("complex_float.h", "complex_double.h", "complex_mixed.h")

# The header is a real file beside the quaternion one, so it can be read and edited like any
# other source. `install_header` copies it into the cache's include folder, because a quoted
# `#include` resolves relative to the including file.
HEADER_SOURCE:str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "include", HEADER_NAME)

# The folder a cache keeps its device headers in.
INCLUDE_FOLDER:str = "include"

# The two fixed C names the header declares, keyed by the numpy dtype name.
_TYPE_NAMES:Dict[str, str] = {"complex64": "c64", "complex128": "c128"}

# The macro that enables each block, keyed by the same dtype names.
_NEED_MACROS:Dict[str, str] = {"complex64": "COMPLEX_NEED_FLOAT",
                               "complex128": "COMPLEX_NEED_DOUBLE"}

# The dtype each fixed name declares.
_DTYPES:Dict[str, np.dtype] = {"complex64": np.dtype(np.complex64),
                                "complex128": np.dtype(np.complex128)}

# The real width of each complex width, which is what a member read answers.
_REAL_NAMES:Dict[str, str] = {"complex64": "float", "complex128": "double"}


def _as_dtype(dtype:object) -> Optional[np.dtype]:
    """The argument as a numpy dtype, or None when numpy has no dtype for it.

    One narrow-and-convert for the dozen sites below that accept "a dtype, a numpy
    scalar type, or a spelling of one" as `object`: numpy 2.5.5's stubs narrowed
    `dtype.__new__` and refuse an `object` argument, so the isinstance check must
    precede the call -- here, once, instead of copy-pasted at every site. The
    non-dtype forms are spelled through the classes numpy's stubs accept (a scalar
    type, a python scalar class, a spelling string); anything else answers None,
    exactly as the refused `np.dtype(object)` call did.
    """
    if isinstance(dtype, np.dtype):
        return dtype
    converted:Optional["np.dtype[Any]"] = None
    if isinstance(dtype, str):
        try:
            converted = np.dtype(dtype)
        except (TypeError, ValueError):
            converted = None
    elif isinstance(dtype, type):
        # A python scalar class (`int`, `float`) or a numpy scalar type: the stubs
        # accept both. A ctypes class is answered by its numpy mirror below.
        try:
            converted = np.dtype(dtype)
        except (TypeError, ValueError):
            converted = None
    elif isinstance(dtype, np.generic):
        converted = np.dtype(dtype)
    elif dtype is None:
        converted = np.dtype(None)
    if converted is not None:
        return converted
    # A ctypes scalar class (the structure layers pass those): its numpy mirror is
    # the dtype the old direct call answered. Anything else is refused.
    numpy_type = getattr(dtype, "type", None)
    if isinstance(numpy_type, type) and issubclass(numpy_type, np.generic):
        return np.dtype(numpy_type)
    return None


def is_complex(dtype:object) -> bool:
    """True when a dtype is one of the two complex widths this package supports."""
    resolved:Optional[np.dtype] = _as_dtype(dtype)
    return resolved is not None and resolved.name in _TYPE_NAMES


def complex_dtype_of(dtype:object) -> Optional[np.dtype]:
    """The complex dtype itself, when `dtype` is one; None otherwise."""
    resolved:Optional[np.dtype] = _as_dtype(dtype)
    return resolved if resolved is not None and resolved.name in _TYPE_NAMES else None


def complex_type_name(dtype:object) -> Optional[str]:
    """The fixed C type name a complex dtype translates to, or None.

    A complex value gets a name the header already knows instead of the content hash every
    other structure gets, which is what lets the header declare it.
    """
    resolved:Optional[np.dtype] = _as_dtype(dtype)
    if resolved is None or resolved.name not in _TYPE_NAMES:
        return None
    return _TYPE_NAMES[resolved.name]


def dtype_for_type_name(name:object) -> Optional[np.dtype]:
    """The complex dtype behind a fixed C name (`c64` / `c128`), or None."""
    if not isinstance(name, str):
        return None
    for dtype_name, type_name in _TYPE_NAMES.items():
        if type_name == name:
            return _DTYPES[dtype_name]
    return None


def is_complex_type(type_name:object) -> bool:
    """True when a translated device type name is one of the fixed complex names."""
    return dtype_for_type_name(type_name) is not None


def needs(dtype:object) -> Optional[str]:
    """The macro a generated source defines to compile this complex width's block."""
    resolved:Optional[np.dtype] = _as_dtype(dtype)
    if resolved is None or resolved.name not in _TYPE_NAMES:
        return None
    return _NEED_MACROS[resolved.name]


def mixed_needs() -> tuple:
    """Both macros, for the mixed float/double block.

    A mixed operation widens to the double form, so its body touches both widths and the
    header only compiles it when neither name is missing -- which is also when it is legal,
    since a device without fp64 cannot do either side.
    """
    return tuple(_NEED_MACROS[name] for name in ("complex64", "complex128"))


def wider(first:object, second:object) -> Optional[np.dtype]:
    """The complex dtype a mixed pair promotes to; None when neither operand is one.

    The rule is numpy's: a double operand widens the whole operation, so a `complex64` meeting
    a `complex128` (or a double scalar) answers a `complex128`, and nothing is ever rounded
    down. A `complex64` meeting a float scalar stays a `complex64`, which is why the answer
    depends on both operands rather than on the complex one alone.
    """
    if not is_complex(first) and not is_complex(second):
        return None
    if _any_double(first, second):
        return _DTYPES["complex128"]
    return _DTYPES["complex64"]


def _is_wide(dtype:object) -> bool:
    """True for a complex128."""
    resolved:Optional[np.dtype] = _as_dtype(dtype)
    return resolved is not None and resolved.name == "complex128"


def _any_double(first:object, second:object) -> bool:
    """True when either operand carries the double width, complex or real."""
    for candidate in (first, second):
        if candidate is None:
            continue
        resolved:Optional[np.dtype] = _as_dtype(candidate)
        if resolved is None:
            continue
        if resolved.name == "complex128" or resolved.name == "float64":
            return True
    return False


def wider_dtype(dtype:object) -> Optional[np.dtype]:
    """The double form of one complex dtype, or None when it is not a complex width."""
    return _DTYPES["complex128"] if is_complex(dtype) else None


def member_names() -> tuple:
    """The component names of a complex value, in memory order."""
    return _MEMBERS


def scalar_width(dtype:object) -> Optional[str]:
    """The translator's scalar type name of one component (`float` / `double`)."""
    resolved:Optional[np.dtype] = _as_dtype(dtype)
    if resolved is None or resolved.name not in _TYPE_NAMES:
        return None
    return _REAL_NAMES[resolved.name]


def is_complex_record(dtype:object) -> bool:
    """True when a *record* dtype has a complex value's layout (`re`, `im`).

    A structure member cannot be `np.complex64` itself: a `ctypes.Structure` field is a C
    type, and C has no complex type here either. The member is therefore one of the fixed
    records below -- two reals named the way numpy spells the parts -- and this is what
    recognises that layout, so `struct_name` can answer `c64`/`c128` and the generated
    declaration names the type the header declares instead of inventing a second structure
    with the same bytes.
    """
    if not isinstance(dtype, np.dtype) or dtype.fields is None:
        return False
    if is_complex(dtype):
        return False
    if tuple(dtype.names or ()) != _MEMBERS:
        return False
    for name in _MEMBERS:
        if np.dtype(dtype.fields[name][0]).name not in ("float32", "float64"):
            return False
    return True


def _record_width(dtype:np.dtype) -> Optional[str]:
    """The complex dtype name (`complex64` / `complex128`) a record's parts describe."""
    fields = dtype.fields
    if fields is None:
        return None
    width:str = np.dtype(fields[_MEMBERS[0]][0]).name
    return {"float32": "complex64", "float64": "complex128"}.get(width)


def record_complex_type_name(dtype:object) -> Optional[str]:
    """The fixed C name for a complex-shaped *record* dtype, or None."""
    if not is_complex_record(dtype):
        return None
    resolved:Optional[np.dtype] = _as_dtype(dtype)
    if resolved is None:
        return None
    width:Optional[str] = _record_width(resolved)
    return _TYPE_NAMES.get(width) if width is not None else None


class Complex64Record(ctypes.Structure):
    """One `c64` member's storage: two `float`s.

    A value packed here is byte-identical to `np.complex64`, which is what lets the member
    travel without a conversion at the ABI boundary.
    """

    _fields_ = [("re", ctypes.c_float), ("im", ctypes.c_float)]


class Complex128Record(ctypes.Structure):
    """One `c128` member's storage: two `double`s."""

    _fields_ = [("re", ctypes.c_double), ("im", ctypes.c_double)]


# The member class each fixed C name stands for.
_MEMBER_CLASSES:Dict[str, type] = {"c64": Complex64Record, "c128": Complex128Record}


def fixed_member_name(name:object) -> Optional[str]:
    """The fixed C name when `name` is one of them (`c64` / `c128`), else None."""
    return name if isinstance(name, str) and name in _MEMBER_CLASSES else None


def member_class_for_name(name:object) -> Optional[type]:
    """The `ctypes` class a fixed C type name (`c64` / `c128`) stores a value as."""
    fixed:Optional[str] = fixed_member_name(name)
    return _MEMBER_CLASSES[fixed] if fixed is not None else None


def member_class(dtype:object) -> Optional[type]:
    """The `ctypes` class a complex-typed structure member is stored as, or None.

    The width follows `scalar_width`: a python `complex` member is widened to the double
    form by the caller's `float=` mapping before it reaches here, so this accepts either the
    numpy complex dtype or the record layout.
    """
    resolved:Optional[np.dtype] = _as_dtype(dtype)
    if resolved is not None and resolved.name in _TYPE_NAMES:
        return _MEMBER_CLASSES[_TYPE_NAMES[resolved.name]]
    fixed:Optional[str] = record_complex_type_name(dtype)
    return _MEMBER_CLASSES[fixed] if fixed is not None else None


def member_dtype(dtype:object) -> Optional[np.dtype]:
    """The numpy complex dtype a member of this class (or dtype) holds."""
    resolved:Optional[np.dtype] = _as_dtype(dtype)
    if resolved is not None and resolved.name in _TYPE_NAMES:
        return resolved
    fixed:Optional[str] = record_complex_type_name(dtype)
    if fixed is None:
        return None
    return _DTYPES["complex64" if fixed == "c64" else "complex128"]


def to_member(value:object, cls:type) -> ctypes.Structure:
    """One complex value as the member class's instance.

    `ctypes` refuses a python `complex` for a two-float field, so the conversion is explicit:
    the value is taken at the class's own width and split into its parts. A numpy complex
    scalar already has the bytes, and `astype` keeps the rounding numpy's own rules give.
    """
    width:np.dtype = np.dtype(np.complex64 if cls is Complex64Record else np.complex128)
    converted:np.ndarray = np.asarray(value).astype(width)
    record:ctypes.Structure = cls()
    record.re = float(converted.real)
    record.im = float(converted.imag)
    return record


def member_value(record:ctypes.Structure) -> complex:
    """The python complex a stored member holds."""
    return complex(record.re, record.im)



def _write_if_changed(path:str, text:str) -> None:
    existing:Optional[str] = None
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as file:
            existing = file.read()
    if existing != text:
        with open(path, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)


def header_source() -> str:
    """The header's text, read from the file beside this module.

    Read on demand rather than cached: the file is a normal source a user may edit while
    debugging, and a stale copy would make the cache silently disagree with it.
    """
    with open(HEADER_SOURCE, "r", encoding="utf-8") as file:
        return file.read()


def include_directory(source_directory:str) -> str:
    """The `include/` folder beside a generated source, where its headers live."""
    return os.path.join(source_directory, INCLUDE_FOLDER)


def install_header(source_directory:str) -> str:
    """Put the header in the cache's `include/` folder and return its path.

    The three blocks the preamble includes are copied beside it, because the preamble
    reaches them by name and a cache with only the preamble would not compile.

    Refreshed whenever the package copy changed, so editing the header and re-running a
    kernel picks the new text up instead of compiling a stale one.
    """
    target:str = include_directory(source_directory)
    os.makedirs(target, exist_ok=True)
    path:str = os.path.join(target, HEADER_NAME)
    _write_if_changed(path, header_source())
    for part in HEADER_PARTS:
        with open(os.path.join(os.path.dirname(HEADER_SOURCE), part), "r",
                  encoding="utf-8") as file:
            text:str = file.read()
        _write_if_changed(os.path.join(target, part), text)
    return path


def include_line(backends_needed:tuple, backend:str, directory:str) -> str:
    """Return the lines a generated source needs to reach the header.

    Here is the whole of it: the enable macros for the widths in use, then one include. The
    structure declarations and the arithmetic both come from the header, so a source that
    includes it has nothing else to say about a complex number.

    The caller passes the **cache directory**; this function places the file, so do not
    pre-append `include/` at the call site or the folder nests twice.
    """
    install_header(directory)
    qualifier:str = "__device__" if backend in ("cuda", "hip") else ""
    macros:str = "".join(f"#define {need}\n" for need in backends_needed)
    return (f"#define COMPLEX_QUAL {qualifier}\n"
            f"{macros}"
            f'#include "{INCLUDE_FOLDER}/{HEADER_NAME}"')
