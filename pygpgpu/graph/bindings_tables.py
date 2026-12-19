# The scalar-slot and pointer-dtype tables the graph executor shares.
#
# Split from `bindings.py` so the layout-match module (`bindings_match.py`) can
# import them without a cycle: `bindings.py` re-exports every name from here.
from __future__ import annotations

import re
from ctypes import (c_double, c_float, c_int8, c_int16, c_int32, c_int64,
                    c_ubyte, c_uint16, c_uint32, c_uint64, c_ushort)
from typing import Callable, Dict, Optional

import numpy as np

_SCALAR_SLOT_TYPES: Dict[str, Callable] = {
    "char": c_int8, "uchar": c_ubyte,
    "short": c_int16, "ushort": c_ushort,
    "int": c_int32, "uint": c_uint32,
    "long": c_int64, "ulong": c_uint64,
    "float": c_float, "double": c_double,
    # A graph node binds a scalar the same way the plain launch does: python's
    # bool travels as a one-byte carrier (the package's own rule -- a bool
    # kernel parameter is a `uchar`), and `half` is a 16-bit float in storage
    # (`c_uint16` is exactly what the Metal scalar table spells it as). A
    # node's *value* fills the raw 16 bits, so a caller passes an fp16 pattern
    # as `np.uint16`/`np.float16` viewed bits, the same hand-packing the plain
    # path asks for.
    "bool": c_ubyte, "half": c_uint16,
}

# The device type name one pointer parameter declares -> the numpy dtype its
# elements carry. This is a fact of the DEVICE vocabulary every backend
# agrees on (a vector is a layout of its components), so one neutral table
# serves the match for cuda, hip and opencl alike. The `char`...`ulong`
# widths are the same ctypes classes the scalar slots use, and `long` is
# 64 bits on every backend this table serves (the CUDA C spelling that makes
# it 32 bits is rewritten to `long long` before it reaches a kernel's
# parameter list -- see `translator._CUDA_TYPE_NAMES`).
# The value is the ctypes scalar class each name binds, and the dtype is taken from an
# *instance*: numpy 2.5.5's stubs narrowed `dtype.__new__` and refuse a bare ctypes class
# argument, while `np.dtype(instance)` stays accepted -- and at runtime both spellings
# answer the same dtype (`np.dtype(c_int8) is np.dtype(c_int8())` -> int8).
_PTR_ELEMENT_DTYPES: Dict[str, np.dtype] = {
    name: np.dtype(cls()) for name, cls in _SCALAR_SLOT_TYPES.items()
}

_SHARED_BUFFER_PARAM: str = r"_local[0-9]+"


def _comparable_dtype(dtype: np.dtype) -> np.dtype:
    """The dtype the layout match compares: python's bool travels as uchar.

    A bool array's kernel parameter is declared `uchar` (the host converts
    the elements, see AGENTS.md), so a `bool` argument and a `uchar` pointer
    name the same element width -- normalizing the expected side to the
    device's spelling keeps that agreement from reading as a mismatch.
    """
    if dtype == np.bool_:
        return np.dtype(np.uint8)
    return dtype


def _pointer_dtype_of(arg_info: object) -> Optional[np.dtype]:
    """The element dtype one compiled pointer parameter declares, or None.

    A name the table does not carry (a structure, a vector, `half`) leaves
    the dtype check off for that parameter -- the layout match then decides
    on the pointer list alone, exactly as it did before this check existed.
    """
    base_type_str: str = arg_info.base_type_str  # ty: ignore[unresolved-attribute]
    return _PTR_ELEMENT_DTYPES.get(base_type_str)


def _is_shared_buffer_param(name: str) -> bool:
    """Whether a compiled pointer parameter is a work-group storage buffer.

    `local_array_per_group`/`shared_array_per_block` declare one `__local`
    parameter per buffer on OpenCL (`_local0`, ...), named by the translator
    and bound by the backend itself, never by a node's argument mapping --
    a mapped list can never carry one, so counting it in the pointer list
    made every shared-buffer kernel's layout match answer False.
    """
    return re.fullmatch(_SHARED_BUFFER_PARAM, name) is not None


__all__ = ["_PTR_ELEMENT_DTYPES", "_SCALAR_SLOT_TYPES", "_SHARED_BUFFER_PARAM",
           "_comparable_dtype", "_is_shared_buffer_param", "_pointer_dtype_of"]
