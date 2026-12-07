# The value slots: outer scope, scalars, and the return coercion.
from __future__ import annotations
from typing import (
    Any,
    Dict,
)
import numpy as np
from ..translator import (
    DeviceType,
    FunctionTranslator,
)



def _outer_slot_dtype(t:DeviceType)->"np.dtype[Any]":
    """The numpy dtype of a one-element buffer carrying a declared outer scalar."""
    dtype:"np.dtype[Any]" = _SCALAR_SLOT_DTYPES[t]
    return dtype


def _scalar_slot_value(value:object, t:DeviceType)->object:
    """An outer scalar as the element its buffer stores."""
    if t == "bool":
        return np.uint8(1 if value else 0)
    return value


def _outer_scope_value(raw:object, t:DeviceType)->object:
    """A declared outer scalar's buffer element as the python value to store back."""
    if t == "bool":
        return bool(int(raw))
    if t in ("char", "uchar", "short", "ushort", "int", "uint", "long", "ulong"):
        return int(raw)
    if t in ("c64", "c128"):
        # A complex value comes back as a complex number, never as the record the buffer
        # holds: the caller assigned a `complex`, so that is what the scope gets again.
        # The buffer element already IS a numpy complex scalar (`np.complex64(5+6j)`) --
        # the c64 slot's buffer is a complex array -- so this is the record-to-complex
        # conversion numpy performs on the read, not a numeric cast of an unknown.
        return complex(raw)  # ty: ignore[no-matching-overload]
    return float(raw)


# One table, derived: the numpy half of the translator's RETURN_SLOT_TYPES IS this
# mapping -- a second spelling of thirteen entries is how the two drift apart. The
# complex-value comment lives on the source table (see the translator).
# The value is the numpy dtype each translated slot carries (the second element of the
# slot's `Translated` pair): named as what it is, so `np.dtype` receives a dtype instance
# -- numpy 2.5.5's stubs narrowed `dtype.__new__` and refuse an `object` there, which the
# bare `object` annotation used to smuggle past on 2.4.
_SCALAR_SLOT_DTYPES:Dict[str, "np.dtype[Any]"] = {
    name: np_dtype for name, (_spelling, np_dtype)
    in FunctionTranslator.RETURN_SLOT_TYPES.items()
}


def _kernel_scalar_argument(value:object, t:DeviceType)->object:
    """A kernel argument in the type the device signature declares for it.

    Only `bool` needs converting: the translator passes it as a byte, because a real
    bool is rejected as a kernel parameter by OpenCL and has no CUDA binding entry. The
    conversion happens on the argument handed to the launch, not on the caller's object,
    so the values a return site hands back are still the caller's own objects.
    """
    if t == "bool":
        return np.uint8(1 if value else 0)
    return value


def _return_value(raw:object, dtype:"np.dtype[Any]", kind:str)->object:
    """One value slot's stored element as the python value it represents.

    ``kind`` is the translator's type name for the returned position, which is how a
    byte-valued slot is turned back into the bool or the char it came from.

    A **record** is answered before the vector table is consulted, and the order is
    load-bearing: that table is keyed on the dtype's string form, and a two-float user
    structure spells exactly what a ``float2`` does. Looking the vector up first handed the
    caller a ``pygf`` vector object for its own structure, so ``result["x"]`` -- the way the
    body read the record -- raised. The layout alone cannot tell the two apart; being a
    record (``dtype.fields``) can.
    """
    # No `global` here, on purpose: the function only MUTATES the table
    # (`.setdefault`/`.get`), and a module-level ANNOTATED assignment of the same
    # name plus this declaration is a compile-time SyntaxError on 3.7 ("annotated
    # name ... can't be global") -- the real 3.7 interpreter caught what the ty
    # probe's 3.7 mode does not model. Mutation does not need the declaration.
    from ..structs.layout import is_record as _is_record_dtype
    if _is_record_dtype(dtype):
        # A structure slot holds a record: the caller gets the record itself, and reads its
        # members exactly as the kernel body did (`result["i"]`).
        #
        # This branch comes FIRST, and both halves are load-bearing. `structs.is_record` is
        # what tells a user structure from a vector -- `dtype.fields` alone cannot, because a
        # vector's own numpy dtype is structured too (`float2` is `[('x','<f4'),('y','<f4')]`),
        # which is exactly why the old vector-first lookup handed a `pygf.float2` back for a
        # user's `[('x','<f4'),('y','<f4')]` record. And the slot buffer is a
        # `pygf.VectorArray`, whose element access converts a record-shaped element into the
        # matching vector, so `np.asarray(raw).reshape(())[()]` is already a vector by the
        # time it answers: the record has to be read through `view(np.ndarray)`.
        native:np.ndarray = np.asarray(raw).view(np.ndarray)
        return native.reshape(())[()]
    value:object = np.asarray(raw).reshape(())[()]
    if not _VEC_RETURN_TYPES:
        # The host's own classes: a value slot holds the host layout (a 3-component vector
        # has three components there), which is what the caller gets back.
        from ...vec_types.layout import _host_classes

        for name, cls in _host_classes().items():
            _VEC_RETURN_TYPES.setdefault(str(np.dtype(cls.numpy_dtype())), cls)
    vector:object = _VEC_RETURN_TYPES.get(str(dtype))
    if vector is not None:
        return vector.from_buffer_copy(np.asarray(raw).tobytes())
    if kind == "c64" or kind == "c128":
        # A complex slot holds the complex layout, so the value is already a complex number.
        return complex(value)
    if kind == "bool":
        return bool(int(value))
    if kind in ("char", "uchar", "short", "ushort", "int", "uint", "long", "ulong"):
        return int(value)
    return float(value)


_VEC_RETURN_TYPES:Dict[str, object] = {}
