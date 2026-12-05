# What the interpreter needs to know about a body before it runs it.
from __future__ import annotations
from .magic import (
    Holder,
    _MAGIC_ENUMERATE,
    _MAGIC_RANGE,
    _dedented_ast,
    _globals_of,
    _gpu_attr,
    _nd_magic,
    _shape0_holder,
    _enumerate_holder,
)
import ast
from typing import Any, Callable, Dict, List, Optional
import numpy as np
from pygf import wrap_vector_array
from ..device_builtins import INDEX_BUILTINS



class PythonAnalysis:
    """What the serial runner needs to know about a kernel body."""

    def __init__(self) -> None:
        # Arrays the decorator's `domain=` named: the gid-style iteration domain.
        self.declared: List[Holder] = []
        # Work size derivable from the magic loop (reported by
        # gpu.get_global_size/get_local_size/get_num_groups).
        self.magic_form: Optional[str] = None
        self.magic_holder: Optional[Holder] = None
        # The body calls a gpu indexing builtin, so it dispatches on the work item.
        self.uses_index: bool = False



def analyse(func: Callable, self_param: str = "", domain: str = "") -> PythonAnalysis:
    """Inspect a kernel body for the two launch styles (never translates anything).

    ``domain`` is the parameter name `@kernel(domain=...)` declared, if any, so it seeds the
    analysis with that declaration instead of requiring the body to carry one.
    """
    analysis = PythonAnalysis()
    body: Optional[ast.FunctionDef] = _dedented_ast(func)
    if body is None:
        return analysis
    globals_of: Dict[str, object] = _globals_of(func)
    if domain:
        # A parameter is held as ("arg", <name>), the same shape the statement produces.
        analysis.declared.append(("arg", domain))

    for stmt in body.body:
        if not isinstance(stmt, ast.For):
            continue
        holder = _shape0_holder(stmt.iter, self_param)
        form = _MAGIC_RANGE
        if holder is None:
            holder = _enumerate_holder(stmt.iter, self_param)
            form = _MAGIC_ENUMERATE
        if holder is None:
            nd = _nd_magic(stmt.iter, self_param, globals_of)
            if nd is not None:
                form, holder = nd
        if holder is not None:
            analysis.magic_form = form
            analysis.magic_holder = holder
            break

    for node in ast.walk(body):
        if not isinstance(node, ast.Call):
            continue
        attr: Optional[str] = _gpu_attr(node, globals_of)
        if attr is None:
            continue
        if attr in INDEX_BUILTINS:
            analysis.uses_index = True

    return analysis



class _RecordElement:
    """One element of a record array, answering the ATTRIBUTE spelling as well.

    `rec[i]` on a numpy record array answers an `np.void`, which supports the subscript
    spelling (`rec[i]["i"]`) but has no attribute access at all -- so `rec[i].i` raised
    `AttributeError: 'numpy.void' object has no attribute 'i'` on the interpreter while every
    device backend answered the value (K-34). A record array is one of the two shapes the
    package documents for structures, and the attribute spelling is what a reader of numpy's
    own docs reaches for.

    The element is a view into the array, so a field store through it reaches the caller's
    data exactly as the device's store does.
    """

    __slots__ = ("_array", "_key", "_element")

    def __init__(self, array: "np.ndarray[Any, Any]", key: object,
                 element: "np.void[Any]") -> None:
        object.__setattr__(self, "_array", array)
        object.__setattr__(self, "_key", key)
        object.__setattr__(self, "_element", element)

    def __getattr__(self, name: str) -> object:
        names = self._array.dtype.names
        if names is not None and name in names:
            return self._element[name]
        raise AttributeError(
            f"'{type(self._element).__name__}' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: object) -> None:
        names = self._array.dtype.names
        if names is not None and name in names:
            # The element is a VIEW into the array, so assigning a field writes through to
            # the caller's data. Storing through `self._array[self._key]` instead would hand
            # back another wrapped element and recurse.
            self._element[name] = value
            return
        object.__setattr__(self, name, value)

    def __getitem__(self, key: object) -> object:
        return self._element[key]

    def __setitem__(self, key: object, value: object) -> None:
        # The subscript store (`rec[i]["i"] = v`) has to reach the array too, or the two
        # spellings would disagree about whether a write lands.
        self._element[key] = value

    def __repr__(self) -> str:
        return repr(self._element)


class _RecordArrayView(np.ndarray):
    """A record array whose elements answer the attribute spelling (see `_RecordElement`)."""

    def __getitem__(self, key: object) -> object:
        element = super().__getitem__(key)
        if isinstance(element, np.void):
            return _RecordElement(self, key, element)
        return element


class _IntegerStoreView(np.ndarray):
    """An integer array whose store of a FLOAT truncates and WRAPS like the device's cast.

    The device stores a float into an integer slot through a C conversion, and what it does
    is truncate toward zero and then reduce modulo the destination's width: 382.5 into a
    uint8 answers 126, 300.0 answers 44 and -1.0 answers 255. Numpy instead raised
    `OverflowError: Python integer 382 out of bounds for uint8`, so the ORACLE could not run
    the README Mandelbrot's `image[i, 0] = 255 * color.r` (K-27).

    Only a float value is touched: an integer source keeps numpy's own behaviour, which is
    the same modular wrap the device's integer store performs. A non-finite value answers 0,
    which is as defined as C's undefined conversion can be made -- and the backends disagree
    with each other past the intermediate's range anyway (see K-21).
    """

    def __setitem__(self, key: object, value: object) -> None:
        if isinstance(value, (float, np.floating)) and self.dtype.kind in "iu":
            bits: int = self.dtype.itemsize * 8
            modulus: int = 1 << bits
            number = float(value)
            if number != number or number in (float("inf"), float("-inf")):
                super().__setitem__(key, 0)
                return
            # Truncate toward zero, as C does, then reduce modulo the width: an unsigned
            # destination keeps the low bits, a signed one reads them as two's complement.
            wrapped: int = int(number) % modulus
            if self.dtype.kind == "i" and wrapped >= (modulus >> 1):
                wrapped -= modulus
            super().__setitem__(key, wrapped)
            return
        super().__setitem__(key, value)


def wrap_integer_store(value: object) -> object:
    """An integer-dtype array as the body should see it: a float store clamps (K-27)."""
    if not isinstance(value, np.ndarray):
        return value
    if value.dtype.kind not in "iu" or value.ndim == 0:
        return value
    return value.view(_IntegerStoreView)


def wrap_record_array(value: object) -> object:
    """A record-dtype array as the body should see it: elements that answer `.field`.

    A plain numpy record dtype has no element class to recover (unlike a `ctypes.Structure`
    dtype, whose elements are already live instances), so the array is viewed as a subclass
    that wraps each element. A view keeps every ndarray behaviour and writes through to the
    caller's own memory, so the interpreter's answer stays the oracle's.

    A dtype numpy itself answers with live elements is LEFT ALONE: a vector-dtype array's
    elements come back as real vector instances (`vectors[0]` is a `pygf.float3`, carrying
    the arithmetic and the vector functions a body calls), and viewing one as a record array
    would replace the element class -- a `float3` wrapped as a `_RecordElement` still read
    `.x` (the wrap forwards the field names) but refused `dot(a, b)` with pygf's TypeError,
    because the wrap carries no vector operations.
    """
    if not isinstance(value, np.ndarray):
        return value
    if value.dtype.names is None or value.ndim == 0:
        return value
    # The element-class probe is the gnp layer's own (`_element_class`, cached per dtype):
    # a dtype it recovers a class for is one whose elements numpy already builds live.
    from ...numpy.ndarray._numpy_api import _element_class

    if _element_class(value.dtype) is not None:
        return value
    return value.view(_RecordArrayView)


def as_host_array(value: object) -> object:
    """The value as the body should see it: records and vectors, not their carriers.

    A `ctypes.Structure` instance is a structure *value* and is passed through unchanged: it
    already answers both spellings a kernel body may use -- `p["i"]` (installed by
    `prepare_structure_classes`) and `p.i` (the ctypes attribute) -- whereas converting it to
    a record would throw the attribute form away. An array of that dtype is left alone too,
    since its elements read back as records.

    A `ctypes.Union` instance is the exception on some platforms: CPython there gives a
    union subclass no mapping slot at all, so a `__getitem__` assigned to the class
    dictionary is never reached and `p["i"]` raises "'U' object is not subscriptable"
    (see `structs._add_subscript_access`). The instance is wrapped in a proxy that
    answers the subscript itself and forwards everything else -- reads and writes --
    to the real union, which keeps the attribute spelling working too.

    A plain numpy record array is viewed so its elements answer `.field` as well as
    `["field"]` (see `wrap_record_array`, K-34).
    """
    from .. import structs

    if structs.union_needs_proxy(value):
        return structs.UnionProxy(value)
    wrapped: object = wrap_vector_array(value)
    wrapped = wrap_record_array(wrapped)
    return wrap_integer_store(wrapped)



def prepare_structure_classes(func: Callable[..., object]) -> None:
    """Give every `ctypes` structure or union class this function names a member subscript.

    The interpreter runs the body unchanged, so `ray["origin"]` needs to work on the
    instance the body constructed -- but nothing on this path inspects argument types, which
    is where a class would otherwise be registered. The body's own names are the reliable
    source: `Ray` is a global of the function, and its own module is what a body usually
    refers to.

    A union is a sibling of `ctypes.Structure`, not a subclass, so it is asked for through
    `is_ctypes_record` -- otherwise a union body that spells `p["i"]` had no subscript to
    reach and the interpreter backend alone failed on a kernel every device backend ran.
    """
    import sys

    from .. import structs

    namespace: dict = getattr(func, "__globals__", {}) or {}
    for value in list(namespace.values()):
        if isinstance(value, type) and structs.is_ctypes_record(value):
            structs.register_class(value)
    for value in list(vars(sys.modules["builtins"]).values()):
        # `ctypes.Structure` itself, which a body may name -- harmless, already a class.
        if isinstance(value, type) and structs.is_ctypes_record(value):
            structs.register_class(value)
