"""The element dispatch: `for x in <array>` is one work item per element.

A top-level `for` is the work item (see `dispatch_domain`), so an element loop declares the
same one-dimensional domain `range(<array>.shape[0])` does -- the value name is bound to the
element this work item owns, by value (`x = arr[i]`), exactly as `enumerate` binds its
second name.

The iterable has to be one the *device* can index: an array parameter, a created array, an
array member of the receiver. A python list of objects (the ray tracer's
`for hitable in self.hittables:`) has no device index, and it belongs in a device helper,
where a before-this-change walk is still a walk.
"""
from __future__ import annotations
import ast
from typing import Optional
from .notation import (
    DeviceType,
    Translated,
)
from .predicates import is_ptr


class _ElementDispatchMixin:

    def _element_magic_target(self, iter_node:ast.expr)->Optional[Translated]:
        """Resolve `for x in arr` at the top level: the array, and its pointer type."""
        if isinstance(iter_node, ast.Name):
            param:str = self._array_pointer_root(iter_node.id)
        elif (self.self_param and isinstance(iter_node, ast.Attribute)
                and isinstance(iter_node.value, ast.Name)
                and iter_node.value.id == self.self_param):
            param = f"_self_{iter_node.attr}"
        else:
            return None
        t:DeviceType = self._lookup(param)
        if not is_ptr(t):
            return None
        return param, t

    def _emit_element_dispatch(self, loop:ast.For, target_form:Translated)->None:
        """Emit `for x in arr` as one work item per element, `x` bound by value."""
        param, arr_t = target_form
        if not isinstance(loop.target, ast.Name):
            self._error(
                "the element dispatch binds one name: `for x in array`", loop.target)
        index_name:str = f"_{loop.target.id}_idx"
        value_name:str = loop.target.id
        self.work_item_indices = [index_name]
        self._define(index_name, "int", None)
        if self._opencl_syntax:
            self._emit(f"const int {index_name} = get_global_id(0);")
        else:
            self._emit(f"const int {index_name} = "
                       f"(int)(blockIdx.x * blockDim.x + threadIdx.x);")
        self._emit(f"if ({index_name} >= {self._shape_var(param, 0)})")
        self._emit("{")
        self._emit("    return;")
        self._emit("}")
        self._emit_blank()
        element_t:object = arr_t[1]
        self._define(value_name, element_t, loop.target)
        self._emit(f"{element_t} {value_name} = {param}[{index_name}];")
        self._visit_work_item_body(loop.body)
        self.work_size_dims = [(param, 0)]


__all__ = [
    "_ElementDispatchMixin",
]
