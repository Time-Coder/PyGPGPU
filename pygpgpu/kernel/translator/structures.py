from __future__ import annotations
import ast
from typing import (Dict, List, Optional, Tuple)
import numpy as np
from .notation import (
    Translated,
)
from .predicates import (
    is_image,
    is_ptr,
)
from .vectors import (
    _C_FIELD_TYPES,
    _vec_field_names,
    is_vec,
)


def _is_float_component_pointer(t: object, member_type: object) -> bool:
    """True when ``t`` is a pointer to the scalar component matching ``member_type``."""
    if not (is_ptr(t) and isinstance(member_type, str)):
        return False
    expected = {"float3": "float", "double3": "double"}.get(member_type)
    return expected is not None and t[1] == expected


def _is_ray_dtype(dtype: np.dtype) -> bool:
    from ...rt.hit import ray_dtype  # noqa: PLC0415 (import cycle)

    return dtype == ray_dtype()


def _ray_member_default(dtype: np.dtype, member: str) -> Optional[Tuple[str, object]]:
    """The default a ``Ray`` constructor fills into an omitted window member."""
    if not _is_ray_dtype(dtype):
        return None
    if member == "tmin":
        return "1e-3f", False
    if member == "tmax":
        return "3.402823466e+38f", False
    return None


class _StructuresMixin:

    def _structure_from_construction(self, target:type)->Optional[np.dtype]:
        """The structure a value built by this class call should become, or None.

        The members come from the body -- what it reads off the value and which methods it
        hands it to -- and the types from the constructor's own arguments. That work happens
        once, before the translator runs, in the same scan that handles an object argument;
        this only looks the answer up.
        """
        from .. import objects  # noqa: PLC0415

        dtype:Optional[np.dtype] = objects.constructed_structure(target)
        if dtype is None:
            return None
        return dtype


    def _is_structure_class(self, candidate:object)->bool:
        """Whether a global name is a `ctypes.Structure` subclass with a device layout."""
        from .. import structs  # noqa: PLC0415

        return structs.structure_dtype_of(candidate) is not None


    def _visit_structure_constructor_call(self, node:ast.Call,
                                          candidate:object)->Translated:
        """A structure constructor called with keywords: `Ray(origin=p, direction=d)`.

        A member name is a keyword, exactly as python's ctypes spelling addresses one, and
        the positional arguments come first in declaration order -- the same shape
        `ctypes.Structure.__init__` accepts.

        ``candidate`` is either a declared class or the dtype a plain class was synthesized
        into. For the latter the positional arguments are matched through the class's
        constructor parameters, not the field order: the fields are sorted by name, so the
        first argument is not necessarily the first field.
        """
        from .. import objects, structs  # noqa: PLC0415

        parameters:List[str] = []
        if isinstance(candidate, np.dtype):
            # A plain class the scan synthesized: the dtype IS the layout -- there is no
            # ctypes.Structure behind it to derive one from.
            dtype:Optional[np.dtype] = candidate
            owner:Optional[type] = structs.declared_class(dtype)
            if owner is not None:
                parameters = objects.constructed_parameters(owner)
        else:
            dtype = structs.structure_dtype_of(candidate)
            parameters = list(dtype.names or ()) if dtype is not None else []
        if dtype is None:
            self._error(f"'{ast.unparse(node.func)}' is not a structure type", node)
        order:List[str] = list(dtype.names or ())
        members:Dict[str, object] = structs.member_types(dtype, self.backend)

        def visit_value(member: str, expression: ast.expr) -> Translated:
            member_t = members.get(member)
            if is_vec(member_t) and isinstance(expression, (ast.Tuple, ast.List)):
                elements = [self._visit_expression(item) for item in expression.elts]
                fields = _vec_field_names(member_t)
                if len(elements) != len(fields):
                    self._error(
                        f"{ast.unparse(node.func)} member '{member}' needs "
                        f"{len(fields)} components, got {len(elements)}", expression)
                parts = []
                for index, (code, element_t) in enumerate(elements):
                    slot_type = _C_FIELD_TYPES[(str(member_t), fields[index])]
                    parts.append(code if element_t == slot_type
                                 else f"(({self._device_type(slot_type)})({code}))")
                return self._vec_maker(str(member_t), ", ".join(parts)), member_t
            return self._visit_expression(expression)

        args:List[Translated] = []
        supplied:Dict[str, Translated] = {}
        for position, expression in enumerate(node.args):
            if position >= len(parameters):
                self._error(
                    f"{ast.unparse(node.func)}() takes at most {len(parameters)} positional "
                    f"arguments ({', '.join(parameters)}), got {position + 1}", node)
            member = parameters[position]
            value = visit_value(member, expression)
            args.append(value)
            supplied[member] = value
        for keyword in node.keywords:
            if keyword.arg is None:
                self._error("`**kwargs` cannot construct a structure", node)
            if keyword.arg not in order:
                self._error(
                    f"{ast.unparse(node.func)} has no member '{keyword.arg}' "
                    f"(available: {', '.join(order)})", keyword.value)
            if keyword.arg in supplied:
                self._error(
                    f"member '{keyword.arg}' supplied twice in {ast.unparse(node.func)}()",
                    keyword.value)
            supplied[keyword.arg] = visit_value(keyword.arg, keyword.value)
        # Hand the constructor the values keyed by member, so a member given as a keyword
        # does not shift the positional ones; omitted members are zeroed there.
        return self._emit_structure_constructor(structs.register(dtype), dtype,
                                                args, node, supplied=supplied)


    def _emit_structure_constructor(self, name:str, dtype:np.dtype,
                                    args:List[Translated], node:ast.expr,
                                    supplied:Optional[Dict[str, Translated]] = None
                                    )->Translated:
        """`Ray(origin, direction)` as a compound literal keyed by member name.

        A `ctypes.Structure` class describes a layout, so a call to it is a structure *value*
        -- what `np.zeros(1, dtype=Ray)` builds, without the array around it. The arguments
        are positional in declaration order, which is also the order python's
        `ctypes.Structure.__init__` assigns them.
        """
        from .. import structs

        if dtype not in self.private_structs:
            # The typedef has to be emitted even when the structure never appears in the
            # signature: a body that builds one locally still needs the type declared.
            self.private_structs.append(dtype)
        members:Dict[str, object] = structs.member_types(dtype, self.backend)
        order:List[str] = list(dtype.names or ())
        if supplied is None:
            supplied = {}
            # For a *declared* structure the layout is fixed, so too many arguments is the
            # clear error it always was. For a structure a body's plain class was synthesized
            # into, the members are what the body reads -- `Ray(origin, direction)` builds
            # two, and a body reading only `origin` describes a one-member structure -- so
            # the unread arguments are dropped, the way python itself leaves an attribute
            # nobody mentions unassigned.
            parameters:List[str] = order
            if dtype in self.plain_class_dtypes:
                owner:Optional[type] = structs.declared_class(dtype)
                if owner is not None:
                    from .. import objects  # noqa: PLC0415

                    parameters = objects.constructed_parameters(owner) or order
                if len(args) > len(parameters):
                    args = args[:len(parameters)]
            elif len(args) > len(order):
                self._error(
                    f"{name}() takes at most {len(order)} arguments "
                    f"({', '.join(order)}), got {len(args)}", node)
            for position, (code, t) in enumerate(args):
                member:str = parameters[position]
                supplied[member] = (code, t)

        parts:List[str] = []
        positional_parts:List[str] = []
        if _is_ray_dtype(dtype):
            for required in ("origin", "direction"):
                if required not in supplied:
                    self._error(
                        f"Ray(origin, direction[, tmin][, tmax]) requires '{required}'",
                        node)
        try:
            from ...rt.prim import prim_hit_dtype

            is_prim_hit = dtype == prim_hit_dtype()
        except Exception:      # noqa: BLE001 - rt import is optional for older callers
            is_prim_hit = False
        for member in order:
            if member not in supplied:
                if is_prim_hit and member == "_hit":
                    # A constructed PrimHit is a present (valid) hit; `return None`
                    # lowers to the zero record with `_hit == 0`.
                    parts.append("._hit = 1")
                    positional_parts.append("((unsigned int)(1))")
                    continue
                default:Optional[Tuple[str, object]] = _ray_member_default(dtype, member)
                if default is not None:
                    code, _unused = default
                    parts.append(f".{member} = {code}")
                    positional_parts.append(code)
                    continue
                # A missing member is zero, which is what a C aggregate does with an
                # unmentioned field; it keeps `Ray(origin)` working. CUDA/HIP are C++ and
                # cannot skip a field in a positional initialiser, so they spell the zero
                # out; OpenCL uses designated initialisers and simply omits it.
                positional_parts.append(self._zero_value(members[member]))
                continue
            code, t = supplied[member]
            converted:str = self._structure_member_value(name, member, members[member],
                                                         code, t, node)
            parts.append(f".{member} = {converted}")
            positional_parts.append(converted)

        if self._opencl_syntax:
            # OpenCL C is C99, so a designated initialiser names the members it sets.
            return f"(({name}){{{', '.join(parts)}}})", name
        # HLS C++ is C++14 (no designated initialisers): the positional braced aggregate
        # `{...}` is the one form, the same one CUDA and HIP emit below.
        # CUDA and HIP compile as C++, where designated initialisers arrived only in C++20
        # (NVRTC is older); a braced aggregate takes its members in declaration order.
        # Metal compiles as C++ too, but Apple's clang miscalculates a constructor whose
        # arguments are long comma/paren expressions (observed on MSL 3.2: a
        # `float3(exp(...), exp(...), exp(...))` with heavily parenthesised arguments
        # answered one argument's value in every component). A local per component keeps
        # each argument in its own initialiser, which every C++ compiler evaluates
        # correctly. The temps hoist to the function's top (see _hoist_declaration).
        if self._metal_syntax:
            temps:List[str] = []
            for index, expr in enumerate(positional_parts):
                temp:str = f"_{name}_{index}_ctor"
                self._hoist_declaration(temp, name, zero=None)
                self._emit(f"{temp} = {expr};")
                temps.append(temp)
            return f"{name}({', '.join(temps)})", name
        return f"({name}{{{', '.join(positional_parts)}}})", name


    def _zero_value(self, member_type:object)->str:
        """The zero of a member's device type, for an omitted constructor argument."""
        from .. import structs

        if is_ptr(member_type):
            # A sub-array member (the layout's explicit padding, or a declared
            # `ctypes` array field) reads as a pointer for indexing, but an aggregate
            # literal cannot take a bare `0` for an array member: NVRTC refuses it, and
            # every later slot then shifts left by one, so the next vector lands on the
            # pad's bytes ("no suitable conversion from float3 to unsigned char"). The
            # zero is a braced list, which both fills the array and keeps the slot count.

            element:object = member_type[1]
            if not is_vec(element) and not is_image(element):
                if isinstance(element, str) and structs.dtype_for(element) is not None:
                    return self._zero_value(element)
                return "{0}"
            # A vector's array member would be spelled per element, but a vector member
            # itself is handled above; reaching here with a vector element means a
            # declared `float3 xs[4]` field, which the constructor refuses elsewhere.
            return "{0}"
        if is_vec(member_type):
            return self._vec_maker(member_type,
                                   ", ".join("0" for _ in _vec_field_names(member_type)))
        if isinstance(member_type, str) and structs.dtype_for(member_type) is not None:
            dtype:object = structs.dtype_for(member_type)
            inner:str = ", ".join(self._zero_value(structs.member_types(dtype, self.backend)[m])
                                  for m in dtype.names or ())
            return f"({member_type}{{{inner}}})"
        return f"(({self._device_type(member_type)})(0))"


    def _structure_member_value(self, struct_name:str, member:str, member_type:object,
                                code:str, t:object, node:ast.expr)->str:
        """Coerce one constructor argument to the member's own device type."""
        from .. import structs

        if is_ptr(member_type):
            self._error(
                f"{struct_name}(...): member '{member}' is an array; assign its elements "
                f"after construction instead", node)
        if is_vec(member_type):
            if t != member_type:
                if _is_float_component_pointer(t, member_type):
                    parts = [f"({code})[{axis}]" for axis in range(3)]
                    return self._vec_maker(member_type, ", ".join(parts))
                self._error(
                    f"{struct_name}(...): member '{member}' is a {member_type}, got {t}", node)
            return code
        if isinstance(member_type, str) and structs.dtype_for(member_type) is not None:
            if t != member_type:
                self._error(
                    f"{struct_name}(...): member '{member}' needs a structure value, "
                    f"got {t}", node)
            return code
        if t == member_type:
            return code
        if member_type == "uchar" and self._member_is_bool(struct_name, member):
            # A bool member is stored as a byte, so assigning a float to it truncates --
            # `front_face = 0.99` became 0, and the branch reading it took the wrong way,
            # which showed as a missing colour channel. The conversion has to be boolean.
            return f"(({code}) != 0)"
        return f"(({self._device_type(member_type)})({code}))"


    def _member_is_bool(self, struct_name:str, member:str)->bool:
        """Whether a structure member's layout type is a bool."""
        from .. import structs  # noqa: PLC0415

        dtype:object = structs.dtype_for(struct_name)
        if dtype is None or member not in (dtype.names or ()):
            return False
        return np.dtype(dtype.fields[member][0]).name == "bool"


    def structure_dtypes(self)->List[object]:
        """Every structure dtype this translation mentions, in no particular order.

        Each entry is a bare dtype, or a ``(dtype, extent)`` pair when the mention is
        an array argument whose parameter name folds the element count in (see
        `infer_ctype`'s record-array branch). The caller emits one typedef block for
        the whole source, so the kernel and each helper contribute their own set and
        duplicates are dropped.
        """
        from .. import structs

        entries:List[object] = []
        for name, t in list(self.params):
            candidate:object = t[1] if is_ptr(t) else t
            if isinstance(candidate, str):
                dtype:object = structs.dtype_for(candidate)
                extent:Optional[int] = structs.registered_extent(candidate)
            else:
                dtype, extent = None, None
            if dtype is not None and (dtype, extent) not in entries:
                entries.append((dtype, extent))
        for dtype in self.private_structs:
            if (dtype, None) not in entries:
                entries.append((dtype, None))
        for entry in (self.return_layout or []):
            candidate = entry["type"]
            if isinstance(candidate, str):
                dtype = structs.dtype_for(candidate)
                extent = structs.registered_extent(candidate)
            else:
                dtype, extent = None, None
            if dtype is not None and (dtype, extent) not in entries:
                entries.append((dtype, extent))
        return entries


    def render_structure_typedefs(self)->str:
        """The `typedef`s for every structure this kernel's signature mentions.

        A structure is described by its numpy dtype, so the device type is generated rather
        than declared by the user. Nested structures come first (`render_structures` orders
        them), and a member that is a vector already has its device spelling.
        """
        from .. import structs

        return structs.render_structures(self.structure_dtypes(), self.backend)
