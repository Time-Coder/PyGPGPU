from __future__ import annotations
import ast
from typing import (Dict, List, Optional, Set, Tuple)
import numpy as np
from ..structs import dtype_for as structs_dtype_for, member_types as structs_member_types
from .notation import (
    BLOCK_ARRAY,
    DeviceType,
    OuterVarEntry,
    Translated,
    WORK_GROUP_VALUES,
    device_name,
)
from .vectors import (
    _C_FIELD_TYPES,
    _vec_component_name,
    _vec_field_names,
    _vec_registry,
    is_vec,
)
from .predicates import (
    is_image,
    is_int,
    is_ptr,
)
from .bounds import (
    out_of_range_reason,
    provable_extent,
)
from .walk import (
    _constant_int_of,
)


class _TargetsMixin:

    def _visit_target(self, target:ast.expr)->Translated:
        if isinstance(target, ast.Name):
            outer:Optional[OuterVarEntry] = self.outer_vars.get(target.id)
            if outer is not None:
                if not outer["writable"]:
                    self._error(
                        f"cannot assign to the outer variable '{target.id}': without a "
                        f"'nonlocal {target.id}' or 'global {target.id}' declaration this "
                        f"would create a local variable, shadowing the outer one", target)
                # A store through the parameter as `name[0]` rather than `(*name)`: both are
                # the same location, but only the subscript form is recognized as a write
                # by the static read/write analysis, which decides whether the value is
                # read back to the host.
                return f"{target.id}[0]", outer["type"]
            t:DeviceType = self._lookup(target.id)
            if t is None:
                self._error(f"variable '{target.id}' used before assignment", target)
            if isinstance(t, tuple) and len(t) == 2 and t[0] == "carried":
                # The carried slot is a one-element buffer (`T*`): a store goes through
                # `name[0]`, the read side's own spelling.
                return f"{device_name(target.id)}[0]", t
            if is_ptr(t):
                self._error(f"cannot assign to array parameter '{target.id}'", target)
            return target.id, t
        if isinstance(target, ast.Subscript):
            # A string subscript on a structure value writes a member: `s["i"] = 1` becomes
            # `s.i = 1`. It has to be recognized before the array path, which would reject a
            # structure base (it is a value, not a pointer).
            member:Optional[Translated] = self._struct_member_access(target)
            if member is not None:
                return member
            # A store into a work-group buffer: the same flattening as the read side.
            slice_code, slice_t = self._visit_expression(target.value)
            if isinstance(slice_t, tuple) and slice_t and slice_t[0] in WORK_GROUP_VALUES:
                element_code, element_t = self._visit_shared_index(slice_code, slice_t, target)
                return self._scalar_position(element_code, element_t, target)
            base_code, base_t = self._visit_array_target(target.value)
            index_code, _ = self._visit_subscript_index(target)
            self._record_element_write(target.value)
            return f"{base_code}[{index_code}]", base_t
        if isinstance(target, ast.Attribute):
            # `p.x = ...` on a structure value: a C member store. The read side already
            # handles attribute access on structures; this is its write twin. A written
            # object argument travels as a one-element record array, so the store goes
            # through the element (`p[0].x = ...`), which is what makes it reach the host.
            code:str
            t:object
            code, t = self._visit_expression(target.value)
            if isinstance(t, tuple) and is_ptr(t):
                dtype:object = structs_dtype_for(t[1])
                if dtype is None:
                    self._error(
                        f"cannot assign to '{ast.unparse(target)}': {t[1]} is not a "
                        f"structure the translator knows", target)
                # `box.total = v` is a call to the property's setter, next to the getter
                # the read side already answers.
                member_types:Dict[str, object] = structs_member_types(dtype, self.backend)
                if target.attr not in member_types:
                    self._error(
                        f"structure value has no member '{target.attr}' "
                        f"(available: {', '.join(member_types)})", target)
                # The static analysis sees a member expression, not a subscript, so it never
                # marks the array as written; without this flag the host would not read the
                # stores back. `atomic_targets` is exactly the force-writable channel.
                self.atomic_targets.add(target.value.id)
                if code.startswith("&"):
                    # A method's own receiver, by address: a plain pointer store.
                    return f"({code})->{target.attr}", member_types[target.attr]
                return f"({code}[0]).{target.attr}", member_types[target.attr]
            if is_vec(t):
                # A pygf vector's component store (`c.x = v`), the write twin of the
                # component read the attribute path already answers. The record layout is
                # the vector class's `_fields_`, and C spells the store on the value
                # itself -- the same statement the host runs on the very same object.
                component:str = _vec_component_name(target.attr)
                valid:Set[str] = set(_vec_field_names(_vec_registry()[t]))
                if len(component) == 1:
                    if component not in valid:
                        self._error(
                            f"vector type {t} has no component '.{target.attr}' "
                            f"(available: {''.join(sorted(valid))})", target)
                    return (f"({code}.{component})",
                            _C_FIELD_TYPES[(t, component)])
                # A swizzle store (`c.xy = uv`). OpenCL C takes the swizzle as an lvalue
                # natively; CUDA C has no swizzle lvalue at all -- a whole-vector
                # assignment would re-build the vector (`c = make_float3(...)`, which
                # cannot express a partial store without re-reading c twice), so the
                # components are what a CUDA source stores, one statement each (see
                # _emit_vec_member_store). A repeated component has no order python
                # would agree to (`c.xx = a, b` assigns twice), so it is refused.
                if len(set(component)) != len(component):
                    self._error(
                        f"swizzle '{target.attr}' repeats a component: a store would "
                        f"assign one component twice and python gives no order for that",
                        target)
                if self._opencl_syntax:
                    element:str = _C_FIELD_TYPES[(t, sorted(valid)[0])]
                    candidate:str = f"{element}{len(component)}"
                    if candidate not in _vec_registry():
                        self._error(
                            f"no vector type '{candidate}' to store through the swizzle "
                            f"'.{target.attr}'", target)
                    return (f"({code}.{component})", candidate)
                self._error(
                    f"cannot assign to '{ast.unparse(target)}': this backend has no "
                    f"swizzle lvalue; store the components one by one "
                    f"({code}.{component[0]} = ...; ...)", target)
            if is_vec(t) or not isinstance(t, str) or structs_dtype_for(t) is None:
                self._error(
                    f"cannot assign to '{ast.unparse(target)}': member stores need a "
                    f"structure value, and {t} is not one", target)
            member_types:Dict[str, object] = structs_member_types(structs_dtype_for(t), self.backend)
            if target.attr not in member_types:
                self._error(
                    f"structure value has no member '{target.attr}' "
                    f"(available: {', '.join(member_types)})", target)
            return f"({code}).{target.attr}", member_types[target.attr]
        self._error(f"unsupported assignment target: {target.__class__.__name__}", target)


    def _target_is_bool_member(self, target:ast.expr, target_t:object, value_t:object)->bool:
        """Whether a member store lands in a bool-typed field while holding a wider type."""
        from .. import structs  # noqa: PLC0415

        if not (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)):
            return False
        if value_t == "bool":
            return False
        base_t:DeviceType = self._lookup(target.value.id)
        struct_t:object = base_t[1] if is_ptr(base_t) else base_t
        dtype:object = structs.dtype_for(struct_t) if isinstance(struct_t, str) else None
        if dtype is None or target.attr not in (dtype.names or ()):
            return False
        return np.dtype(dtype.fields[target.attr][0]).name == "bool"


    def _visit_array_target(self, node:ast.expr)->Translated:
        code, t = self._visit_expression(node)
        if is_image(t):
            # An image keeps its own marker: indexing it means sampling, not
            # pointer arithmetic, so the caller decides from the marker.
            return code, t
        if not is_ptr(t):
            self._error("only array (numpy) and image arguments can be indexed", node)
        return code, t[1]


    def _record_subscript_indices(self, node:ast.Subscript, store:bool=False)->None:
        """Remember how many indices each array is subscripted with.

        A pointer parameter carries no rank, so the translator cannot tell whether
        ``out[i, j]`` addresses one element or selects a slice; the value passed at call
        time can. Recording the count here lets the launch compare it with the array's
        real shape instead of silently writing one element of a 3-D array (which is what
        ``out[i, j] = v`` used to compile into).

        A **store** is recorded apart from a read, because the two have different limits:
        a partial *read* selects a sub-array, which a work item cannot represent and is
        refused, while a partial *store* is python's broadcast -- the sub-array's elements
        are contiguous and the tail parameter carries their count (see `_tail_var`).

        The two therefore keep opposite extremes, and that is load-bearing:

        * a **read** keeps the **narrowest** spelling. `a[i]` on a 2-D array reads a *row*,
          and it is emitted as the flat offset `a.flat[i]` -- right only when the body never
          proves the array is 2-D. Keeping the widest spelling (`a[i, 0]` beside it)
          recorded 2, the launch's `count == rank` check passed, and the narrow read
          silently answered a flat element where python answers a row.
        * a **store** keeps the **widest** spelling, because only a count *above* the rank
          is a mistake there; a narrower one is python's broadcast and is legal.

        The line and column recorded are the ones the launch will blame, so for a read they
        are the narrowest occurrence's -- the subscript the refusal is about.
        """
        base:ast.expr = node.value
        name:str = ""
        if isinstance(base, ast.Name):
            name = base.id
        elif (self.self_param and isinstance(base, ast.Attribute)
              and isinstance(base.value, ast.Name) and base.value.id == self.self_param):
            name = f"_self_{base.attr}"
        else:
            return
        if not is_ptr(self._lookup(name)):
            return
        count:int = len(node.slice.elts) if isinstance(node.slice, ast.Tuple) else 1
        counts:Dict[str, int] = (self.subscript_store_indices if store
                                 else self.subscript_indices)
        previous:Optional[int] = counts.get(name)
        if store:
            replaced:bool = previous is None or count > previous
            counts[name] = count if previous is None else max(previous, count)
        else:
            replaced = previous is None or count < previous
            counts[name] = count if previous is None else min(previous, count)
        if replaced:
            # The spelling this record describes changed, so it is the one the launch must
            # blame. Its line is in the parsed copy's numbering, which `_body_frame`
            # converts back to the user's file, and the column is where the subscript
            # expression starts, so the caret underlines the indexing rather than the whole
            # statement.
            self.subscript_lines[name] = getattr(node, "lineno", 0) or 0
            self.subscript_columns[name] = getattr(node, "col_offset", 0) or 0
            self.subscript_texts[name] = ast.get_source_segment(self.source_text, node) or ""


    def _visit_subscript_index(self, node:ast.Subscript, tail:bool=False)->Translated:
        self._record_subscript_indices(node, store=tail)
        return self._flatten_index(node.slice, node.value, node, tail=tail)


    def _flatten_index(self, index:ast.expr, target:ast.expr,
                       node:ast.AST, tail:bool=False)->Translated:
        """One flat offset for an index that may name several axes.

        A tuple index (`a[i, j]`) is row-major flattening over the *declared* shape, which is
        why it needs the array's name; a scalar index is already a flat offset and is left
        alone, so the 1-D spelling keeps working on a multidimensional array.

        A **negative index** is python's from-the-end spelling, and emitting it raw was a
        silent out-of-bounds access: `a[-1]` read the word *before* the buffer and answered
        0.0 where python answers the last element, and `a[-1] = v` wrote outside the array.
        A constant negative index becomes `extent - n` at translation time; a computed one
        gets the same correction around a `%`-free select, so `i - n` cannot underflow into
        a neighbouring array. An extent of zero is python's own `IndexError` territory, so
        the expression is clamped to 0 rather than left negative (the caller's bounds guard
        already skips the work item when the array is empty).

        An atomic call passes the whole array as the target, so an atomic on a shared buffer
        must name the group's slice (`buf[blockIdx]`) rather than the buffer.
        """
        if isinstance(index, ast.Tuple):
            slice_shape:Optional[Tuple[int, ...]] = self._work_group_shape(target)
            if slice_shape is not None:
                # An atomic on a work-group buffer names that buffer as its array, and its
                # declared shape travels with the value, so the flattening needs no
                # `_shape_var`.
                dims:List[Tuple[str, object]] = [
                    (self._visit_expression(e), e) for e in index.elts]
                terms:List[str] = []
                for d, ((code, t), element) in enumerate(dims):
                    if not is_int(t):
                        self._error("array indices must be integers", node)
                    code = self._python_index(
                        code, element,
                        literal_extent=(slice_shape[d] if d < len(slice_shape) else None))
                    term:str = code
                    for inner in range(d + 1, len(dims)):
                        if inner >= len(slice_shape):
                            self._error(
                                f"this work-group buffer has {len(slice_shape)} dimension(s), "
                                f"so it cannot be indexed with {len(dims)}", node)
                        term = f"{term} * {slice_shape[inner]}"
                    terms.append(term)
                return " + ".join(terms), "int"
            if self._lookup(self._array_name(target)) is not None \
                    and isinstance(self._lookup(self._array_name(target)), tuple) \
                    and self._lookup(self._array_name(target))[0] == "shared":
                self._error(
                    "a per-group buffer is indexed by its group first, so pass the tuple after "
                    "the group: `buf[blockIdx][i, j]`", node)
            array_name:str = self._array_name(target)
            dims = [(self._visit_expression(e), e) for e in index.elts]
            terms = []
            for d, ((code, t), element) in enumerate(dims):
                if not is_int(t):
                    self._error("array indices must be integers", node)
                code = self._python_index(code, element, target, dim=d)
                term = code
                for inner in range(d + 1, len(dims)):
                    term = f"{term} * {self._shape_var(array_name, inner)}"
                terms.append(term)
            named:str = " + ".join(terms)
            if not tail:
                return named, "int"
            # A store through a partial index broadcasts: the named flattening is the
            # sub-array's first element, and the tail counts the contiguous elements
            # that follow it (1 when the index is full-rank).
            return f"(({named}) * {self._tail_expression(array_name, len(dims))})", "int"
        code, t = self._visit_expression(index)
        if not is_int(t):
            self._error("array index must be an integer", node)
        return self._python_index(code, index, target), t


    def _python_index(self, code:str, node:ast.expr,
                      target:Optional[ast.expr]=None, dim:int=0,
                      literal_extent:Optional[int]=None)->str:
        """A python index as the device reads it, with a constant negative index folded.

        `a[-1]` is python's last element, and the device has no such addressing: the index
        is a plain offset, so a raw `-1` reaches memory *before* the buffer. A constant
        negative index is therefore rewritten as `extent - n`, which is the element python
        names -- `a[-1]` and `a[n - 1]` are the same access, so the fold costs nothing.

        The extent is looked up **only** when the fold actually happens, and that matters
        beyond tidiness: `_shape_var` is what *registers* an extent parameter, so asking
        for one eagerly made every kernel subscript declare a shape it never read. A
        gid-style Metal body then grew an `_out_shape0` parameter it is defined not to
        have, and a 2-D one grew axis 0 as well as axis 1.

        A *computed* index is passed through unchanged, deliberately. Wrapping it in a
        sign test would evaluate the expression twice (wrong for a call or a subscript) and
        would put a select around every array access in every kernel to pay for a case that
        is an out-of-range index by python's own rules -- `a[k]` with a negative `k` is the
        same kind of mistake as `a[100]` on a short array, which the device has never
        bounds-checked either.

        A *literal* index is a different matter: when the extent is a number this launch
        already knows (a body-created array's constant shape, a work-group buffer's declared
        shape, a baked shape), the access is provably past the end and is refused here with
        both numbers, rather than reaching the device as a write into whatever the allocator
        placed next door (K-20). That costs nothing at run time, which is why Taichi and Warp
        both decline to check anything more: an out-of-range index is the caller's own bug,
        and a guard on every access would charge every kernel for it.
        """
        constant:Optional[int] = _constant_int_of(node)
        if constant is None:
            return code
        # Both signs are checked: a negative index inside `[-extent, -1]` is python's
        # from-the-end spelling and folds below, while one PAST the start has no element to
        # name -- the fold would clamp it to slot 0 and answer a number python never defined.
        self._refuse_provably_out_of_range(constant, target, dim, literal_extent, node)
        if constant >= 0:
            return code
        extent:Optional[str] = None
        if literal_extent is not None:
            extent = str(literal_extent)
        elif target is not None:
            try:
                extent = self._shape_var(self._array_name(target), dim)
            except SyntaxError:
                extent = None
        if extent is None:
            self._error(
                "a negative index needs the array's extent to count from the end, and "
                "the array this index addresses is not known here", node)
        # `extent - n` is python's answer. If the array is shorter than the index python
        # raises IndexError, and no work item can raise it, so the offset is clamped.
        needed:int = -constant
        return f"((({extent}) - {needed} >= 0) ? (({extent}) - {needed}) : 0)"

    def _refuse_provably_out_of_range(self, constant:int, target:Optional[ast.expr],
                                      dim:int, literal_extent:Optional[int],
                                      node:ast.expr)->None:
        """Refuse a literal index this launch can prove is outside its buffer.

        The extent has to be a NUMBER: `literal_extent` is the one a work-group buffer
        carries, and a binding's own declared shape is the other. A parameter array's extent
        is a launch value, so nothing can be proven and the index is left to the caller's
        own bounds -- which is the same position Taichi and Warp take, and the reason no
        per-access guard is emitted.
        """
        extent:Optional[int] = literal_extent
        name:str = "the array"
        # Only a plain NAME is resolved: a member (`bag.values`) or a subscript reaches this
        # method too, and `_array_name` refuses the shapes it cannot resolve -- calling it
        # here would turn a legal store into "unsupported array expression". The extents
        # that can be proven all hang off a name (`bodyarr`, a block-local declaration), and a
        # per-group slice arrives with its `literal_extent` already in hand.
        if extent is None and isinstance(target, ast.Name):
            array_name:str = target.id
            name = array_name
            binding:object = self._lookup(array_name)
            extent = provable_extent(binding, dim)
        if extent is None:
            return
        reason:Optional[str] = out_of_range_reason(constant, extent, name)
        if reason is not None:
            self._error(
                f"{reason}. The device has no bounds check, so this would write into "
                f"whatever memory sits next to the buffer and return normally; an index "
                f"the launch cannot prove wrong is left to your own bounds (a data-driven "
                f"index like `bins[image[i]]` is the caller's responsibility)", node)


    def _work_group_shape(self, node:ast.expr)->Optional[Tuple[int, ...]]:
        """The shape a work-group buffer was declared with, or None if it is not one.

        Both kinds answer, because both carry the same declared extents: a per-group buffer
        reaches its slice through the group subscript, a block-local one is already there.
        """
        if not isinstance(node, ast.Name):
            if not isinstance(node, ast.Subscript):
                return None
            if not isinstance(node.value, ast.Name):
                return None
            t:DeviceType = self._lookup(node.value.id)
            if isinstance(t, tuple) and len(t) == 5 and t[0] == BLOCK_ARRAY:
                return tuple(t[4])
            if not (isinstance(t, tuple) and len(t) == 5 and t[0] == "shared"):
                return None
            if not self._is_block_id_expression(node.slice):
                return None
            return tuple(t[4])
        t = self._lookup(node.id)
        if isinstance(t, tuple) and len(t) == 5 and t[0] == BLOCK_ARRAY:
            return tuple(t[4])
        return None
