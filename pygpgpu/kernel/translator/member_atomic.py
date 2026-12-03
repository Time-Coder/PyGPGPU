# The member atomic (K-09): an augmented store to a structure member is a
# read-modify-write on one launch-wide location, so it is the device atomic
# over the member's own address.
from __future__ import annotations

import ast
from typing import Dict, Optional, Tuple

from ..device_builtins import (
    emit_atomic,
    float_atomic_add_source,
)
from .notation import (
    DeviceType,
)
from .predicates import (
    is_float,
    is_int,
    is_ptr,
)


class _MemberAtomicMixin:

    def _member_augassign_target(self, node:ast.AugAssign)->Optional[Tuple[str, object]]:
        """The member of a structure pointer an augmented store updates, or None.

        `p.count += 1` (an object argument) and `self.count += 1` (the receiver) both
        name a field of ONE structure shared by every work item, so the update is a
        read-modify-write on a launch-wide location -- the same shape an outer scalar's
        `X += 1` is, and it needs the same answer: the device atomic over the member's
        own address. The plain C spelling either failed to compile (the object argument's
        structure is declared `const` because the static read/write analysis never sees
        the augmented store) or, for the receiver, compiled into a silent race.

        Only one level of member is recognized (`p.count`, `self.count`): a nested
        member's base is itself an attribute expression, and the plain path below
        handles -- or refuses -- it as it always did. A member that is not a field of
        the structure (a descriptor, an ndarray that travels as its own array parameter)
        answers None and keeps its existing path.
        """
        target:ast.expr = node.target
        if not (isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)):
            return None
        from .. import structs as _structs_module  # noqa: PLC0415

        base_id:str = target.value.id
        if self.self_param and base_id == self.self_param:
            receiver_t:DeviceType = self._lookup(self.self_param)
            receiver_dtype:object = (
                _structs_module.dtype_for(receiver_t[1])
                if isinstance(receiver_t, tuple) and is_ptr(receiver_t) else None)
            if receiver_dtype is None:
                return None
            member:str = self.self_struct_members.get(target.attr, target.attr)
            member_types:Dict[str, object] = _structs_module.member_types(
                receiver_dtype, self.backend)
            if member not in member_types:
                return None
            element:object = member_types[member]
            if not self._atomic_member_element(element):
                return None
            return (f"({self.self_param})->{member}", element)
        base_t:DeviceType = self._lookup(base_id)
        if not (isinstance(base_t, tuple) and is_ptr(base_t)):
            return None
        dtype:object = _structs_module.dtype_for(base_t[1])
        if dtype is None:
            return None
        member_types = _structs_module.member_types(dtype, self.backend)
        if target.attr not in member_types:
            return None
        element = member_types[target.attr]
        if not self._atomic_member_element(element):
            return None
        return (f"({base_id}[0]).{target.attr}", element)

    def _atomic_member_element(self, element:object)->bool:
        """Whether this member's type is one a device atomic can serve.

        A scalar (`int`, `float`) is; a nested structure or a vector is not -- and it
        must NOT take the atomic path at all: `self.cell += other` on a class-typed
        member is that class's `__iadd__` (the structure-operator machinery translates
        the call), and a vector member's update is its per-component spelling. Both
        were reaching the plain path before the member atomic existed, and answering
        None here keeps them on it.
        """
        from .. import structs as _structs_module  # noqa: PLC0415

        if _structs_module.dtype_for(element) is not None:
            return False
        from .vectors import is_vec  # noqa: PLC0415

        return not is_vec(element)

    def _visit_member_atomic_augassign(self, node:ast.AugAssign, op_name:str,
                                       atomic_name:str, member_lvalue:str,
                                       element_t:object)->None:
        """Emit a racy member update (`p.count += 1`) as the matching device atomic.

        The address is the member's own lvalue (`&((p[0]).count)`), so the spelling is
        the one `emit_atomic` already carries for an outer scalar's pointer -- the same
        call shape, one level deeper into the structure.
        """
        float_add:bool = (element_t == "float" and op_name == "Add")
        if not is_int(element_t) and not float_add:
            self._error(
                f"'{self._augassign_symbol(op_name)}=' on this structure member may be "
                f"written by several work items at once, and a {element_t} member has no "
                f"device atomic operation. Python would apply every contribution, so the "
                f"plain read-modify-write would lose some. Accumulate per work item into "
                f"a local and store the result once, or use an integer member", node)
        value_code, value_t = self._visit_expression(node.value)
        if not is_int(value_t) and not is_float(value_t):
            self._error(f"'{op_name}' needs a numeric value", node)
        # The augmented store is a member write the static analysis cannot see, so the
        # force-writable channel is what keeps the structure parameter off `const` --
        # the same registration the plain member store makes.
        self._record_member_write(node.target)
        if float_add and float_atomic_add_source(self.backend) \
                not in self.device_helpers:
            self.device_helpers.append(float_atomic_add_source(self.backend))
        call:str = emit_atomic(atomic_name, member_lvalue, "0", value_code,
                               element_t, self.backend,
                               pointer_code=f"&({member_lvalue})")
        self._emit(f"{call};")
