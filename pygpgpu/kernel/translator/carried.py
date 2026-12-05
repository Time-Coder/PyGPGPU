"""The carried-scalar machinery of the phase split: one launch-wide slot per accumulated local.

A scalar initialized above the magic loop and updated inside it is ONE location for the whole
launch, not one per work item -- the reduction shape every tutorial starts with, and the
quietest way a kernel can differ from python. `_carried_scalars` finds such a name,
`_bind_carried_scalars` gives it a one-element buffer parameter (the same shape a writable
outer scalar uses: the body reads and writes `name[0]`, and the host reads the final value
back), and `_non_atomic_writes` refuses the plain store into it that would race.
"""
from __future__ import annotations

import ast
from typing import Dict, List, Optional, Set

from .dispatch_domain import (
    _magic_loop_index,
)
from .notation import (
    DeviceType,
    PTR,
)
from .walk import (
    _assigned_name_of,
    _creation_target_of,
)


class _CarriedScalarsMixin:
    """The carried-scalar scan and binding; composed into `FunctionTranslator`."""

    def _bind_carried_scalars(self, body:List[ast.stmt])->None:
        """Give every `carried` local a one-element buffer parameter instead of a device `T`.

        The parameter is appended in the same trailing position an outer value uses, and it
        is writable, so the body reads and writes it through the pointer and the host reads
        the final value back after the launch.
        """
        names:List[str] = list(self._carried_scalars(body))
        # Names the whole body carried that this phase initializes or writes: the read that
        # made them shared lives in a later pass, which this phase's slice no longer shows.
        hint:Set[str] = set(self.phase_carried_hint)
        params:Set[str] = self._loop_parameter_names()
        magic_index:int = _magic_loop_index(body, params)
        written:Set[str] = set()
        for stmt in body[magic_index if magic_index < len(body) else len(body):]:
            for node in ast.walk(stmt):
                if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                    written.add(node.target.id)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            written.add(target.id)
        for name in sorted(hint):
            if name not in names and name in written:
                names.append(name)
        for name in names:
            declared:DeviceType = self._lookup(name)
            if declared is not None:
                continue
            # The slot is the carried value's own width: the initializer above the loop
            # (`total = 0.0` is a float, `total = 0` an int) says what python answers,
            # and the atomic below is typed the same way. The slot used to be `int` for
            # every carrier, which made a float sum's `atomicAdd` an int atomic -- the
            # contributions were truncated (`0.5 + 0.25` answered 0), and the
            # interpreter, which runs python's own arithmetic, answered 0.75.
            element_t:object = "int"
            init_stmt:Optional[ast.stmt] = next(
                (stmt for stmt in body[:_magic_loop_index(body, params)]
                 if _assigned_name_of(stmt) == name), None)
            if init_stmt is not None:
                init_value:Optional[ast.expr] = _creation_target_of(init_stmt)
                if isinstance(init_value, ast.Constant):
                    if isinstance(init_value.value, float):
                        element_t = self.type_map.get("float", "float")
                    elif isinstance(init_value.value, int) \
                            and not isinstance(init_value.value, bool):
                        element_t = self.type_map.get("int", "int")
            self.carried_scalars.append(name)
            self.params.append((name, (PTR, element_t)))
            self._define(name, ("carried", name), body[0])


    def _carried_scalars(self, body:List[ast.stmt])->List[str]:
        """The locals assigned *above* the magic loop and written *inside* it.

        Such a name is a device `T` today, so every work item accumulates into its own copy
        and the result is one work item's partial sum rather than the whole one -- silently,
        because nothing about the shape of the program looks wrong. Python has one `total`:
        it is initialized once, then updated by every iteration in turn.

        Carrying it as a one-element array is the same shape the framework already uses for a
        writable outer scalar (`T*`, read and written through the pointer), so the device
        shares one location across the whole launch and the host can read the final value.
        The statements above the loop still run on the host -- that is where the initial
        `total = 0` comes from -- and the kernel receives the slot, not the value.
        """
        magic_index:int = _magic_loop_index(body, self._loop_parameter_names())
        initialized:Dict[str, ast.stmt] = {}
        for stmt in body[:magic_index]:
            name:Optional[str] = _assigned_name_of(stmt)
            if name is None:
                continue
            initialized[name] = stmt
        written:set = set()
        for stmt in body[magic_index:]:
            for node in ast.walk(stmt):
                if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                    written.add(node.target.id)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            written.add(target.id)
        # Only a name the loop's *result* carries needs the shared location: one whose value
        # is still read after the loop. A name used only inside the loop is each work item's
        # own scratch, and making it shared would turn a per-item value into a race -- the
        # behaviour is deterministic today and would stop being so.
        # Everything after the loop *itself*: the loop's body runs once per work item, so a
        # name read there is per-item scratch, while one read after the loop is the value the
        # launch is supposed to have produced.
        after:List[ast.stmt] = body[magic_index + 1:]
        used_after:set = {
            node.id for stmt in after for node in ast.walk(stmt)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
        carried:List[str] = []
        for name in initialized:
            if name in written and name in used_after:
                carried.append(name)
        return carried


    def _non_atomic_writes(self, body:List[ast.stmt], names:List[str]) -> List[ast.stmt]:
        """The statements inside the loop that *store* one of ``names`` without `+=`.

        A carried slot is one location for the whole launch, so a plain store there is a
        race: every work item overwrites it, and the value that survives is whichever
        finished last. `total += x[i]` is fine (it becomes an atomic), and so is a
        conditional update built on it; `best = x[i]` inside an `if` is not, and it has to be
        refused because it compiles and then answers one work item's number.
        """
        if not names:
            return []
        magic_index:int = _magic_loop_index(body, self._loop_parameter_names())
        if magic_index >= len(body) or not isinstance(body[magic_index], ast.For):
            # A gid-style body has no magic loop, so there is no per-item region to check.
            return []
        loop:ast.For = body[magic_index]
        offenders:List[ast.stmt] = []
        for stmt in loop.body:
            for node in ast.walk(stmt):
                if not isinstance(node, ast.Assign):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in names:
                        offenders.append(node)
        return offenders
