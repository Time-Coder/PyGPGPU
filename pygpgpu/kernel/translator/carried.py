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
import functools
from typing import Callable, Dict, List, Optional, Set, Tuple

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


def _carried_scalars_of(func:Callable)->List[str]:
    """The carried scalar names one kernel's body carries, from source alone.

    The launch needs the set before the translator exists (its host-region snapshot has
    to leave a carried name out of the created/host values, see `_phase1`), so this is
    the scan the translator's own `_carried_scalars` performs, at module level: the names
    assigned above the magic loop, written inside it, and read after it.

    The answer is a fact about the *source*, so it is cached per function object: the
    launch path asks for it on every call, and the body's parse and its two walks are the
    largest fixed python cost a steady-state launch paid (measured at ~0.5 ms per call on
    the benchmark kernels). A function's source cannot change after it is defined, and an
    AD adjoint's registered tree is equally fixed (the transform registers it once), so
    the cached answer is the same one the live scan would give. `lru_cache` holds the
    function strongly, which is fine: the kernel object that owns it holds it too.
    """
    return _carried_scalars_scan(func)


@functools.lru_cache(maxsize=256)
def _carried_scalars_scan(func:Callable)->Tuple[str, ...]:
    from .dispatch_domain import _dispatch_indexes, _magic_loop_index
    from .source_text import parse_kernel_body

    try:
        tree:object = parse_kernel_body(func)
    except SyntaxError:
        return ()
    if not (tree.body and isinstance(tree.body[0], ast.FunctionDef)):
        return ()
    body:List[ast.stmt] = list(tree.body[0].body)
    magic_index:int = _magic_loop_index(body) if _dispatch_indexes(body) else -1
    if magic_index < 0:
        return ()
    initialized:Dict[str, None] = {}
    for statement in body[:magic_index]:
        name:Optional[str] = _assigned_name_of(statement)
        if name is not None:
            initialized[name] = None
    written:set = set()
    for statement in body[magic_index:]:
        for node in ast.walk(statement):
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                written.add(node.target.id)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        written.add(target.id)
    after:List[ast.stmt] = body[magic_index + 1:]
    used_after:set = {node.id for statement in after for node in ast.walk(statement)
                      if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    return tuple(name for name in initialized
                 if name in written and name in used_after)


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
        magic_index:int = _magic_loop_index(body)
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
            # The carried slot WINS over any binding a host-region pass may have made for
            # the same name: `total = np.int64(0)` above the loop is a dtype-constant call,
            # which the host builds as a scalar parameter -- but the loop updates the name
            # and the result is read after it, so the *slot* is what carries it (K-29).
            # Skipping a declared name here left the launch passing a by-value scalar the
            # device never wrote back: the kernel accumulated into a private `long total`
            # and the tail read the host's zero. Re-declaring the name as the slot replaces
            # the parameter binding (a later appended parameter shadows the host value in
            # `host_scalars`, whose declaration loop skips names the carried slot owns).
            # The slot is the carried value's own width: the initializer above the loop
            # (`total = 0.0` is a float, `total = 0` an int, `np.int64(0)` a long) says
            # what python answers, and the atomic below is typed the same way. The slot
            # used to be `int` for every carrier, which made a float sum's `atomicAdd` an
            # int atomic -- the contributions were truncated (`0.5 + 0.25` answered 0),
            # and the interpreter, which runs python's own arithmetic, answered 0.75.
            element_t:object = "int"
            init_stmt:Optional[ast.stmt] = next(
                (stmt for stmt in body[:_magic_loop_index(body)]
                 if _assigned_name_of(stmt) == name), None)
            init_value:Optional[ast.expr] = (
                _creation_target_of(init_stmt) if init_stmt is not None else None)
            if isinstance(init_value, ast.Constant):
                if isinstance(init_value.value, float):
                    element_t = self.type_map.get("float", "float")
                elif isinstance(init_value.value, int) \
                        and not isinstance(init_value.value, bool):
                    element_t = self.type_map.get("int", "int")
            elif self._is_numpy_constant_cast(init_value):
                # `np.int64(0)` / `np.float32(0.0)`: the user names the width. The same
                # scan the creation guard uses answers it (one definition), and the slot
                # is the named width -- without it the local was declared `int`, the
                # products wrapped, and the int64 store answered a different wrong number
                # from python's (K-29's named-width spelling).
                cast_name:str = init_value.func.attr
                element_t = self._named_width_of(cast_name)
            self.carried_scalars.append(name)
            self.params.append((name, (PTR, element_t)))
            self._define(name, ("carried", name), body[0])

    def _named_width_of(self, dtype_name:str)->DeviceType:
        """The device type name a numpy scalar spelling (`np.int64`) names."""
        from .type_map import DTYPE_MAP

        return DTYPE_MAP.get(dtype_name, "int")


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
        magic_index:int = _magic_loop_index(body)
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
        magic_index:int = _magic_loop_index(body)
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
