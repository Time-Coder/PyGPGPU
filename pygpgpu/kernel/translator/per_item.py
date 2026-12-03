# The per-item race refusals: K-02, K-03 and K-04, the shapes whose device
# answer silently differs from python because the statement's meaning comes
# from the iterations *before* the current one -- a running scalar, or another
# element of the same array.
from __future__ import annotations

import ast
from typing import List, Set

from .notation import (
    DeviceType,
)
from .predicates import (
    is_ptr,
)
from .walk import (
    _assigned_name_of,
)


class _PerItemStateMixin:
    # What the dispatch loop's body writes and what the statements above it initialize,
    # computed once per magic loop by `_scan_per_item_state`. Empty until that runs -- a
    # translator that never reaches a magic loop (a device helper, a gid-style body)
    # answers "nothing written", which is the safe reading there. Declared here, the
    # pattern the other mixins use, so a reader answers without `getattr`.
    _per_item_rmw_writes:Set[str] = set()
    _per_item_full_overwrites:Set[str] = set()
    _per_item_above_init:Set[str] = set()
    # The name whose own entry value the statement currently being translated reads:
    # an in-place update's self-reference (`acc = acc + x[i]`) is the accumulation
    # itself, not an observation of the running value, so the restart refusal must not
    # fire on it (the reads that OBSERVE the value do). Empty outside such a value.
    _per_item_suppressed_read:str = ""

    def _scan_per_item_state(self, body:List[ast.stmt], magic_index:int)->None:
        """Record what the dispatch loop's body writes, for the per-item refusals.

        Three shapes compute a value whose python meaning comes from the iterations
        *before* the current one, which one work item running alone cannot see:

        * a carried scalar read inside the loop races the atomic updates every other work
          item is making to the same slot (K-03);
        * a local initialized above the loop, updated in place (`acc += x[i]`, or the
          spelled-out `acc = acc + x[i]`) and read inside the loop, restarts from the
          initializer on every work item while python accumulates (K-03);
        * a scalar parameter assigned inside the loop is rebound per work item (K-02).

        The scan records the raw facts; the refusals fire where the read or the store is
        translated (`_refuse_per_item_read`, `_refuse_per_item_parameter_store`), so a
        branch dropped by the KERNEL_TRANSLATING switch costs nothing and a guard a store
        sits under can still be honoured by the store-side check.

        An update *in place* is an augmented assignment, or a plain assignment whose value
        reads the target (`acc = acc + x[i]` -- python evaluates the right-hand side
        against the entry value). A plain assignment whose value does not read the target
        is a full overwrite, which is what makes the standard per-item accumulator
        (`acc = 0.0` as the body's first statement, then `acc += ...`) correct: the
        overwrite resets the value python would also reset, so the scan exempts a name
        that receives one. A tuple target never carries iteration state -- python
        evaluates the whole right-hand side before it assigns -- so only plain names
        count.
        """
        loop:ast.stmt = body[magic_index]
        rmw:Set[str] = set()
        full:Set[str] = set()
        if isinstance(loop, ast.For):
            for node in ast.walk(loop):
                if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                    rmw.add(node.target.id)
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    target:object = (node.targets[0] if isinstance(node, ast.Assign)
                                     and len(node.targets) == 1 else
                                     getattr(node, "target", None))
                    value:object = getattr(node, "value", None)
                    if not isinstance(target, ast.Name) or value is None:
                        continue
                    if any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                           and n.id == target.id for n in ast.walk(value)):
                        rmw.add(target.id)
                    else:
                        full.add(target.id)
        self._per_item_rmw_writes = rmw
        self._per_item_full_overwrites = full
        self._per_item_above_init = {
            name for name in (_assigned_name_of(stmt) for stmt in body[:magic_index])
            if name is not None}

    def _refuse_per_item_read(self, node:ast.Name)->None:
        """Refuse the two reads whose device answer silently differs from python's.

        Called from `_visit_name`, which only ever sees Load-context names, so this is a
        read and not the store the assignment paths translate themselves.
        """
        name:str = node.id
        if not self.in_work_item_body:
            return
        if name == self._per_item_suppressed_read:
            return
        if name in self.carried_scalars:
            if name in self._per_item_rmw_writes:
                # One location for the whole launch, updated atomically by every work
                # item: a plain read here answers whichever update landed first, while
                # python's value at this read is the iterations before it.
                self._error(
                    f"'{name}' is one location shared by every work item (it is "
                    f"accumulated inside the loop and read after it), so reading it "
                    f"inside the loop races: the other work items are updating it "
                    f"concurrently, and python's value at this read depends on the "
                    f"iterations before it. Read the accumulated value after the loop, "
                    f"or keep the per-item running value in a separate variable "
                    f"initialized inside the loop body", node)
            return
        if (name in self._per_item_rmw_writes
                and name in self._per_item_above_init
                and name not in self._per_item_full_overwrites
                and not self._in_return_value):
            # Initialized above the loop and updated in place inside it: python's value
            # at this read carries the iterations before it, and a work item starts from
            # the initializer instead. A full overwrite inside the body exempts the name
            # (the standard per-item accumulator resets it first); a carried slot is the
            # branch above; a `return`'s own value is the claim machinery's, whose
            # first-return-wins semantics are pinned separately (see _visit_kernel_return).
            self._error(
                f"'{name}' is initialized above the magic loop and updated in place "
                f"inside it, so python's value at this read carries the iterations "
                f"before it -- a work item starts from the initializer instead, and the "
                f"device silently answers a different number. If the value is per-item "
                f"scratch, initialize it INSIDE the loop body (`{name} = 0.0` as the "
                f"body's first statement); if it is a running total read after the loop, "
                f"accumulate with `+=` and read it only after the loop", node)

    def _refuse_per_item_parameter_store(self, name:str, node:ast.AST)->None:
        """Refuse an assignment to a scalar parameter inside the magic loop (K-02).

        The parameter is one value per launch, but the statement runs once per work item,
        so the rebind is per item: python rebinds the function local and every later read
        (inside the loop, or in the host tail after it) sees the accumulated value, while
        the device starts every work item from the argument. Any store form counts -- the
        augmented spelling (`v += x[i]`) is the same rebinding with different syntax. A
        launch-wide store (`global X = ...`, a carried slot's initializer, a host value)
        keeps its own path, and so does a local -- only the parameter is one value the
        caller supplied.
        """
        if not self.in_work_item_body:
            return
        if name in self.outer_vars or name in self.host_scalars or name in self.host_values:
            return
        if name in self.carried_scalars:
            return
        if name not in dict(self.params):
            return
        binding:DeviceType = self._lookup(name)
        if not isinstance(binding, str):
            return
        self._error(
            f"'{name}' is a parameter, and this statement is inside the magic loop, so "
            f"the rebind is one copy per work item: python rebinds the function's local "
            f"and every later read sees the accumulated value, while each work item "
            f"starts from the argument -- the device silently answers a different "
            f"number. Compute the per-item value from the work item's own index (e.g. "
            f"`v = start * factor ** i`), walk the sequential steps in a serial loop "
            f"INSIDE the body (`for step in range(n): ...`), or accumulate into a local "
            f"initialized above the loop and read after it (`total = 0.0` above, "
            f"`total += ...` inside) -- that one becomes a single shared location "
            f"updated atomically", node)

    def _refuse_cross_element_read(self, target:ast.Subscript, node:ast.AST)->None:
        """Refuse a write to one element of an array that reads another (K-04).

        `x[i] = x[i + 1]` or `out[i + 1] = out[i] + 1` is a loop-carried dependency: each
        iteration's write feeds a neighbour's read, so python's sequential answer depends
        on the order. The work items run in parallel and nothing orders them -- the
        shifted array answered 99998 of 100000 elements differently from python, and
        `out[i + 1] = out[i] + 1` only matched by scheduling luck. The proof here is
        deliberately textual: the read's index expression has to *be* the write's (the
        same AST), which is what keeps `out[i] = out[i] * 2` and the gather spelling
        `out[idx[i]] = out[idx[i]] * 2` legal -- each work item provably touches its own
        element -- while any other read of the same array refuses.

        Only a *parameter* array fires (a private array created inside the body is one
        per work item, and its elements are this item's own; a work-group buffer's
        elements are the group's own). A device helper's body is not scanned: its
        translator never sets `is_kernel`, and a helper's serial walk over its own
        parameter may be exactly the sequential code the caller means.
        """
        if not self.is_kernel:
            return
        try:
            array:str = self._array_name(target.value)
        except SyntaxError:
            # A nested member (`self.row.values[0]`) has no array name this helper can
            # carry -- the store path already resolved it through the attribute
            # machinery, and the cross-element question only means anything between
            # two subscripts the same array name answers for.
            return
        if not array:
            return
        binding:DeviceType = self._lookup(array)
        if not (isinstance(binding, tuple) and is_ptr(binding)):
            return
        for sub in ast.walk(node):
            if not (isinstance(sub, ast.Subscript) and sub is not target):
                continue
            try:
                read_array:str = self._array_name(sub.value)
            except SyntaxError:
                # Not an array expression at all (`ray.at(t)["x"]`, a member read): the
                # cross-element question only means anything between two subscripts of
                # the same array.
                continue
            if read_array != array:
                continue
            if ast.dump(sub.slice) == ast.dump(target.slice):
                continue
            write_text:str = (ast.get_source_segment(self.source_text, target) or "")
            read_text:str = (ast.get_source_segment(self.source_text, sub) or "")
            self._error(
                f"this statement writes one element of '{array}' and reads a different "
                f"element of the same array ('{write_text}' stores, '{read_text}' "
                f"loads) inside the magic loop: the work items run in parallel, so the "
                f"read may see a value another work item has already overwritten, and "
                f"python's sequential answer is lost. Read the input from a separate "
                f"array (`y[i] = x[i + 1]`), or split the body into two passes (two "
                f"magic loops -- the first reads the array, the second writes it), "
                f"which the launch runs back to back", node)
