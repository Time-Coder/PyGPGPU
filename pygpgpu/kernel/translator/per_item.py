# The per-item race refusals: K-02, K-03 and K-04, the shapes whose device
# answer silently differs from python because the statement's meaning comes
# from the iterations *before* the current one -- a running scalar, or another
# element of the same array.
from __future__ import annotations

import ast
from typing import Dict, List, Set, Tuple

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
    # K-25: the branch-assigned reads, keyed by the READ's line. Empty until the magic-loop
    # scan fills it, so a body with no magic loop refuses nothing (see
    # `_scan_branch_assigned_reads`).
    _branch_assigned_reads:"Dict[int, Tuple[str, ...]]" = {}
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
        # K-25: the branch-assigned locals whose read the device cannot answer (see
        # `_scan_branch_assigned_reads`). Everything a work item enters the body WITH -- the
        # kernel's parameters, the loop's own index names, the names the host region bound,
        # and the builtin/device names -- is bound on entry and never a branch-assigned local.
        self._branch_assigned_reads = _scan_branch_assigned_reads(
            loop.body if isinstance(loop, ast.For) else [], set(self._per_item_above_init),
            self._names_bound_on_entry(loop))

    def _names_bound_on_entry(self, loop:ast.stmt)->Set[str]:
        """The names every work item enters the dispatch body WITH (K-25's entry set).

        The kernel's parameters (through its positional list), the dispatch loop's own index
        names, the host-region bindings the launch passes in, and every name the translator
        resolves WITHOUT a local -- the builtins, the index vectors, the module constants.
        The last group is read off the scope the translator has already built: a name that
        resolves to a type is bound, and one that resolves to nothing is a local the body
        assigns later (or an unknown name, which another refusal names).
        """
        bound:Set[str] = set(self.params and [name for name, _ in self.params] or [])
        bound.update(self.outer_vars)
        bound.update(self.host_values)
        bound.update(self.host_scalars)
        bound.update(self.host_region_values)
        bound.update(self._scene_parameter_aliases)
        # A gap value of a multi-pass body is declared on the phase's scope (`("carried",
        # name)`, see _translate_phase_kernels) BEFORE this walk, while the parameter list
        # gains it only after `_translate_magic_loop` returns -- and the launch passes the
        # slot either way. A read of one inside the loop is a read of a value every work
        # item enters the body with, exactly like a parameter's.
        for scope in self.scopes:
            for name, binding in scope.items():
                if isinstance(binding, tuple) and len(binding) == 2 \
                        and binding[0] == "carried":
                    bound.add(name)
        if isinstance(loop, ast.For):
            bound.update(_target_names(loop.target))
        bound.update(self.work_item_indices)
        return bound

    def _refuse_branch_assigned_read(self, node:ast.Name)->None:
        """Refuse a read of a local that a path through the work item leaves unassigned (K-25).

        Python's rule is that a variable belongs to the FUNCTION, not to the block that first
        assigned it: `if a[i] > 0: v = 1.0` then `out[i] = v` reads, in the iteration that
        skipped the branch, the value the iteration BEFORE it left -- which is why plain
        CPython answers `[1, 1, 1, 1]` for `a = [1, -1, 5, -5]`. On the device every iteration
        is its own work item with a private local, so the skipped iteration reads the hoisted
        zero and answers `[1, 0, 1, 0]`. "The iteration before it" is another work item: a
        loop-carried dependency in iteration order, the same shape `out[i + 1] = out[i] + 1`
        is, which the package refuses as a race.

        The scan refuses a read whenever a path from the start of the work item to it does
        not assign the name -- UNLESS the nearest enclosing loop of the assignment is a SERIAL
        loop that certainly runs, so the value comes from an earlier iteration of the SAME work
        item (the `for j in range(4): if c: v = ...` / `out = v` shape, where the device
        already matches python). Giving the variable a value ABOVE the loop does not remove
        the leak (that is shape G), so the message names what does: assign in an `else`, or
        compute the value without a conditional.
        """
        if not self.in_work_item_body:
            return
        # The ORDER-based refusal (shape E: the read precedes any assignment) fires from
        # `_unknown_name_message` when the name is not yet in scope, and its message is the
        # one the decision keeps. So a name the translator has NOT bound yet is left to that
        # rule; this one is for a name that IS bound (a hoisted declaration) but whose value
        # a path through the work item does not provide.
        if self._lookup(node.id) is None:
            return
        node_line:int = int(getattr(node, "lineno", 0) or 0)
        if node.id in self._branch_assigned_reads.get(node_line, ()):
            self._error(
                f"'{node.id}' is assigned inside a branch and read unconditionally: python "
                f"makes the variable belong to the function, so the iteration that skips the "
                f"branch reads the value the iteration before it left -- but on the device "
                f"every iteration is its own work item with a private local, and \"the "
                f"iteration before it\" is another work item. This is a loop-carried "
                f"dependency in iteration order, which no device can compute. Assign in an "
                f"`else` (`v = 0.0` otherwise), or compute the value without a conditional",
                node)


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


#: The line numbers (keyed by the READ's line) of the names a path through the work item
#: leaves unassigned. A line can carry more than one such read, hence the tuple of names.
BranchAssignedReads = Dict[int, Tuple[str, ...]]


def _scan_branch_assigned_reads(body:List[ast.stmt], above:Set[str],
                                bound_on_entry:Set[str]=frozenset())->BranchAssignedReads:
    """The reads of locals that some path through the work item leaves unassigned (K-25).

    A forward walk over the statements carrying the set of names that are CERTAINLY assigned
    at the current point:

    * an assignment adds its target; a name that is a parameter or was assigned above the
      loop starts in the set, because every work item enters the body with it;
    * an `if` walks both branches and keeps only the names BOTH assign -- an `if` with no
      `else` therefore keeps nothing the body assigned, which is exactly shape A;
    * a SERIAL loop (`range` of a literal, or any loop whose count is not the dispatch) is
      walked twice: once with the entry set and once with the set the first pass ended with,
      so a read after the loop sees a value an earlier iteration of the SAME work item left.
      That is the B/C exemption -- the leak stays inside one thread and the device already
      matches python;
    * a read of a name NOT in the set is recorded against its line.

    A magic loop's body is what is walked, so the dispatch loop itself never appears here.
    `try`/`with` are not translated at all and are refused elsewhere; `break`/`continue`
    inside a serial loop are tolerated by walking the body as a straight sequence, which is
    the conservative direction for the exemption (a loop that breaks early can only have
    assigned FEWER names, and the read after it then refuses -- correct, since the device
    cannot know how many iterations ran).
    """
    assigned:Set[str] = set(above) | set(bound_on_entry)
    # A kernel PARAMETER and the loop's own index names are bound on entry to every work
    # item: a read of them is never "a path leaves it unassigned". Without this the scan
    # refused `a[i]` itself -- every parameter -- as a branch-assigned local.
    #
    # A name assigned ABOVE the loop (shape G) is seeded like any other, and the `if` below
    # then DROPS it again: an `if` with no `else` keeps only what both branches assign, so a
    # name the body re-assigns inside the branch leaves the `if` un-certain -- which is the
    # decision's point: a value above the loop does not remove the leak.
    result:BranchAssignedReads = {}
    # The entry set, kept beside the walk: a name bound on entry (a parameter, a value from
    # above the loop) that a branch overwrites is treated differently from one the body
    # assigned unconditionally before the branch -- see the `if` branch.
    _entry_certain:Set[str] = set(assigned)

    def walk(statements:List[ast.stmt], certain:Set[str], check:bool=True,
             exempt:frozenset=frozenset())->Set[str]:
        for stmt in statements:
            certain = _walk_one(stmt, certain, check, exempt)
        return certain

    def _walk_one(stmt:ast.stmt, certain:Set[str], check:bool=True,
                  exempt:frozenset=frozenset())->Set[str]:
        if isinstance(stmt, ast.Assign):
            # The value is read BEFORE the targets are bound (`x = x + 1` reads the old x),
            # so its reads are checked against the entry set first.
            if check and stmt.value is not None:
                _record_reads(stmt.value, certain, result, exempt)
            for target in stmt.targets:
                for name in _target_names(target):
                    certain.add(name)
            return certain
        if isinstance(stmt, ast.AugAssign):
            if check and stmt.value is not None:
                _record_reads(stmt.value, certain, result, exempt)
            for name in _target_names(stmt.target):
                certain.add(name)
            return certain
        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if check:
                _record_reads(stmt.value, certain, result, exempt)
            for name in _target_names(stmt.target):
                certain.add(name)
            return certain
        if isinstance(stmt, ast.If):
            # The test is evaluated on every path, so its reads are checked against the
            # entry set -- and then the two branches are merged by INTERSECTION.
            _record_reads(stmt.test, certain, result, exempt)
            after_body:Set[str] = walk(list(stmt.body), set(certain), check, exempt)
            if not stmt.orelse:
                # No `else`: a name the body assigns is certain after the `if` only when the
                # body had ALREADY assigned it unconditionally before the `if` --
                # `v = 0.0; if c: v = 1.5; out[i] = v` binds `v` on both paths, and the
                # branch only updates it. Two names are dropped instead:
                #   * one the body INTRODUCES in the branch (shape A: `if c: v = 1.0`), which
                #     is unbound on the skipped path;
                #   * one bound ABOVE THE LOOP (shape G), because every work item enters the
                #     body with the launch-wide value and the branch overwrites it per item --
                #     a value above the loop does not remove the leak.
                # A name a SERIAL loop enclosing this `if` assigns anywhere is kept as well:
                # inside that loop the carried value is python's own.
                introduced_or_above:Set[str] = (_assigned_in(list(stmt.body))
                                                - (certain - _entry_certain))
                return certain - (introduced_or_above - set(exempt))
            after_else:Set[str] = walk(list(stmt.orelse), set(certain), check, exempt)
            return after_body & after_else
        if isinstance(stmt, (ast.For, ast.While)):
            # A serial loop inside the work item: walk the body TWICE so a value an earlier
            # iteration leaves is visible to a read after the loop and inside it (B, C). The
            # loop's own bound/test is read on every path including the entry, so it is
            # checked against the entry set; the body's reads are checked only on the second
            # pass, which is the one that knows what an earlier iteration assigned.
            # The body is walked twice so a value an EARLIER iteration leaves is visible to a
            # later one (B, C: the leak stays inside one work item, and the device already
            # matches python). A name the body assigns ANYWHERE is exempt from the check for
            # the whole loop: the first iteration may read it before the assignment, but
            # that is the carried shape the exemption exists for, and the device answers
            # python's value for it because both run in one thread.
            if isinstance(stmt, ast.For):
                _record_reads(stmt.iter, certain, result, exempt)
                certain = set(certain) | set(_target_names(stmt.target))
            else:
                _record_reads(stmt.test, certain, result, exempt)
            exempt:Set[str] = _assigned_in(list(stmt.body))
            # Pass 1 collects what the body assigns (no read checks). Pass 2 checks the
            # reads, with the loop-assigned names exempt inside the loop; the set it returns
            # is what the code AFTER the loop may read with certainty.
            second:Set[str] = walk(list(stmt.body), set(certain), True, frozenset(exempt))
            return second
        # Any other statement: its reads are checked, and its nested statements (a `return`
        # carrying an expression, an expression statement) are walked for their own reads.
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.expr):
                _record_reads(child, certain, result, exempt)
            elif isinstance(child, ast.stmt):
                certain = _walk_one(child, certain, check, exempt)
        return certain

    walk(body, assigned)
    return result


def _assigned_in(statements:List[ast.stmt])->Set[str]:
    """Every plain name a block assigns anywhere under it, through nested statements."""
    names:Set[str] = set()
    for stmt in statements:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    names.update(_target_names(target))
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                target:object = getattr(node, "target", None)
                if isinstance(target, ast.expr):
                    names.update(_target_names(target))
    return names


def _target_names(target:ast.expr)->List[str]:
    """The plain names an assignment target binds, following a tuple unpacking."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names:List[str] = []
        for element in target.elts:
            names.extend(_target_names(element))
        return names
    return []


def _record_reads(node:ast.expr, certain:Set[str], result:BranchAssignedReads,
                  exempt:frozenset=frozenset())->None:
    """Record every name read under `node` that `certain` does not cover.

    `exempt` is the set of names a SERIAL loop's body assigns anywhere: inside that loop
    they are the carried shape the K-25 exemption exists for, so their reads are not
    recorded even on the first-iteration pass.
    """
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load) \
                and child.id not in certain and child.id not in exempt:
            line:int = int(getattr(child, "lineno", 0) or 0)
            names:Tuple[str, ...] = result.get(line, ())
            if child.id not in names:
                result[line] = names + (child.id,)
