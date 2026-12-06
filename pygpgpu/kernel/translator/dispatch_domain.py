"""Which loop is the launch: the one question every region split has to answer the same way.

A kernel body is divided into regions by its *dispatch* loop -- the statements above it run
once on the host, the loop's body runs once per work item, the statements after it are the
host tail. Four places ask where that loop is (the translator's own scan, `_outside_loops`,
`magic_loop_phases`, and the launcher's host-region split), so the question lives here once
and each of them calls in.

That is not a tidiness argument. When two of them disagree, the failure is silent: a
statement lands in the host region on one path and in device code on the other, and the
symptom is a name that is simply undefined at run time (or worse, a host side effect applied
twice) rather than an error naming the rule.

**The answer is positional: a top-level `for` IS the work-item dispatch.** Classifying the
loop by its *count* was tried and abandoned -- `range(n)` over a parameter, `range(N)` over a
module constant, `range(self.width)` over a receiver member, `range(8)` over a literal --
because the rule a reader would state ("the count is a value the call supplies") and the
rule the translator can check disagree exactly at the spellings users write, and guessing
wrong is silent in both directions: a domain demoted to a walk runs the whole body on one
thread, and a walk promoted to a grid repeats a phase once per work item. Position has none
of that ambiguity, so the iterator's own shape is the loop's business: `range(8)`,
`range(count)` and `range(x.shape[0] - 1)` are all the same domain.

Two facts bound it:

* a **gid-style body** -- one that computes its own work-item id at its own level
  (`lane = get_global_id(0)`, `i = blockIdx.x * blockDim.x + threadIdx.x`, a reduction's
  `get_local_id(0)`) -- has no dispatch loop, because its whole body already IS one work
  item. Its top-level loops are its own walks, which is what the work-group memory pattern
  (`buf[blockIdx][l]`, `barrier()`) needs;
* a **nested** `for` is a walk, because it runs inside a work item.

So a serial walk belongs in one of two places: nested inside the work-item body, or in a
device helper (whose body is not a kernel and is never split into regions at all).
"""
from __future__ import annotations
import ast
from typing import (Callable, List, Set, Tuple)


# The work-item queries a gid-style body computes its own position with. `get_global_id`
# and friends are calls; `blockIdx`/`threadIdx`/`blockDim`/`gridDim` are CUDA's index values.
# The inline-block refusal (`inline_kernels/site.py`) reads the same table, so "this body
# reads a work item" has one definition.
_INDEX_ID_CALLS:Set[str] = {
    "get_global_id", "global_id", "get_global_size", "get_global_offset",
    "get_local_id", "get_local_size", "get_group_id", "get_num_groups", "get_work_dim",
}
_INDEX_ID_VALUES:Set[str] = {"blockIdx", "threadIdx", "blockDim", "gridDim"}


def _parameter_names_of(func:Callable)->Set[str]:
    """The python parameter names of a function, `self`/`cls` included.

    The kernel's own parameters are what a graph node's argument mapping and the launch
    binding are checked against, and every scan that reads a body wants them *before*
    translation: the translator's parameter list is built while the body is walked, so it
    does not exist yet when a body is classified.
    """
    code:object = getattr(func, "__code__", None)
    if code is None:
        return set()
    varnames:Tuple[str, ...] = tuple(getattr(code, "co_varnames", ()) or ())
    positional:int = int(getattr(code, "co_argcount", 0) or 0)
    keyword_only:int = int(getattr(code, "co_kwonlyargcount", 0) or 0)
    # A code object lays its parameters out first -- positional, then keyword-only -- and the
    # body's own locals after them, so the two counts are the whole answer.
    return set(varnames[:positional + keyword_only])


def _is_work_item_id(node:ast.AST)->bool:
    """True for one node that reads a work-item id.

    By name and not by object: this scan runs on source alone, before any tree is
    translated, and the two spellings a body writes are the bare call
    (`get_global_id(0)`) and CUDA's index value (`blockIdx.x`). An attribute tail
    (`pygpgpu.get_global_id(...)`) counts too, so an import spelling cannot hide a
    gid-style body from the scan.
    """
    if isinstance(node, ast.Call):
        func:ast.expr = node.func
        if isinstance(func, ast.Name):
            return func.id in _INDEX_ID_CALLS
        return isinstance(func, ast.Attribute) and func.attr in _INDEX_ID_CALLS
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        return node.id in _INDEX_ID_VALUES
    return False


def _is_gid_style(body:List[ast.stmt])->bool:
    """True when this body computes its own work-item id at its own level.

    A top-level loop's body is skipped: an id read there belongs to the work item the loop
    dispatches (`buf[blockIdx][i]`), not to the body's own level. Everything else is walked
    whole, so an id inside a top-level `if` still counts -- those statements run once per
    work item, which is exactly what makes the body gid-style.
    """
    for stmt in body:
        if isinstance(stmt, ast.For):
            continue
        for node in ast.walk(stmt):
            if _is_work_item_id(node):
                return True
    return False


def _dispatch_indexes(body:List[ast.stmt])->List[int]:
    """The indexes of the top-level statements that are work-item dispatches.

    Empty for a gid-style body, and empty for a body with no top-level loop (whose domain
    then comes from `@kernel(domain=...)` or the call's bracket).
    """
    if _is_gid_style(body):
        return []
    return [index for index, stmt in enumerate(body) if isinstance(stmt, ast.For)]


def _is_dispatch_loop(node:ast.AST, body:List[ast.stmt])->bool:
    """True when ``node`` is one of this body's dispatch loops."""
    if not isinstance(node, ast.For):
        return False
    return any(node is body[index] for index in _dispatch_indexes(body))


def _magic_loop_index(body:List[ast.stmt])->int:
    """The index of the outermost dispatch, or len(body) when the body has none.

    "Where does the body's host region end": statements before it run once, everything
    from it on runs per work item.
    """
    indexes:List[int] = _dispatch_indexes(body)
    return indexes[0] if indexes else len(body)


def _magic_loop_end(statements:List[ast.stmt])->int:
    """The index just past the statements that belong to the dispatch's body.

    A phase is `[header..., for-loop, after...]`, so everything from the loop onwards except
    its own body is the *gap* before the next phase -- the statements a body places between
    two dispatches. This is called on a phase slice, which is known to carry one loop, so it
    takes the first `for` positionally rather than asking `_is_gid_style` again.
    """
    for index, stmt in enumerate(statements):
        if isinstance(stmt, ast.For):
            return index + 1
    return len(statements)


def _outside_loops(body:List[ast.stmt])->List[ast.stmt]:
    """The top-level statements a body runs on the host, outside its dispatches.

    A single-loop body places all of them before the loop, but a body with several loops
    may also place one *between* two of them (`mid = np.zeros(4)` in a two-pass body), and
    the pass that reads such a value needs it bound on the host just the same.

    Only statements whose meaning is *host* work belong here. A serial `for` loop and an
    `if` block are per-work-item code that the device must run (every work item iterates
    its own slice, or tests its own lane), so they are left to the translator; returning
    them to the host would execute device-only builtins there -- `local_array_per_group` used
    under such a loop reported "only available inside a @kernel function body" for a body
    that plainly was one.
    """
    dispatches:List[int] = _dispatch_indexes(body)
    # A statement is host work only if the host can *execute* it. The body's gid-style loops
    # and its `if` blocks are per-work-item code: every work item iterates its own slice or
    # tests its own lane, so handing them to the host would run device-only builtins there.
    # A bare `for` / `If` is therefore never host code, with or without a dispatch loop;
    # everything else (a creation, a plain assignment) is, because its value has to exist
    # before the launch.
    per_item = (ast.For, ast.Return, ast.If)
    if not dispatches:
        # A gid-style body (or a body with no top-level loop): all of it is per-work-item
        # code, except the creations the host still has to build (see _creation_assignments),
        # which stay in the list.
        return [stmt for stmt in body if not isinstance(stmt, per_item)]
    # Everything before the first loop, plus the gap between consecutive loops: those are
    # the statements a body places outside its work-item dispatch, and a value bound there
    # (a created array, a scalar) is read by a later pass. Statements *after* the last loop
    # are excluded -- `return out` lives there and must keep its device meaning.
    outside:List[ast.stmt] = [stmt for stmt in body[:dispatches[0]]
                              if not isinstance(stmt, per_item)]
    for start, end in zip(dispatches, dispatches[1:]):
        outside.extend(stmt for stmt in body[start + 1:end]
                       if not isinstance(stmt, per_item))
    return outside


__all__ = [
    "_dispatch_indexes",
    "_is_dispatch_loop",
    "_is_gid_style",
    "_magic_loop_end",
    "_magic_loop_index",
    "_outside_loops",
    "_parameter_names_of",
]


def _positional_argument_names(func:object)->List[str]:
    """The python parameter names of a kernel, skipping the `self` parameter if present.

    Ordered, because the launch zips the names against the caller's positional
    arguments; `self`/`cls` are skipped, because a bound method's receiver is not an
    argument the caller passes. This is the launch-binding twin of
    `_parameter_names_of` above, which answers a set and keeps the receiver.
    """
    code:object = getattr(func, "__code__", None)
    if code is None:
        return []
    names:List[str] = list(code.co_varnames[:code.co_argcount])
    if names and names[0] in ("self", "cls"):
        return names[1:]
    return names
