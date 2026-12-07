# What a `with inline, kernel(...)` block cannot mean, refused before anything is translated.
"""The capture-time refusals, one function per spelling a block cannot carry.

Everything here is refused *before* translation, because the alternative is a translator
message about syntax the user never believed they wrote. Each refusal states its reason and
names the spelling that works -- the repo-wide rule that a refusal is a fix, not a stop.

The refusals run in the order `capture` calls them: placement first (a block inside a kernel
body, a `domain=` on the head), then the head's own shape (an `as` target on the `inline`
item), then the body one walk at a time (one-line body, top-level jumps, `nonlocal`,
`await`/`yield`, `return`, a gid-style body, a lost tail local). The order matters only for
which message a doubly-invalid block reports; every refusal is independent.
"""
from __future__ import annotations

import ast
from typing import List

from ..translator.dispatch_domain import _INDEX_ID_CALLS


# The device builtins that mean "this body reads a work item of its own" are
# `dispatch_domain._INDEX_ID_CALLS`: the same table decides that a body is gid-style (so it
# has no dispatch loop) and that an inline block may not be one (it has no place to state a
# domain outside its body). One table, because two would drift.


def _refuse_a_block_inside_a_kernel_body()->None:
    """A block may not be written inside a `@kernel` body: that body is device code.

    The two backends used to disagree here, and the disagreement was silent. A device backend
    translates the body and refuses the `with` (`unsupported statement: With`), because a
    device has no `with`; the interpreter backend *runs* the body, so the block launched
    inside the outer loop and the outer kernel answered a different number. One spelling has
    to mean one thing everywhere, so it is refused where it can be caught on both: while the
    `with` head is entered, which happens inside the kernel's own execution.

    The python backend installs its launch frame for exactly the duration of a kernel call
    (`host_runtime.set_host_frame`), which is what makes that observable. A device backend
    never runs the body, so it never reaches here -- its translator reports the same thing in
    its own words, and both refuse rather than one computing.
    """
    from ..host_runtime import get_host_frame

    if get_host_frame() is not None:
        raise SyntaxError(
            "an inline kernel block cannot be written inside a @kernel body: that body is "
            "already device code, so it has no `with` statement and no second launch. Write "
            "the block at the launch site (in ordinary python, outside every @kernel), or "
            "make this a device helper the kernel calls from inside its loop")


def _refuse_a_domain_option(spec:object)->None:
    """`domain=` is a decorator's spelling; a block states its domain with the loop itself.

    An inline block is written where it is launched, so the array whose shape gives the work
    size is already in scope -- the magic loop names it directly. Carrying `domain=` as well
    would be a second, silent spelling of that same fact, so it is refused and the body's own
    loop is named as the fix.
    """
    domain:object = getattr(spec, "domain", None)
    if domain is None:
        return
    raise SyntaxError(
        "an inline kernel block does not take `domain=`: the block is written where it is "
        "launched, so its body states the domain itself with a magic loop -- "
        "`for i in range(<array>.shape[0]):` -- and the work size follows from the array that "
        "loop names. `@kernel(domain=\"...\")` is the decorator's spelling, used where the body "
        "is written away from the array it runs over")


def _refuse_an_as_target(node:ast.With)->None:
    """`with inline as result` binds nothing: there is no value a block's `with` carries.

    The object `__enter__` returned used to be the slot a block's `return` filled. A block's
    `return` is refused (`_refuse_a_return` -- a `with` statement cannot make the enclosing
    function return, so the slot never had an honest answer to carry), which leaves the `as`
    target binding an object nothing ever writes. A binding that always holds the same
    placeholder is the silent kind, so the spelling is refused with the channels that work.
    """
    if node.items[0].optional_vars is None:
        return
    raise SyntaxError(
        "`with inline as result` binds nothing: a `with` statement has no value of its own, "
        "and a block's `return` is refused, so there is nothing for the `as` target to hold. "
        "The answer reaches your frame through what the body writes -- an array element, a "
        "captured object's member, or a module `global` -- and a launch that answers a value "
        "is a @kernel function's call")


def _refuse_a_one_line_body(node:ast.With)->None:
    """A one-line body (`with ...: out[i] = x`) has no text of its own to rebuild from."""
    if node.body[0].lineno == node.lineno:
        raise SyntaxError(
            "an inline kernel block has to be written on its own lines, below the `with` "
            "head: `with inline, kernel(...):` and then the body indented under it")


def _inside_a_block_loop(body:List[ast.stmt], target:ast.AST)->bool:
    """True when `target` sits inside a loop written *in the block*."""
    for statement in body:
        if isinstance(statement, (ast.For, ast.While, ast.AsyncFor)):
            for child in ast.walk(statement):
                if child is target:
                    return True
    return False


def _refuse_a_top_level_jump(node:ast.With)->None:
    """A top-level `break`/`continue` targets the caller's loop, which the block never enters."""
    for child in ast.walk(ast.Module(body=node.body, type_ignores=[])):
        if not isinstance(child, (ast.Break, ast.Continue)):
            continue
        if _inside_a_block_loop(node.body, child):
            continue
        keyword:str = "break" if isinstance(child, ast.Break) else "continue"
        raise SyntaxError(
            f"a top-level `{keyword}` cannot appear in an inline kernel block: it would "
            f"target a loop of the enclosing function, and the block does not run there. "
            f"Put it inside the block's own `for` loop, where it keeps its device meaning")


def _refuse_a_nonlocal(node:ast.With)->None:
    """The rebuilt block is module-level, so `nonlocal` has no enclosing scope to write."""
    for child in ast.walk(node):
        if isinstance(child, ast.Nonlocal):
            names:str = ", ".join(child.names)
            raise SyntaxError(
                f"`nonlocal {names}` cannot appear in an inline kernel block: the block is "
                f"translated as a kernel body, which has no enclosing scope to write. "
                f"Capture a one-element array and write through it instead")


def _refuse_await_and_yield(node:ast.With)->None:
    """v1 launches synchronously; an `await`/`yield` would need a second execution model."""
    for child in ast.walk(node):
        if isinstance(child, (ast.Await, ast.Yield, ast.YieldFrom)):
            keyword:str = "await" if isinstance(child, ast.Await) else "yield"
            raise SyntaxError(
                f"`{keyword}` cannot appear in an inline kernel block: the block is "
                f"launched synchronously, so it is neither a coroutine nor a generator")


def _refuse_a_return(node:ast.With)->None:
    """A block's `return` cannot leave the block the way a plain `return` leaves a function.

    The block is translated as a kernel body and launched when the `with` statement exits;
    python reading the same text as ordinary code would return from the enclosing function at
    that statement. CPython has no way for a `with` statement to make its enclosing function
    return -- `__exit__` runs inside the statement, and neither returning nor raising from it
    delivers a value to the enclosing function's caller -- so one statement would mean two
    things, and the block refuses it rather than pick a reading silently. This covers both
    device spellings: a `return` in the magic loop (the first work item to reach it would
    claim the launch's answer) and a `return` in the host tail.
    """
    for child in ast.walk(ast.Module(body=node.body, type_ignores=[])):
        if isinstance(child, ast.Return):
            spelling:str = ast.unparse(child)
            raise SyntaxError(
                f"`{spelling}` cannot appear in an inline kernel block: the block is launched "
                f"when its `with` statement exits, and a `with` cannot make the enclosing "
                f"function return -- a plain `return` written at that spot would, so the "
                f"statement would read two ways and the block refuses rather than pick one. "
                f"Write the answer into an array element, a captured object's member, or a "
                f"module `global`; for a launch that answers a value, write the body as a "
                f"@kernel function and read its call's return")


def _magic_loops(node:ast.With)->List[ast.For]:
    """The block's dispatches: every top-level `for` of the block.

    Same rule as a `@kernel` body (see `dispatch_domain`): the position decides, so the
    block's domain is its first top-level loop and each later one is another pass. An
    inline block never has a gid-style body -- `_refuse_a_gid_style_body` says so by name --
    so there is no exception to apply here.
    """
    return [statement for statement in node.body if isinstance(statement, ast.For)]


def _launches_a_child_kernel(node:ast.With)->bool:
    """True when the block's body hands the work to a kernel it launches from the device.

    A body that launches a child with a bracket (`child[(n,)](...)`) does not need a magic loop
    of its own: the *child* is what divides the work, and the block is the single work item
    that launches it. This is the device-side launch CUDA calls dynamic parallelism, and it is
    the reason the two spellings coexist -- the loop states a domain, a launch delegates one.
    """
    return any(
        isinstance(child, ast.Call) and isinstance(child.func, ast.Subscript)
        for child in ast.walk(ast.Module(body=node.body, type_ignores=[])))


def _refuse_a_gid_style_body(node:ast.With)->None:
    """An inline block must state its domain with a magic loop, not with `get_global_id`.

    A block is written at the launch site, so the extent it iterates is already in scope --
    a magic loop says the domain in the body itself, and the work size follows from the
    array it names. A gid-style body states the domain *outside* the body, and a block has
    nowhere to write that: `domain=` on the head would be a second, silent spelling of the
    thing the loop already says. So the body has to carry its own loop, and a block that
    reads `get_global_id` is refused with the loop it should write instead.

    The one other way a body states where its work goes is by launching a child kernel
    (`child[(n,)](...)`): then the child's launch is the work size, and the block is the
    single work item that starts it. That is a legitimate body, so it is let through.
    """
    if _magic_loops(node) or _launches_a_child_kernel(node):
        return
    uses_gid:bool = any(
        isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
        and child.func.id in _INDEX_ID_CALLS
        for child in ast.walk(node))
    if not uses_gid:
        raise SyntaxError(
            "an inline kernel block needs a magic loop to state its work size -- "
            "`for i in range(<array>.shape[0]):` -- because a block is launched where it is "
            "written and has no other place to declare the domain. Put the body inside that "
            "loop, launch a child kernel (`child[(n,)](...)`) to divide the work instead, or "
            "write it as a @kernel function with `domain=`")
    raise SyntaxError(
        "an inline kernel block does not support a gid-style body: `get_global_id` reads a "
        "work item, but the work size has to come from the body itself. Write the domain as a "
        "magic loop instead -- `for i in range(<array>.shape[0]):` -- and index with `i`; "
        "the loop bound IS the work size. A gid-style body is a @kernel function's spelling, "
        "where `@kernel(domain=\"...\")` can name the array beside the body")


def _refuse_a_tail_local_assignment(node:ast.With)->None:
    """A plain-name assignment after the block's last magic loop is lost tail code (K-08).

    The block is translated as a kernel body, so the statements after its last magic loop
    are the host tail -- run once, in the launch's own namespace, where a plain-name
    assignment binds a local the caller's frame never sees. The same block reads as
    ordinary python at the launch site, where the name WOULD bind -- so the two disagree
    silently. The value reaches the caller through an array element, a captured object's
    member, or a module `global`; a bare local refuses, the same way the block already
    refuses `nonlocal`. (`return` is refused before this runs -- `_refuse_a_return` -- so
    the tail's namespace has no second channel out.)
    """
    loops:List[ast.For] = _magic_loops(node)
    if not loops:
        return
    last:ast.For = loops[-1]
    tail:List[ast.stmt] = node.body[node.body.index(last) + 1:]
    if not tail:
        return
    tail_module:ast.Module = ast.Module(body=tail, type_ignores=[])
    # A name the block declares `global` reaches the module's own namespace -- the rebuilt
    # function's globals dictionary is the module's own -- so a tail assignment to one is
    # exactly what python means, and the module test pins it.
    module_globals:set = {name for child in ast.walk(node)
                          if isinstance(child, ast.Global)
                          for name in child.names}
    for child in ast.walk(tail_module):
        name:str = ""
        if isinstance(child, ast.Assign) and child.targets:
            if isinstance(child.targets[0], ast.Name):
                name = child.targets[0].id
        elif isinstance(child, (ast.AnnAssign, ast.AugAssign)) \
                and isinstance(child.target, ast.Name):
            name = child.target.id
        if not name or name in module_globals:
            continue
        spelling:str = ast.unparse(child)
        raise SyntaxError(
            f"`{spelling}` after the block's magic loop is the kernel's host tail, and the "
            f"assignment binds a local in the launch's own namespace -- your frame never "
            f"sees it, while python reading the same block as ordinary code would bind "
            f"`{name}`, so the two disagree silently. Write it into an array element or "
            f"a captured object's member, declare the name `global` (the rebuilt function's "
            f"globals dictionary is the module's own), or compute it outside the block")
