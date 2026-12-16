# Finding the block a `with inline, kernel(...)` head opened, and reading its scope.
"""The capture: where the block is, what it reads, and the text it is rebuilt from.

`inline` is entered before the block manager exists, so it is the manager's `__enter__` that
records what the site is: the `ast.With` node, the caller's frame, and the caller's file.
It raises :class:`InlineBlock`; `inline.__exit__` catches it, suppresses it so the caller's
frame never runs a line of the body, and then launches.

The block's **data** is not written into the head. A `@kernel` body reads its values from
its parameters, a closure cell or a module global; a block has no parameter list, so the
names it reads from the enclosing frame become its parameters -- the caller writes nothing,
and `def add(a, b, out)` and a block that reads `a`, `b`, `out` reach the device the same
way. A module global needs no parameter, because the rebuilt function's globals dictionary
is the module's own.

Nothing here decides what the body *means*: that is the translator's job, unchanged. What a
block cannot carry is refused before any of this runs -- the spellings and their reasons
live in `refusals.py`, which `capture` walks in order.
"""
from __future__ import annotations

import ast
import sys
from types import FrameType
from typing import Dict, List, Optional, Tuple

from .refusals import (
    _refuse_a_block_inside_a_kernel_body,
    _refuse_a_domain_option,
    _refuse_an_as_target,
    _refuse_a_gid_style_body,
    _refuse_a_nonlocal,
    _refuse_a_one_line_body,
    _refuse_a_return,
    _refuse_a_tail_local_assignment,
    _refuse_a_top_level_jump,
    _refuse_await_and_yield,
)

from .rebuild import block_body_lines, block_name, block_text


class InlineBlock(Exception):
    """Raised by the block manager's `__enter__`, caught by `inline.__exit__`.

    It does not mean "something went wrong": it is how a block says "I am here, do not run
    me". The exception carries everything the launch needs, because it is the only thing
    that crosses from the manager (which knows the options) to `inline` (which knows the
    block).
    """

    def __init__(self, spec:object, node:ast.With, frame:FrameType,
                 filename:str, names:List[str])->None:
        super().__init__(
            "an inline kernel block is launched when its `with` statement exits, not "
            "entered: write it as `with inline, kernel:` or `with inline, kernel(...):`")
        self.spec:object = spec
        self.node:ast.With = node
        self.frame:FrameType = frame
        self.filename:str = filename
        # The captured parameter names, in launch order (the receiver first, then the order
        # the body first reads each one).
        self.names:List[str] = names
        self.consumed:bool = False


def _caller_frame()->FrameType:
    """The frame that wrote the `with` statement, skipping this package's own frames."""
    frame:Optional[FrameType] = sys._getframe(2)
    while frame is not None and frame.f_globals.get("__name__", "").startswith("pygpgpu"):
        frame = frame.f_back
    if frame is None:
        raise SyntaxError("`inline` was entered with no caller frame to read the block from")
    return frame


def _source_lines(filename:str)->List[str]:
    """The caller file's lines, which the generated text is assembled from.

    A file that cannot be read (``python -c``, stdin, a frozen build) is refused rather than
    served a guess: the block's own text is the only thing that says what it means.
    """
    try:
        with open(filename, encoding="utf-8") as handle:
            return handle.read().splitlines()
    except OSError as error:
        raise SyntaxError(
            f"an inline kernel reads the block from its source file, but {filename!r} "
            f"cannot be read ({error.strerror}). Run it from a .py file rather than "
            f"`python -c`/stdin, or write the kernel with @kernel") from None


def _is_the_inline_object(node:ast.expr, frame:FrameType, inline_object:object)->bool:
    """True when this item's expression is the `inline` singleton, not some other value."""
    if not isinstance(node, ast.Name):
        return False
    value:object = frame.f_locals.get(node.id, frame.f_globals.get(node.id))
    return value is inline_object


def _is_the_kernel_head(node:ast.expr, frame:FrameType,
                        bare_head:Optional[object])->bool:
    """True when the last `with` item is `kernel(...)` or the bare `kernel` object.

    A call needs no identity check: only the block head's own `__enter__` reaches capture,
    and it raises before a call to anything else could. A bare name is matched by identity
    against the entering object, so an alias (`with inline, k:`) still works.
    """
    if isinstance(node, ast.Call):
        return True
    if bare_head is None or not isinstance(node, ast.Name):
        return False
    value:object = frame.f_locals.get(node.id, frame.f_globals.get(node.id))
    return value is bare_head


def _find_with(frame:FrameType, inline_object:object,
               bare_head:Optional[object]=None)->Tuple[ast.With, List[str], str]:
    """The `ast.With` node of the statement being entered, the file's lines, and its name.

    The line number is the identity: `frame.f_lineno` inside the manager's `__enter__` is
    always the statement's *first* line, so a multi-line head still matches, and a `with` is
    compound, so no two of them can start on one line. The node is then chosen by span,
    because an enclosing `with` may span the same line -- the innermost one is the statement
    being entered.
    """
    filename:str = frame.f_code.co_filename
    source_lines:List[str] = _source_lines(filename)
    line:int = frame.f_lineno
    tree:ast.Module = ast.parse("\n".join(source_lines), filename)
    candidates:List[ast.With] = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.With)
        and node.lineno <= line <= (node.end_lineno or node.lineno)
        and _is_the_kernel_head(node.items[-1].context_expr, frame, bare_head)
        and _is_the_inline_object(node.items[0].context_expr, frame, inline_object)]
    if not candidates:
        raise SyntaxError(
            "`kernel` was entered as a context manager, which only an inline kernel does: "
            "it must be the last item of `with inline, kernel:` or `with inline, kernel(...):`")
    return max(candidates, key=lambda found: found.lineno), source_lines, filename


def _bound_in_the_block(body:List[ast.stmt])->set:
    """The names the block itself binds, which are therefore not captured from the frame."""
    bound:set = set()
    for child in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(child, ast.Name) and not isinstance(child.ctx, ast.Load):
            bound.add(child.id)
        elif isinstance(child, ast.arg):
            bound.add(child.arg)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(child.name)
        elif isinstance(child, (ast.Import, ast.ImportFrom)):
            for alias in child.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(child, ast.ExceptHandler) and child.name:
            bound.add(child.name)
        elif isinstance(child, (ast.Global, ast.Nonlocal)):
            bound.update(child.names)
    return bound


def _read_order(body:List[ast.stmt])->List[str]:
    """The names the block reads, in source order (position of first read).

    `ast.walk` is breadth-first, which for a two-statement body would interleave the two
    statements; sorting the reads by position restores the order a reader sees, so the
    generated parameter list reads top-to-bottom.
    """
    reads:List[Tuple[int, int, str]] = []
    for child in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
            reads.append((child.lineno, child.col_offset, child.id))
    order:List[str] = []
    for _line, _column, name in sorted(reads):
        if name not in order:
            order.append(name)
    return order


def captured_names(node:ast.With, frame:FrameType)->List[str]:
    """The frame names the block reads: its parameter list, in launch order.

    A name the block resolves through the module globals needs no parameter, because the
    rebuilt function's globals dictionary is the module's own. What is captured is therefore
    a name of the **enclosing function's locals** -- and that check comes first, because a
    local shadowing a module global is exactly the name the block must see the local value
    of; testing the globals first would silently pass the global's value instead.

    A method's receiver is hoisted to the front, which is where a kernel's receiver parameter
    belongs: `PyKernel` reads the first parameter's name to decide what travels separately.
    """
    bound:set = _bound_in_the_block(node.body)
    names:List[str] = []
    for name in _read_order(node.body):
        if name in bound:
            continue
        if name in frame.f_locals:
            names.append(name)
    for receiver in ("self", "cls"):
        if receiver in names:
            names.remove(receiver)
            names.insert(0, receiver)
    return names


def capture(spec:object, inline_object:object,
            bare_head:Optional[object]=None)->InlineBlock:
    """Turn the caller's `with` statement into the block the launch will translate.

    Everything refused here is refused *before* translation, because the alternative is a
    translator message about syntax the user never believed they wrote. The refusals live in
    `refusals.py`; the order below is the one their docstrings describe. `bare_head` is the
    `kernel` factory object when the head was the bare `kernel` name, and None for a call.
    """
    _refuse_a_block_inside_a_kernel_body()
    _refuse_a_domain_option(spec)
    frame:FrameType = _caller_frame()
    node, _source, filename = _find_with(frame, inline_object, bare_head)
    _refuse_an_as_target(node)
    _refuse_a_one_line_body(node)
    _refuse_a_top_level_jump(node)
    _refuse_a_nonlocal(node)
    _refuse_await_and_yield(node)
    _refuse_a_return(node)
    _refuse_a_gid_style_body(node)
    _refuse_a_tail_local_assignment(node)
    return InlineBlock(spec, node, frame, filename, captured_names(node, frame))


def text_of(site:InlineBlock, source_lines:Optional[List[str]]=None)->str:
    """The generated `def` text for one captured block, with its captures as parameters."""
    lines:List[str] = source_lines if source_lines is not None else _source_lines(site.filename)
    return block_text(lines, site.node, site.names)


def name_of(site:InlineBlock)->str:
    """The generated function's name for one block site."""
    return block_name(site.node.lineno)


def body_lines(site:InlineBlock)->List[str]:
    """The block's own lines, dedented: the function body the text is assembled from."""
    return block_body_lines(_source_lines(site.filename), site.node)


def arguments_of(entry:object, site:InlineBlock)->Tuple[object, ...]:
    """This call's captured values, read live from the frame in launch order."""
    locals_now:Dict[str, object] = site.frame.f_locals
    return tuple(locals_now[name] for name in entry.names)
