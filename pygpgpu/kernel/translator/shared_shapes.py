"""Which kernel parameters a body bakes into work-group array declarations.

`local_array_per_group(G, ...)` with `G` a kernel parameter bakes the call's value into the
generated source -- `__shared__ T name[G]` is a fixed-size declaration -- so the value
specializes the kernel the way a type does: each value compiles a kernel of its own, and the
value has to be part of the identity that decides "already compiled". The scan below is that
decision's cheap half: it runs on every launch, before the cache is consulted, walks the body
for the work-group builtins, and answers the `(name, value)` pairs a parameter supplies. The
expensive half is the translation itself, which bakes the same value into the declaration (see
`FunctionTranslator._baked_shape`) and records the same pairs beside it for the C name's hash.

Only parameters specialize. A module constant bakes to the same literal on every launch, so
it changes the source without splitting the identity, and a computed value (a host-region
binding, an expression) is refused by the translator -- a size the launch cannot know before
compiling is not a size the declaration can carry.
"""
from __future__ import annotations
import ast
import functools
from typing import (Callable, Dict, List, Optional, Tuple)

from ..builtin_registry import builtin_name_of
from .notation import BLOCK_LOCAL_BUILTINS, PER_GROUP_BUILTINS
from .source_text import parse_kernel_body

_SHARED_BUILTINS = PER_GROUP_BUILTINS + BLOCK_LOCAL_BUILTINS
_UNRESOLVED:object = object()


def _shape_parameter_names(node:ast.expr)->List[str]:
    """The plain names a shape expression reads: `G`, or `(a, b)`'s elements."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Tuple):
        return [element.id for element in node.elts if isinstance(element, ast.Name)]
    return []


def baked_shared_shapes(func:Callable, values:List[object],
                        resolve_global:Callable[[str], object]
                        )->Tuple[Tuple[str, int], ...]:
    """The `(parameter name, value)` pairs a work-group array shape names, in body order.

    Deterministic and cheap: the body's cached parse is walked once, a shape that names a
    parameter records this launch's value for it, and everything else (a literal, a module
    constant, an expression) records nothing because it does not split the identity. The
    answer feeds the cache key and the C name's hash, so two calls whose shapes differ
    compile different kernels and both definitions coexist in the generated file.

    The walk is split by what each half depends on. Which call sites exist and which
    parameter positions their shape expressions read is a fact about the source, so the
    scan is cached per function object -- it was the second-largest fixed cost of a
    steady-state launch (a full-tree `ast.walk` per call, measured at ~0.3 ms). The
    resolution of each recorded site's callee stays live: a builtin is recognized by the
    *object* the name resolves to, so a module rebinding its name between launches moves
    the answer exactly as the translator's own resolution does.
    """
    sites:Tuple[Tuple[str, Tuple[int, ...]], ...] = _shared_shape_sites(func)
    if not sites:
        return ()
    recorded:List[Tuple[str, int]] = []
    seen:set = set()
    for callee_name, positions in sites:
        target:object = resolve_global(callee_name)
        if target is None or target is _UNRESOLVED:
            continue
        try:
            builtin:Optional[str] = builtin_name_of(target)
        except (TypeError, KeyError):
            builtin = None
        if builtin not in _SHARED_BUILTINS:
            continue
        for position in positions:
            if position >= len(values):
                continue
            value:object = values[position]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                continue
            marker:Tuple[str, int] = (callee_name, int(value))
            if marker not in seen:
                seen.add(marker)
                recorded.append(marker)
    return tuple(recorded)


@functools.lru_cache(maxsize=256)
def _shared_shape_sites(func:Callable)->Tuple[Tuple[str, Tuple[int, ...]], ...]:
    """The work-group builtin call sites one body carries, as source facts.

    Each entry is `(callee spelling, parameter positions the shape reads)`, in body order;
    the caller resolves the spelling live. A site whose callee spelling later resolves to
    a non-builtin contributes nothing at call time -- the same call the live scan would
    skip -- so caching the sites never pins a stale identity. `lru_cache` holds the
    function strongly, which is fine: the kernel object that owns it holds it too.
    """
    tree:ast.Module = parse_kernel_body(func)
    if not (tree.body and isinstance(tree.body[0], ast.FunctionDef)):
        return ()
    code:object = getattr(func, "__code__", None)
    if code is None:
        return ()
    names:List[str] = list(code.co_varnames[:code.co_argcount])
    slots:Dict[str, int] = {name: position for position, name in enumerate(names)}
    recorded:List[Tuple[str, Tuple[int, ...]]] = []
    seen:set = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        positions:Tuple[int, ...] = tuple(
            slots[name] for name in _shape_parameter_names(node.args[0]) if name in slots
        ) if node.args else ()
        if not positions:
            continue
        marker:Tuple[str, Tuple[int, ...]] = (node.func.id, positions)
        if marker not in seen:
            seen.add(marker)
            recorded.append(marker)
    return tuple(recorded)
