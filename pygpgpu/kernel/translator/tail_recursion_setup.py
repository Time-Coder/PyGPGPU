# The tail-recursion conversion a HELPER's translation starts from.
#
# The constructor owns the parse and the parameter binding; the one thing that
# happens between them and the body walk is this rewrite, which is a subject of
# its own (it rewrites the tree, and everything about it lives beside
# `tail_recursion.py` and `scalar_recursion.py`).
from __future__ import annotations

import ast
from typing import List, Optional, Set

from .errors import _syntax_error
from .scalar_recursion import RECURSIVE_BACKENDS
from .tail_recursion import tail_loop_tree, TailRecursionError


def convert_tail_recursion(translator) -> None:
    """Compile a self-recursive helper's tail calls into a loop, or refuse.

    A self-recursive helper whose recursive calls all sit in tail position is compiled
    into a loop before its own translation begins: the cycle would otherwise be
    refused, while MSL and OpenCL C cannot recurse at all and CUDA's per-thread stack
    overflows silently. A body that recurses but does not convert falls through to the
    native-recursion unlock when that can take it (the backends that allow recursion
    and a signature the call site can spell -- see scalar_recursion); only a body
    neither pass converts keeps the refusal, positioned at the offending call. A body
    that does not recurse leaves the tree exactly as parsed.
    """
    func:object = translator.func
    param_types:List[object] = translator.param_types
    pointer_params:Set[str] = {
        name for name, t in
        [(arg.arg, t) for arg, t in zip(translator.tree.args.posonlyargs
                                        + translator.tree.args.args,
                                        param_types[:len(translator.tree.args.posonlyargs)
                                                     + len(translator.tree.args.args)])]
        if isinstance(t, tuple)}
    converted:Optional[ast.FunctionDef] = None
    try:
        converted = tail_loop_tree(
            translator.tree, func, getattr(func, "__globals__", None),
            pointer_params, self_name=translator.self_param or None)
    except TailRecursionError as caught:
        if translator.backend in RECURSIVE_BACKENDS:
            # The native unlock may still take the shape the loop conversion refused
            # (a pointer-parameter rebinding, say); leave the tree as parsed and let
            # the call-site machinery decide. The verdict is the call sites' question.
            return
        raise _syntax_error(
            str(caught), getattr(caught, "node", None), translator.filename,
            translator.source_text, translator.first_line) from None
    if converted is not None:
        translator.tree = converted
