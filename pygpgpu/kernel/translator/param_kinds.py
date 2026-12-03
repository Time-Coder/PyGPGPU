# The `*args`/`**kwargs`/keyword-only refusal of a kernel or helper signature.
from __future__ import annotations

from typing import List

def _refuse_parameter_kinds(tree_args:object) -> None:
    """Refuse `*args`/`**kwargs`/keyword-only parameters at translation time.

    `SyntaxError(msg, detail)` carries a 4-tuple (filename, lineno, offset,
    text) -- passing the ast node instead made python itself raise
    `'arguments' object is not iterable` while constructing the error, which
    surfaced as an internal TypeError instead of the refusal (the K-10 shape).
    The kinds name themselves.
    """
    kinds:List[str] = (["*args"] if tree_args.vararg else []) \
        + (["**kwargs"] if tree_args.kwarg else []) \
        + (["keyword-only"] if tree_args.kwonlyargs else [])
    if not kinds:
        return
    plural:str = 's are' if len(kinds) > 1 else ' is'
    raise SyntaxError(
        f"{'/'.join(kinds)} parameter{plural} not supported: a device kernel "
        f"takes named positional parameters, each supplied by the call") from None
