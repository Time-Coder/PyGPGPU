"""The dispatch extent a launch has to compute for itself: `len(<the iterator>)`.

A dispatch's extent is not always one argument's value: `range(x.shape[0] - 1)` is the
array's extent minus one and `range(0, n, 2)` is half of `n`, rounded up. The translator
compiles the expression once (`magic_loop._compile_expression`) and the launch evaluates it
against the values this call supplies -- the arguments, the outer-scope values, the receiver
and the host-region values are all in the launch's own namespace.

Python's own `len()` answers, so an empty range, a negative step and a zero step behave
exactly as the interpreter does, including the `ValueError` a zero step raises. Keeping this
out of `_phase3` is a subject split, not a line-count one: the extent arithmetic is a fact
about a dispatch, and the launch phases only ask for the number.
"""
from __future__ import annotations
from typing import Dict, Optional


def _dispatch_count(plan:object)->int:
    """The number of work items this call's dispatch traverses."""
    code:object = plan.launch_meta.get("count_code")
    if code is None:
        raise ValueError(
            f"{plan.name}(): the iteration domain is computed from the call's values, but "
            f"this kernel carries no expression for it -- delete the generated source "
            f"cache and call again")
    names:Dict[int, str] = plan.launch_meta.get("param_names", {})
    values:Dict[str, object] = {}
    for plan.index, plan.value in enumerate(plan.full):
        plan.parameter_name:Optional[str] = names.get(plan.index)
        if plan.parameter_name:
            values[plan.parameter_name] = plan.value
    return int(eval(code, {"__builtins__": __builtins__}, values))   # noqa: S307 - own source
