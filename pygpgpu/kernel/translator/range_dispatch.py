"""The `range(...)` dispatch: one work item per value the range yields.

A top-level `for` is the work item (see `dispatch_domain`), so the iterator is read the way
python reads it. `range(stop)`, `range(start, stop)` and `range(start, stop, step)` are the
same one-dimensional domain, and the work item's index is `start + gid * step` -- the *set*
of values is what the body sees, and work items are unordered, so a downward or strided
range lands exactly where python's loop would.

Two numbers have to agree, and they come from different places:

* the **guard** is device code: it compares the item's own index with `stop`, translated
  from the same expression the caller wrote;
* the **extent** sizes the launch, so it is a host number: `len(range(...))`, which is the
  number of iterations and not any one argument's value.
"""
from __future__ import annotations
import ast
import copy
from typing import (List, Optional, Tuple)
from .notation import DeviceType
from .predicates import is_int


def _int_constant_of(node:Optional[ast.expr])->Optional[int]:
    """The integer a literal node states, or None when it is not one.

    A negative literal arrives as `UnaryOp(USub, Constant)`, which is why the sign is read
    here rather than at each use -- the step of `range(5, 0, -1)` is one such node.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, int) \
            and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner:Optional[int] = _int_constant_of(node.operand)
        if inner is not None:
            return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _is_int_literal(node:Optional[ast.expr], value:int)->bool:
    """True when the node is absent (the default `range()` argument) or that literal."""
    return node is None or _int_constant_of(node) == value


def _compile_expression(node:ast.expr)->object:
    """Compile one expression for the host to evaluate at launch time.

    The dispatch's extent is `len(<the iterator>)`, which the *host* has to compute from the
    call's own values -- a literal, an array's shape, a receiver member and a module constant
    all live there, and none of them reaches the device as a length before the launch.
    Compiling once, at translation, keeps the per-call work to one `eval` of a code object
    with the launch's values as the locals.
    """
    expression:ast.Expression = ast.Expression(body=copy.deepcopy(node))
    ast.fix_missing_locations(expression)
    return compile(expression, "<dispatch-count>", "eval")


class _RangeDispatchMixin:

    def _emit_range_dispatch(self, loop:ast.For, call:ast.Call)->None:
        """Emit a `range(...)` dispatch: one work item per value the range yields."""
        args:List[ast.expr] = list(call.args)
        if call.keywords or not 1 <= len(args) <= 3:
            self._error("range() takes 1 to 3 positional arguments", call)
        start:Optional[ast.expr] = args[0] if len(args) >= 2 else None
        stop:ast.expr = args[1] if len(args) >= 2 else args[0]
        step:Optional[ast.expr] = args[2] if len(args) == 3 else None
        step_value:Optional[int] = _int_constant_of(step) if step is not None else 1
        if step_value == 0:
            # Python raises this from `range()` itself; the device has no exception, so it
            # is a translation error at the statement.
            self._error("range() arg 3 must not be zero", step)
        target:str = loop.target.id
        gid:str = ("get_global_id(0)" if self._opencl_syntax
                   else "(int)(blockIdx.x * blockDim.x + threadIdx.x)")
        start_code:str = "0" if start is None else self._visit_expression(start)[0]
        stop_code:str = self._visit_expression(stop)[0]
        step_code:str = "1" if step is None else self._visit_expression(step)[0]
        # The index variable a nested `arr[i] += v` proves race-free against.
        self.work_item_indices = [target]
        self._define(target, "int", loop.target)
        index_code:str = gid
        if start_code != "0" or step_code != "1":
            index_code = f"({start_code}) + ({gid}) * ({step_code})"
        self._emit(f"const int {target} = {index_code};")
        if step_value is None:
            # A runtime step: both directions are legal, and `range()`'s sign decides which
            # end the walk stops at. The step expression is side-effect free, so testing it
            # twice costs nothing that matters -- and it is the only spelling that stays
            # correct without knowing the sign at compile time.
            self._emit(f"if ((({step_code}) > 0) ? ({target} >= {stop_code}) "
                       f": ({target} <= {stop_code}))")
        elif step_value > 0:
            self._emit(f"if ({target} >= {stop_code})")
        else:
            self._emit(f"if ({target} <= {stop_code})")
        self._emit("{")
        self._emit("    return;")
        self._emit("}")
        self._emit_blank()
        self._visit_work_item_body(loop.body)
        self.work_size_dims = [self._range_extent_source(call, start, stop, step)]

    def _range_extent_source(self, call:ast.Call, start:Optional[ast.expr], stop:ast.expr,
                             step:Optional[ast.expr])->Tuple[str, int]:
        """Where the launch reads this dispatch's extent from.

        Two spellings resolve to a value the launch already carries, and they are the whole
        fast path: a bare name (a kernel parameter or an outer-scope value -- marker `-2`)
        and a receiver member (`self.width`; the extent table's own `-2`/`-3`). Everything
        else -- a literal, arithmetic, `x.shape[0] - 1` -- is evaluated on the host from the
        call's own values (marker `-5`), because the extent of `range(a, b, c)` is not any
        one of its arguments.
        """
        trivial:bool = (_is_int_literal(start, 0) and _is_int_literal(step, 1))
        if trivial and isinstance(stop, ast.Name):
            binding:DeviceType = self._lookup(stop.id)
            if isinstance(binding, tuple):
                # A pointer is not a count: the launch sizes a grid from a *value*, and a
                # writable `global`/`nonlocal` name travels as a slot the device writes back.
                self._error(
                    f"'{stop.id}' sizes this loop's iteration domain with `range(...)`, so it "
                    f"has to be a value, not a writable slot. A name declared "
                    f"`global`/`nonlocal` is one location the device writes back; read the "
                    f"count through an ordinary outer name instead", stop)
            if not is_int(binding):
                self._error(
                    f"'{stop.id}' sizes this loop's iteration domain with `range(...)`, so it "
                    f"has to be an integer: python raises \"'float' object cannot be "
                    f"interpreted as an integer\" for `range({stop.id})`. Pass an integer "
                    f"(np.int32(n)) or compute the count into an integer local", stop)
            return (stop.id, -2)
        if trivial:
            source:Optional[Tuple[str, int]] = self._extent_source(stop)
            if source is not None:
                return source
        # `len(<the iterator>)` is the number of iterations for every spelling, which is the
        # one number the launch needs -- and it is python's own answer, so a negative step,
        # an empty range and a zero step all behave exactly as the interpreter does.
        count:ast.expr = ast.Call(func=ast.Name(id="len", ctx=ast.Load()),
                                  args=[copy.deepcopy(call)], keywords=[])
        self.dispatch_count_code = _compile_expression(count)
        return ("", -5)


__all__ = [
    "_RangeDispatchMixin",
]
