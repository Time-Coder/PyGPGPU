# The build-time literal folding a @graph body's walk reaches for.
#
# A graph plan is STATIC: every fact it carries is one the build can decide.
# The two places that need an answer are a branch condition (`if DEBUG:`) and
# a kernel call's scalar argument (`fill[(4,)](out, 2.0)`), and both ask the
# same question -- what does this expression evaluate to at BUILD time? --
# through the same fold: literals fold, module constants and closure cells
# fold (read once, through the same lookup the kernel names go through), and
# arithmetic/comparisons over build-time values fold. A parameter name, a
# call, or anything carrying a runtime term answers `_UNRESOLVED`, and the
# caller refuses with the reason.
from __future__ import annotations

import ast
from types import FunctionType
from typing import Dict, List, Optional

from .vet import _lookup_name


# The marker `_literal_object` answers for an expression it cannot decide at
# build time (a parameter name, a call, an operator over a parameter).
_UNRESOLVED: object = object()


def _fold_compare(op: ast.cmpop, left: object, right: object) -> Optional[bool]:
    """One comparison over two build-time values, or None when it cannot fold.

    The ordering operators fold only when both sides narrowed to the same
    comparable kind (two numbers, or two strings); mixed kinds fold only the
    identity and equality spellings. `None` means "not decidable at build",
    which the caller reports as an undecidable condition. The operator kinds
    are tested with `isinstance` -- an `op is ast.Gt` test compares an
    INSTANCE against the class and is always False.
    """
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(op, ast.Lt):
            return left < right
        if isinstance(op, ast.LtE):
            return left <= right
        if isinstance(op, ast.Gt):
            return left > right
        if isinstance(op, ast.GtE):
            return left >= right
    if isinstance(left, str) and isinstance(right, str):
        if isinstance(op, ast.Lt):
            return left < right
        if isinstance(op, ast.LtE):
            return left <= right
        if isinstance(op, ast.Gt):
            return left > right
        if isinstance(op, ast.GtE):
            return left >= right
    if isinstance(op, ast.Is):
        return left is right
    if isinstance(op, ast.IsNot):
        return left is not right
    if isinstance(op, ast.Eq):
        return bool(left == right)
    if isinstance(op, ast.NotEq):
        return bool(left != right)
    return None


def _fold_binary(op: ast.operator, left: object, right: object) -> object:
    """Arithmetic over two build-time numbers, or `_UNRESOLVED`.

    Only python's own numeric operators fold (`2 * 3.5`, `W + 1` over a
    module constant) -- both sides numbers, so a build-time scalar argument
    can carry a computed width or weight. Anything else is `_UNRESOLVED` and
    the call-site refusal names it. The operator kinds are tested with
    `isinstance`, for the same reason `_fold_compare` spells.
    """
    if not (isinstance(left, (int, float)) and isinstance(right, (int, float))):
        return _UNRESOLVED
    try:
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            return left * right
        if isinstance(op, ast.Div):
            return left / right
        if isinstance(op, ast.FloorDiv):
            return left // right
        if isinstance(op, ast.Mod):
            return left % right
        if isinstance(op, ast.Pow):
            return left ** right
    except (ZeroDivisionError, ValueError, OverflowError):
        return _UNRESOLVED
    return _UNRESOLVED


class LiteralFolder:
    """The build-time evaluation one body walk shares.

    The class exists so the evaluation carries the WALK's own scope facts:
    a name that is a graph parameter is never an outer name (the body's own
    scope shadows the defining module's), and every other name resolves
    through the body function's globals and cells, read ONCE -- a later
    rebinding of the module constant cannot change a plan already built.
    """

    def __init__(self, func: FunctionType,
                 param_indexes: Dict[str, int]) -> None:
        self._func: FunctionType = func
        self._param_indexes: Dict[str, int] = param_indexes

    def literal_bool(self, node: ast.expr) -> Optional[bool]:
        """The truth of a build-time-decidable condition, or None.

        A literal (`True`, a number, a string), a NAME the body's scope
        answers, or an operator over build-time values (`not DEBUG:`,
        `MODE == 2`, `A and B`). Anything with a runtime term (a parameter,
        a call) has no build-time answer and is refused.
        """
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner: Optional[bool] = self.literal_bool(node.operand)
            return None if inner is None else not inner
        literal: object = self.literal_object(node)
        if literal is _UNRESOLVED:
            return None
        if isinstance(literal, bool):
            return literal
        if isinstance(literal, (int, float, str)):
            return bool(literal)
        return None

    def literal_object(self, node: ast.expr) -> object:
        """The build-time value of an expression, or `_UNRESOLVED`."""
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner: object = self.literal_object(node.operand)
            if inner is _UNRESOLVED or not isinstance(inner, (int, float)):
                return _UNRESOLVED
            return -inner
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            truth: Optional[bool] = self.literal_bool(node.operand)
            return _UNRESOLVED if truth is None else not truth
        if isinstance(node, ast.BoolOp):
            values: List[object] = [self.literal_object(v) for v in node.values]
            if any(v is _UNRESOLVED for v in values):
                return _UNRESOLVED
            if isinstance(node.op, ast.And):
                return all(bool(v) for v in values)
            return any(bool(v) for v in values)
        if isinstance(node, ast.BinOp):
            # Arithmetic over build-time values (`2 * 3.5`, `W + 1` over a
            # module constant): the same closed arithmetic the literal range
            # bounds accept, folded at build. Anything else -- a call, a
            # string op, an operand with a runtime term -- is _UNRESOLVED and
            # the call-site refusal names it.
            left: object = self.literal_object(node.left)
            right: object = self.literal_object(node.right)
            if left is _UNRESOLVED or right is _UNRESOLVED:
                return _UNRESOLVED
            return _fold_binary(node.op, left, right)
        if isinstance(node, ast.Compare):
            left: object = self.literal_object(node.left)
            if left is _UNRESOLVED:
                return _UNRESOLVED
            result: bool = True
            for operator, comparator in zip(node.ops, node.comparators):
                right: object = self.literal_object(comparator)
                if right is _UNRESOLVED:
                    return _UNRESOLVED
                folded: Optional[bool] = _fold_compare(operator, left, right)
                if folded is None:
                    return _UNRESOLVED
                if not folded:
                    result = False
                left = right
            return result
        if isinstance(node, ast.Name):
            # A graph parameter is ALWAYS the parameter, never an outer name:
            # the body's own scope shadows the module's (`out` in the body is
            # the parameter even when the defining module also carries a
            # global called `out`).
            if node.id in self._param_indexes:
                return _UNRESOLVED
            value: Optional[object] = _lookup_name(self._func, node.id)
            if value is None:
                return _UNRESOLVED
            # A numpy scalar or enum the body names: its value is stable at
            # build (the object is frozen into the plan's fact), which is
            # what `if DEBUG:` over any module-level flag wants.
            return value
        try:
            return ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError):
            return _UNRESOLVED
