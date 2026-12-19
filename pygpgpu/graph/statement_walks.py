# The statement walks of a `@graph` body that bind things: creations, launch
# tokens, `with` joins and literal `for` unrolls.
#
# These are the BINDING half of the body walk (the mixin pattern
# `KernelVetMixin` established): a statement here either records a named
# fact (a creation's buffer, a launch token, a scope's edges) or refuses
# with its own cause. The bare-call/wait/if walks live on `BodyBuilder`
# itself; the kernel side of the walk lives in `KernelVetMixin`. The mixin
# declares the builder state it reads as class-level annotations -- ty
# resolves a mixin's `self` attributes only through declarations on the
# mixin itself.
from __future__ import annotations

import ast
from types import FunctionType
from typing import Callable, Dict, List, NoReturn, Optional

from .creation import CreationRecorder
from .literals import LiteralFolder
from .plan import _Recording
from .vet import _TRACE_IN_A_GRAPH_BODY, _trace_call_name


class _StatementWalkMixin:
    """The binding statements of a graph body's walk."""

    _func: FunctionType
    _receiver_name: Optional[str]
    _literals: LiteralFolder
    _param_indexes: Dict[str, int]
    _tokens: Dict[str, List[int]]
    # The statement recursion the `with` and `for` walks drive (the
    # builder's own `_walk_body`, declared as a callable the pattern
    # `_BranchWalkMixin` established).
    _walk_body: Callable[[List[ast.stmt]], None]
    # The builder state the walks read and mutate (properties on the builder
    # itself): the live creation recorder, the `with`-scope stack and the
    # statement recursion this walk drives. The `_Recording` element of
    # `_contexts` carries nodes/persistent/scopes/tokens.
    _creations: "CreationRecorder"
    _scopes: List[set]
    _contexts: "List[_Recording]"

    def _walk_creation(self, statement: ast.Assign) -> None:
        """A literal-shaped array creation: `tmp = np.zeros(4, dtype=np.float32)`.

        The recorder (`graph/creation.py`) validates and records; the plan's
        created list and the binder's visible-name table are this walk's own
        live state.
        """
        self._creations.walk_creation(statement)

    def _walk_assignment(self, statement: ast.Assign) -> None:
        targets: List[ast.expr] = statement.targets
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            # The two non-binding shapes name their own causes: a receiver
            # member store (`self.x = 1`) is host work the plan cannot
            # carry AND members are read-only through a graph; any other
            # attribute/subscript target is host state a plan cannot own.
            target: ast.expr = targets[0]
            if isinstance(target, ast.Attribute) \
                    and isinstance(target.value, ast.Name) \
                    and target.value.id == self._receiver_name:
                self._refuse(statement,
                             f"a graph body cannot assign a receiver member "
                             f"('{target.value.id}.{target.attr}' = ...): the "
                             f"assignment is host work the plan cannot carry, "
                             f"and members are read-only through a graph "
                             f"(mutate the member between calls)")
            if isinstance(target, (ast.Attribute, ast.Subscript)):
                self._refuse(statement,
                             "a graph body carries no host state: an attribute "
                             "or subscript assignment is python work the plan "
                             "cannot record (only `name = kernel.launch(...)` "
                             "binds a launch token)")
            self._refuse(statement,
                         "only `name = kernel.launch(...)` may be assigned in a "
                         "graph body")
        if targets[0].id in self._param_indexes:
            self._refuse(statement,
                         f"a token must not shadow the graph parameter "
                         f"'{targets[0].id}': on the python backend the binding "
                         f"would replace the caller's value")
        call: ast.expr = statement.value
        trace_name: Optional[str] = _trace_call_name(call, self._func)
        if trace_name is not None:
            self._refuse(statement, _TRACE_IN_A_GRAPH_BODY.format(name=trace_name))
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "launch"):
            self._refuse(statement,
                         f"'{targets[0].id} = ...' cannot be recorded: the right "
                         f"side is host work the plan cannot carry, and only "
                         f"`name = kernel.launch(...)` binds a launch token")
        indexes: object = self._record_call(call, spine=False,
                                            token=targets[0].id)
        # A kernel launch answers one node index; a subgraph call answers
        # the BLOCK it spliced (section 8.4). Either way the token covers a
        # list, and a wait/scope connects every node of it to what follows.
        self._tokens[targets[0].id] = (
            indexes if isinstance(indexes, list)
            else [indexes])  # ty: ignore[invalid-assignment]

    def _walk_with(self, statement: ast.With) -> None:
        entered = set()
        for item in statement.items:
            if item.optional_vars is not None:
                self._refuse(statement,
                             "the `with` of a graph body binds nothing: `with fa, fb:`")
            if not isinstance(item.context_expr, ast.Name):
                self._refuse(statement,
                             "the `with` of a graph body enters launch tokens: "
                             "`with fa, fb:`")
            token_name: str = item.context_expr.id
            if token_name not in self._tokens:
                self._refuse(statement,
                             f"'{token_name}' is not a launch token: only a name bound "
                             f"to `kernel.launch(...)` can be entered")
            entered.update(self._tokens[token_name])
        self._scopes.append(entered)
        try:
            self._walk_body(statement.body)
        finally:
            self._scopes.pop()

    def _walk_for(self, statement: ast.For) -> None:
        iterations: range = self._literal_range(statement)
        if not isinstance(statement.target, ast.Name):
            self._refuse(statement,
                         "a graph body's for loop binds one name; the loop's launches "
                         "cannot reach it anyway (their arguments are the graph's "
                         "parameters)")
        if statement.target.id in self._param_indexes:
            self._refuse(statement,
                         f"the for loop's name shadows the graph parameter "
                         f"'{statement.target.id}': the loop binds the name on the "
                         f"python backend, the plan maps it to the parameter")
        for _ in iterations:
            self._walk_body(statement.body)

    def _literal_range(self, statement: ast.For) -> range:
        iterator: ast.expr = statement.iter
        if not (isinstance(iterator, ast.Call) and isinstance(iterator.func, ast.Name)
                and iterator.func.id == "range"):
            self._refuse(statement,
                         "a graph body's for loops run `range` over literals: the "
                         "unrolled launches are part of the fixed topology")
        if iterator.keywords:
            self._refuse(statement, "range takes literal positional bounds here")
        bounds: List[int] = []
        for argument in iterator.args:
            value: Optional[int] = self._literal_int(argument)
            if value is None:
                self._refuse(statement,
                             "a for loop's range must be literals: a count that varies "
                             "per call changes the topology")
            bounds.append(value)
        try:
            return range(*bounds)
        except (ValueError, TypeError):
            self._refuse(statement,
                         f"range({', '.join(str(b) for b in bounds)}) is not a valid "
                         f"range")

    def _literal_int(self, node: ast.expr) -> Optional[int]:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Sub):
            operand: Optional[int] = self._literal_int(node.operand)
            return -operand if operand is not None else None
        value: object = _literal_value(node)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return None

    def _literal_bool(self, node: ast.expr) -> Optional[bool]:
        """The truth of a build-time-decidable condition, or None (the folder's)."""
        return self._literals.literal_bool(node)

    def _literal_object(self, node: ast.expr) -> object:
        """The build-time value of an expression, or `_UNRESOLVED` (the folder's)."""
        return self._literals.literal_object(node)

    def _refuse(self, node: ast.AST, message: str) -> NoReturn:
        raise NotImplementedError  # BodyBuilder's own; declared for `self.`

    def _record_call(self, call: ast.Call, spine: bool,
                     token: Optional[str] = None) -> object:
        # BodyBuilder's own; declared for `self.` The answer is the node
        # index a kernel launch recorded (an int), or the BLOCK a subgraph
        # call spliced (a list of indexes -- section 8.4): a token covers
        # one or the other, and a wait/scope connects every node of it.
        raise NotImplementedError


def _literal_value(node: ast.expr) -> Optional[object]:
    """The value of an int literal, spelled for the interpreter that parses it."""
    if isinstance(node, ast.Constant):
        return node.value
    # 3.7 spells integer literals `ast.Num`, a class later ASTs removed; the
    # attribute is reached through getattr so the spelling stays importable.
    legacy: object = getattr(node, "n", None)
    return legacy if isinstance(legacy, int) and not isinstance(legacy, bool) else None
