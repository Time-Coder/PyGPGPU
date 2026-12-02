# The branch and return machinery of a @graph body's walk.
#
# A body `if` spells either a build-time FOLD (a literal condition takes one
# side, the other never reaches the plan) or a runtime CONDITIONAL NODE (a
# bare graph-parameter condition records both branches, whose bodies are
# their own little plans with body-local edges and tokens). A body `return`
# records the graph parameters the call hands back and STOPS the walk --
# statements after it are unreachable python. Both live on a mixin the
# builder composes, reading the walk's recording contexts through `self`.
from __future__ import annotations

import ast
from typing import Callable, Dict, List, Optional, Set

from .plan import GraphConditional, GraphNode, _Recording


class _BranchWalkMixin:
    """The `if` and `return` statement walks BodyBuilder composes.

    The walk's own state (the recording-context stack, the parameter table,
    the refusal positioner, the literal folder) is the builder's; these
    methods read it through `self`, exactly like the KernelVetMixin half
    does -- whose shape this class declares: the state as annotations, the
    builder's own methods as callable ones (the composed class carries the
    real definitions; the MRO gives them to `self`).
    """

    _contexts: List[_Recording]
    _param_indexes: Dict[str, int]
    _returned_params: List[str]
    _return_is_tuple: bool
    _return_seen: bool
    _stopped: bool
    _persistent: Set[int]
    _scopes: List[Set[int]]
    _walk_body: Callable[[List[ast.stmt]], None]
    _literal_bool: Callable[[ast.expr], Optional[bool]]

    def _walk_if(self, statement: ast.If) -> None:
        """A body `if`: folded at build when decidable, a conditional node when not.

        A LITERAL condition (`if True:`, `if DEBUG:` over a module constant)
        folds right here and the untaken branches never reach the plan -- the
        `for`-unrolling contract's mirror, zero runtime cost. A RUNTIME
        condition (`if flag:` over a graph parameter) records BOTH branches
        as one conditional node: the value is set on the device by a
        generated kernel upstream of the node, so the branch the launches
        take is decided per call with no host round trip. The conditional
        joins the spine persistently (every node after the statement
        inherits an edge from it), and each branch is its own little plan:
        body-local edges and tokens, audited and launched as one.
        """
        condition: Optional[bool] = self._literal_bool(statement.test)
        if condition is not None:
            if condition:
                self._walk_body(statement.body)
            else:
                self._walk_body(statement.orelse)
            return
        # ---- the runtime spelling: `if flag:` over a graph parameter ----
        test: ast.expr = statement.test
        if not isinstance(test, ast.Name):
            self._refuse(  # ty: ignore[unresolved-attribute]
                test,
                         "a runtime `if` spells its condition as a bare graph "
                         "parameter (`if flag:`): the device reads the value the "
                         "call supplied -- `not` and comparisons would need device "
                         "code this plan does not carry (have a kernel decide and "
                         "branch instead)")
            return
        if test.id not in self._param_indexes:
            self._refuse(  # ty: ignore[unresolved-attribute]
                test,
                         f"'{test.id}' is not a parameter of this graph: a runtime "
                         f"`if` reads its condition from a graph parameter the call "
                         f"supplies")
            return
        if len(self._contexts) > 1:
            self._refuse(  # ty: ignore[unresolved-attribute]
                statement,
                         "a runtime `if` cannot nest inside a conditional body: one "
                         "level of branches is what the executors carry (flatten the "
                         "branches, or fold the inner condition at build)")
            return
        if statement.orelse and isinstance(statement.orelse[0], ast.If):
            self._refuse(  # ty: ignore[unresolved-attribute]
                statement.orelse[0],
                         "a runtime `elif` chains conditionals: the executors carry "
                         "one branch pair (`if flag: ... else: ...`) -- fold the "
                         "outer condition at build, or restructure the bodies")
            return
        taken: List[GraphNode] = self._walk_branch(statement.body)
        other: Optional[List[GraphNode]] = None
        if statement.orelse:
            other = self._walk_branch(statement.orelse)
        parents: set = set(self._persistent)
        for scope in self._scopes:
            parents |= scope
        count: int = sum(1 for recorded in self._contexts[0].nodes
                         if isinstance(recorded, GraphConditional)) + 1
        conditional: GraphConditional = GraphConditional(
            f"if#{count}", test.id,
            [taken] if other is None else [taken, other], parents)
        index: int = len(self._contexts[0].nodes)
        self._contexts[0].nodes.append(conditional)
        # The spine self-wait: every node recorded after the statement
        # inherits the edge from the conditional -- the branch boundary
        # orders the arrays across it, whichever branch ran.
        self._persistent.add(index)

    def _walk_branch(self, statements: List[ast.stmt]) -> List[GraphNode]:
        """One conditional body: a fresh recording context, walked and popped.

        The body's nodes carry body-local parents and tokens; the context's
        node list IS the body the plan carries. A `return` inside is refused
        (the branch may never run, so the call's answer could not depend on
        it), and a runtime `if` inside is refused (one level of branches).
        """
        self._contexts.append(_Recording())
        self._walk_body(statements)
        body_nodes: List[object] = self._contexts.pop().nodes
        return [node for node in body_nodes if isinstance(node, GraphNode)]

    def _walk_return(self, statement: ast.Return) -> None:
        """A body `return` names graph parameters the caller gets back.

        The values ARE the caller's own objects: an array graph parameter is
        the array object the call passed, and the launches have written it in
        place -- `return out` hands back the same object python's `return out`
        would, with the launches' result inside. A tuple return carries
        several parameters in the statement's order; a bare `return` (or
        `return None`) answers None and still stops the walk, python's own
        unreachable-code rule. Two refusals keep the boundary honest: a
        VALUE expression (`return x + 1`) has no plan fact to travel in (the
        nodes are launches, and no claim word is readable between them), and
        a name that is not a graph parameter has nothing to hand back.

        The walk STOPS here: every statement after the return is unreachable
        python, and recording nodes python would never run would make the
        device plan launch work the oracle skips -- so the builder marks the
        stop and `_walk_body` honors it.
        """
        value: Optional[ast.expr] = statement.value
        if value is None or (isinstance(value, ast.Constant)
                             and value.value is None):
            self._returned_params = []
            self._stopped = True
            return
        if len(self._contexts) > 1:
            self._refuse(statement,  # ty: ignore[unresolved-attribute]
                         "a return inside a runtime `if` runs only when the branch "
                         "does: the call's answer would depend on a value the plan "
                         "cannot carry. Hand the arrays back unconditionally (return "
                         "after the conditional), or write them inside the branch "
                         "and read them through the caller's own objects")
            return
        names: List[str] = []
        positions: List[ast.expr] = (list(value.elts)
                                     if isinstance(value, ast.Tuple)
                                     else [value])
        is_tuple: bool = isinstance(value, ast.Tuple)
        for position in positions:
            if not isinstance(position, ast.Name):
                self._refuse(position,  # ty: ignore[unresolved-attribute]
                             "a graph body's return names the graph parameters "
                             "it hands back: the values ARE the caller's arrays, "
                             "written in place by the launches -- a computed "
                             "expression has no plan fact to travel in")
                return
            name: str = position.id
            if name not in self._param_indexes:
                self._refuse(position,  # ty: ignore[unresolved-attribute]
                             f"'{name}' is not a parameter of this graph: a return "
                             f"hands back the graph's own arrays, written in place "
                             f"by the launches")
                return
            names.append(name)
        self._returned_params = names
        self._return_is_tuple = is_tuple
        self._return_seen = True
        self._stopped = True
