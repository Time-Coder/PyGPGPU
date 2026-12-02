# Building the plan of a `@graph` body: one walk that validates and records.
#
# The whitelist a graph body accepts is tiny -- kernel launches, token
# bindings, persistent token waits (`fa.wait()` / `fa.result()` statements),
# scoped joins (`with fa, fb:`), and literal `for` loops -- so the validating
# walk and the recording walk are ONE walk: every statement is either refused
# with its reason or recorded as part of the plan. Nothing is executed here:
# the device build interprets the source's structure (which kernel each call
# names, which graph parameter feeds each argument, where the waits and scopes
# sit), and the python backend runs the body separately with the real kernels.
# Keeping the two apart is what makes the plan static -- no value of any
# argument reaches it.
#
# Two spellings declare a dependence, and they differ in how far it reaches:
# a wait STATEMENT is persistent (every node after it inherits the edge, the
# same way a bare call's self-wait does), while a `with` block is scoped (the
# edge ends with the block). On the python backend the statement waits are
# real blocking joins, so the statement order there is a total order that the
# declared edges always honor.
#
# AST spelling notes: slices are wrapped in `ast.Index` before 3.9 and integer
# literals are `ast.Num` before 3.8, and both wrapper classes are gone from
# later interpreters, so every read goes through the guarded helpers below.
from __future__ import annotations

import ast
from types import FunctionType
from typing import Callable, Dict, List, NoReturn, Optional, Set, Tuple

from ..kernel import PyKernel
from ..kernel.translator.source_text import parse_kernel_body
from .arguments import ArgumentBinder
from .creation import CreationRecorder, is_creation_call
from .literals import LiteralFolder
from .plan import CreatedBuffer, GraphNode, GraphPlan
from .vet import KernelVetMixin, _function_body


def _literal_value(node: ast.expr) -> Optional[object]:
    """The value of an int literal, spelled for the interpreter that parses it."""
    if isinstance(node, ast.Constant):
        return node.value
    # 3.7 spells integer literals `ast.Num`, a class later ASTs removed; the
    # attribute is reached through getattr so the spelling stays importable.
    legacy: object = getattr(node, "n", None)
    return legacy if isinstance(legacy, int) and not isinstance(legacy, bool) else None


def _unwrap_slice(node: ast.expr) -> ast.expr:
    """The expression a subscript's slice names, unwrapping 3.7/3.8's `ast.Index`."""
    index_class: Optional[type] = getattr(ast, "Index", None)  # 3.7/3.8 only
    if index_class is not None and isinstance(node, index_class):
        value: object = getattr(node, "value", None)
        if isinstance(value, ast.expr):
            return value
    return node


class BodyBuilder(KernelVetMixin):
    """Walks one `@graph` function's body, refusing or recording, statement by statement.

    The graph object owns one builder result per function (the plan is static);
    the walk itself is cheap and runs once per graph, on the first call. The
    kernel side of the walk (name resolution and vetting) lives in
    :class:`KernelVetMixin`, which shares this class's state; the build-time
    literal folding lives in :class:`LiteralFolder`, and the kernel-call
    argument binding in :class:`ArgumentBinder` -- the builder composes all
    three and walks the statements.
    """

    kernels: Dict[str, PyKernel]
    _vetted: Set[int]
    _counts: Dict[str, int]

    def __init__(self, func: FunctionType, param_names: List[str]) -> None:
        self._func: FunctionType = func
        self._filename: str = getattr(func.__code__, "co_filename", "")
        self._param_indexes: Dict[str, int] = {name: index
                                               for index, name in enumerate(param_names)}
        self._literals: LiteralFolder = LiteralFolder(func, self._param_indexes)
        self._nodes: List[GraphNode] = []
        # A body `return`'s answer: the graph parameters it named, in the
        # statement's order, and whether the statement spelled a tuple. The
        # walk stops at the return -- statements after it are unreachable
        # python, and the device plan must not launch work the oracle skips.
        self._returned_params: List[str] = []
        self._return_is_tuple: bool = False
        self._return_seen: bool = False
        self._stopped: bool = False
        self.kernels: Dict[str, PyKernel] = {}
        # The persistent set: bare calls self-wait into it, and `fa.wait()` /
        # `fa.result()` statements add their tokens to it. Every node recorded
        # while a token is in this set inherits the edge -- that is what makes
        # the bare-call chain and the statement waits reach everything after
        # them. The scoped alternative is a `with` block (see `_scopes`).
        self._persistent: Set[int] = set()
        self._scopes: List[Set[int]] = []
        self._tokens: Dict[str, int] = {}
        self._vetted: Set[int] = set()
        self._counts: Dict[str, int] = {}
        # The body's own creations (`tmp = np.zeros(4, ...)`): the recorder
        # owns the tables, the binder reads the same dict LIVE (a creation
        # recorded before a call is visible to that call's binding, python's
        # own order), and the plan carries the list at build's end. It reads
        # `_tokens`, so it is built AFTER that table exists.
        self._creations: CreationRecorder = CreationRecorder(
            self._literals, self._param_indexes, self._tokens, self._refuse)
        self._created_index: Dict[str, object] = self._creations.created
        self._binder: ArgumentBinder = ArgumentBinder(
            self._literals, self._param_indexes, self._refuse,
            self._created_index)
        self._created_index: Dict[str, object] = self._creations.created

    def build(self) -> GraphPlan:
        """The plan of the whole body: nodes in creation order, edges as declared."""
        statements: List[ast.stmt] = _body_statements(self._func)
        self._walk_body(statements)
        if not self._nodes:
            self._refuse(statements[0],
                         f"'{self._func.__name__}' launches no kernel: a graph body "
                         f"launches at least one kernel")
        plan: GraphPlan = GraphPlan(list(self._nodes), self._returned_params)
        plan.return_is_tuple = self._return_is_tuple
        created_list: List[CreatedBuffer] = []
        for created in self._creations.created.values():
            if isinstance(created, CreatedBuffer):
                created_list.append(created)
        plan.created = created_list
        plan.creation_fill = dict(self._creations.fill_values)
        return plan

    # ---------- statements ----------

    def _walk_body(self, statements: List[ast.stmt]) -> None:
        for statement in statements:
            if self._stopped:
                # Statements after a body `return` are unreachable python: the
                # walk stops, and the plan records no node the oracle would
                # never run.
                return
            self._walk_statement(statement)

    def _walk_statement(self, statement: ast.stmt) -> None:
        if isinstance(statement, ast.Expr):
            if not isinstance(statement.value, ast.Call):
                self._refuse(statement,
                             "a graph body's expression statements are kernel launches "
                             "and token waits")
            if self._is_wait_form(statement.value):
                self._declare_persistent_wait(statement.value)
            else:
                # A bare call is the spine (it self-waits); a `.launch` whose
                # token the body discards starts a free limb.
                spine: bool = not self._is_launch_form(statement.value)
                self._record_call(statement.value, spine=spine)
        elif isinstance(statement, ast.Assign):
            if is_creation_call(statement.value):
                self._walk_creation(statement)
                return
            self._walk_assignment(statement)
        elif isinstance(statement, ast.With):
            self._walk_with(statement)
        elif isinstance(statement, ast.For):
            self._walk_for(statement)
        elif isinstance(statement, ast.Pass):
            return
        elif isinstance(statement, ast.If):
            self._walk_if(statement)
        elif isinstance(statement, ast.While):
            self._refuse(statement,
                         "a graph body cannot loop on a runtime condition: the topology "
                         "is fixed per graph")
        elif isinstance(statement, ast.Return):
            self._walk_return(statement)
        else:
            self._refuse(statement,
                         "a graph body's statements are kernel launches, token bindings "
                         "(`fa = kernel.launch(...)`), token waits, `with` joins, "
                         "literal `for` loops and literal-shaped array creations")

    def _walk_creation(self, statement: ast.Assign) -> None:
        """A literal-shaped array creation: `tmp = np.zeros(4, dtype=np.float32)`.

        The recorder (`graph/creation.py`) validates and records; the plan's
        created list and the binder's visible-name table are this walk's own
        live state.
        """
        self._creations.walk_creation(statement)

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
        names: List[str] = []
        positions: List[ast.expr] = (list(value.elts)
                                     if isinstance(value, ast.Tuple)
                                     else [value])
        is_tuple: bool = isinstance(value, ast.Tuple)
        for position in positions:
            if not isinstance(position, ast.Name):
                self._refuse(position,
                             "a graph body's return names the graph parameters "
                             "it hands back: the values ARE the caller's arrays, "
                             "written in place by the launches -- a computed "
                             "expression has no plan fact to travel in")
            name: str = position.id
            if name not in self._param_indexes:
                self._refuse(position,
                             f"'{name}' is not a parameter of this graph: a return "
                             f"hands back the graph's own arrays, written in place "
                             f"by the launches")
            names.append(name)
        self._returned_params = names
        self._return_is_tuple = is_tuple
        self._return_seen = True
        self._stopped = True

    def _walk_assignment(self, statement: ast.Assign) -> None:
        targets: List[ast.expr] = statement.targets
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            self._refuse(statement,
                         "a launch token binds to one plain name: "
                         "`fa = kernel.launch(...)`")
        if targets[0].id in self._param_indexes:
            self._refuse(statement,
                         f"a token must not shadow the graph parameter "
                         f"'{targets[0].id}': on the python backend the binding "
                         f"would replace the caller's value")
        call: ast.expr = statement.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "launch"):
            self._refuse(statement,
                         "only `name = kernel.launch(...)` may be assigned in a graph "
                         "body; a bare call is a statement, not a value")
        index: int = self._record_call(call, spine=False,
                                       token=targets[0].id)
        self._tokens[targets[0].id] = index
    def _walk_with(self, statement: ast.With) -> None:
        entered: Set[int] = set()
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
            entered.add(self._tokens[token_name])
        self._scopes.append(entered)
        try:
            self._walk_body(statement.body)
        finally:
            self._scopes.pop()

    def _walk_if(self, statement: ast.If) -> None:
        """One branch of a build-time-decidable `if`: only the taken side is walked.

        The topology is fixed per graph, so a branch whose condition the BUILD
        cannot answer is refused -- but a LITERAL condition (`if True:`,
        `if DEBUG:` over a module constant) is decidable right here, and the
        untaken branches never reach the plan. This is the `for`-unrolling
        contract's mirror: a literal `for` unrolls at build, a literal `if`
        folds at build, and both keep the plan static with no runtime cost.
        A runtime condition has no build-time answer; the refusal names the
        graph-parameter spelling that WOULD carry it (conditional nodes are
        their own feature, on the backends whose graph API has one).
        """
        condition: Optional[bool] = self._literal_bool(statement.test)
        if condition is None:
            self._refuse(statement.test,
                         "a graph body's `if` needs a build-time-decidable "
                         "condition: a literal or a module constant (`if "
                         "DEBUG:`) -- a condition the build cannot answer "
                         "changes the topology per call; pass the value as a "
                         "graph parameter and branch in the kernels")
        if condition:
            self._walk_body(statement.body)
        else:
            self._walk_body(statement.orelse)

    def _literal_bool(self, node: ast.expr) -> Optional[bool]:
        """The truth of a build-time-decidable condition, or None (the folder's)."""
        return self._literals.literal_bool(node)

    def _literal_object(self, node: ast.expr) -> object:
        """The build-time value of an expression, or `_UNRESOLVED` (the folder's)."""
        return self._literals.literal_object(node)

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

    def _is_wait_form(self, call: ast.Call) -> bool:
        """Whether a statement call is `fa.wait()` / `fa.result()` on a bound name."""
        return (isinstance(call.func, ast.Attribute)
                and call.func.attr in ("wait", "result")
                and isinstance(call.func.value, ast.Name))

    def _is_launch_form(self, call: ast.Call) -> bool:
        """Whether a call's callee is the `.launch` method (a free limb, not the spine)."""
        return isinstance(call.func, ast.Attribute) and call.func.attr == "launch"

    def _declare_persistent_wait(self, call: ast.Call) -> None:
        """The statement form of a join: the token joins the PERSISTENT set.

        Every node recorded after this statement inherits the edge -- the same
        reach a bare call's self-wait has. The scoped spelling is `with fa, fb:`,
        whose edges end with the block; a wait statement has no end, which is
        exactly what the python backend's blocking join means too.
        """
        func: ast.expr = call.func
        if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)):
            self._refuse(call, "a wait names a launch token: `fa.wait()`")
        token_name: str = func.value.id
        if token_name not in self._tokens:
            self._refuse(call,
                         f"'{token_name}' is not a launch token: bind one with "
                         f"`fa = kernel.launch(...)`, then wait it")
        if call.args or call.keywords:
            self._refuse(call,
                         "a graph body's wait/result take no arguments: the edge is "
                         "the whole declaration")
        self._persistent.add(self._tokens[token_name])

    # ---------- calls ----------
    def _record_call(self, call: ast.Call, spine: bool,
                     token: Optional[str] = None) -> int:
        kernel: object
        work_sizes: Optional[object]
        kernel, work_sizes, func_name = self._resolve_callee(call.func)
        arg_params: Dict[str, int]
        arg_consts: Dict[str, object]
        arg_created: Dict[str, str]
        arg_params, arg_consts, arg_created = self._binder.bind_site(call, kernel,
                                                                     func_name)
        parents: Set[int] = set(self._persistent)
        for scope in self._scopes:
            parents |= scope
        name: str = self._node_name(func_name)
        index: int = len(self._nodes)
        node: GraphNode = GraphNode(name, kernel, work_sizes, arg_params, parents,
                                    token)
        node.arg_consts = arg_consts
        node.arg_created = arg_created
        self._nodes.append(node)
        if spine:
            self._persistent.add(index)
        return index

    def _resolve_callee(self, func: ast.expr) -> Tuple[PyKernel, Optional[object], str]:
        """The kernel a call names, its literal bracket (if any), and the name."""
        work_sizes: Optional[object] = None
        target: ast.expr = func
        if isinstance(target, ast.Attribute):
            if target.attr != "launch":
                self._refuse(func,
                             f"'.{target.attr}' is not a launch: a graph body calls "
                             f"kernels, optionally bracketed and with `.launch()`")
            target = target.value
        if isinstance(target, ast.Subscript):
            work_sizes = self._bracket_of(target)
            target = target.value
        if isinstance(target, ast.Subscript):
            self._refuse(func, "a kernel call carries one work-size bracket")
        if not isinstance(target, ast.Name):
            self._refuse(func, "a graph body calls kernels by name")
        name: str = target.id
        if name in self._tokens:
            self._refuse(func, f"'{name}' is a launch token, not a kernel")
        kernel: object = self._kernel_of(name, func)
        return kernel, work_sizes, name

    def _bracket_of(self, subscript: ast.Subscript) -> object:
        try:
            value: object = ast.literal_eval(_unwrap_slice(subscript.slice))
        except (ValueError, TypeError, SyntaxError):
            self._refuse(subscript,
                         "the work-size bracket must be a literal: a number or a "
                         "(blocks, threads) pair")
        if isinstance(value, str):
            self._refuse(subscript,
                         "a graph body cannot select a backend: select on the graph "
                         "object (`pipeline['cuda'](...)`)")
        if not isinstance(value, int) and not (
                isinstance(value, tuple) and _tuple_of_ints(value)):
            self._refuse(subscript,
                         "the bracket names a work size: a number or a "
                         "(blocks, threads) pair")
        return value

    def _not_a_parameter(self, node: ast.expr, name: str) -> None:
        self._binder._not_a_parameter(node, name)

    def _refuse(self, node: ast.AST, message: str) -> NoReturn:
        self._refuse_at(node, self._func, message)

    def _refuse_at(self, node: ast.AST, func: Callable, message: str) -> NoReturn:
        error: SyntaxError = SyntaxError(message)
        error.filename = getattr(getattr(func, "__code__", None), "co_filename", "")
        error.lineno = getattr(node, "lineno", 1)
        error.offset = getattr(node, "col_offset", 0) + 1
        raise error


def _body_statements(func: Callable) -> List[ast.stmt]:
    return _function_body(parse_kernel_body(func))


def _tuple_of_ints(value: tuple) -> bool:
    """Whether a bracket is (int...) at one or two ranks -- the work-size spellings."""
    for item in value:
        if isinstance(item, int) and not isinstance(item, bool):
            continue
        if isinstance(item, tuple) and _tuple_of_ints(item):
            continue
        return False
    return True
