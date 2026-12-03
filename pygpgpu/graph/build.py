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
from .branch_walk import _BranchWalkMixin
from .creation import CreationRecorder, is_creation_call
from .literals import LiteralFolder
from .plan import CreatedBuffer, GraphNode, GraphPlan, _Recording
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


class BodyBuilder(_BranchWalkMixin, KernelVetMixin):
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

    @property
    def _nodes(self) -> List[object]:
        """The top context's node list -- where `_record_call` records."""
        return self._contexts[-1].nodes

    @property
    def _persistent(self) -> Set[int]:
        """The top context's persistent set (mutable in place, so a property works)."""
        return self._contexts[-1].persistent

    @property
    def _scopes(self) -> List[Set[int]]:
        """The top context's `with` scope stack."""
        return self._contexts[-1].scopes

    @property
    def _tokens(self) -> Dict[str, int]:
        """The top context's launch tokens (a token cannot escape its body)."""
        return self._contexts[-1].tokens

    def __init__(self, func: FunctionType, param_names: List[str],
                 receiver_name: Optional[str] = None,
                 receiver_owner: Optional[object] = None) -> None:
        self._func: FunctionType = func
        self._filename: str = getattr(func.__code__, "co_filename", "")
        # The method graph's receiver facts: the receiver PARAMETER's name
        # (`self`/`cls`) and the owner class its `.<kernel>` calls resolve
        # through. None for a plain graph, whose body calls kernels by name
        # only.
        self._receiver_name: Optional[str] = receiver_name
        self._receiver_owner: Optional[object] = receiver_owner
        self._param_indexes: Dict[str, int] = {name: index
                                               for index, name in enumerate(param_names)}
        self._literals: LiteralFolder = LiteralFolder(func, self._param_indexes)
        # The recording contexts: the outer plan first, one per conditional
        # body as the walk descends into one. Nodes, the persistent set, the
        # `with` scopes and the launch tokens are CONTEXT-LOCAL -- a body's
        # edges are body-local indexes and a token bound in a branch cannot
        # escape it (the branch may never run, so a wait outside would
        # block forever). The properties below delegate to the TOP context,
        # which is what makes every statement walk body-agnostic.
        self._contexts: List[_Recording] = [_Recording()]
        # A body `return`'s answer: the graph parameters it named, in the
        # statement's order, and whether the statement spelled a tuple. The
        # walk stops at the return -- statements after it are unreachable
        # python, and the device plan must not launch work the oracle skips.
        self._returned_params: List[str] = []
        self._return_is_tuple: bool = False
        self._return_seen: bool = False
        self._stopped: bool = False
        self.kernels: Dict[str, PyKernel] = {}
        self._vetted: Set[int] = set()
        # The node-name dedup: shared across contexts, so a kernel called in
        # the outer plan and again in a branch body carries distinct names
        # (`fill`, `fill#2`) in the audit's messages.
        self._counts: Dict[str, int] = {}
        # The body's own creations (`tmp = np.zeros(4, ...)`): the recorder
        # owns the tables, the binder reads the same dict LIVE (a creation
        # recorded before a call is visible to that call's binding, python's
        # own order), and the plan carries the list at build's end. Creations
        # are SHARED across contexts: a buffer a branch body creates is the
        # plan's own, visible to the nodes after the conditional too.
        self._creations: CreationRecorder = CreationRecorder(
            self._literals, self._param_indexes, self._tokens, self._refuse)
        self._created_index: Dict[str, object] = self._creations.created
        self._binder: ArgumentBinder = ArgumentBinder(
            self._literals, self._param_indexes, self._refuse,
            self._created_index, self._receiver_name)

    def build(self) -> GraphPlan:
        """The plan of the whole body: nodes in creation order, edges as declared."""
        statements: List[ast.stmt] = _body_statements(self._func)
        self._walk_body(statements)
        outer: List[object] = self._contexts[0].nodes
        if not outer:
            self._refuse(statements[0],
                         f"'{self._func.__name__}' launches no kernel: a graph body "
                         f"launches at least one kernel")
        plan: GraphPlan = GraphPlan(list(outer), self._returned_params)  # ty: ignore[invalid-argument-type]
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
        if work_sizes is None:
            # The geometry is frozen per node: a recording with no bracket
            # would leave the executor's dispatch unanswered, which used to
            # surface as a device-side ValueError at the first call (G-12)
            # while the python backend ran the body -- both refuse here now,
            # at build, where the mistake belongs.
            self._refuse(call,
                         f"the call of '{func_name}' carries no work-size bracket: "
                         f"a graph freezes the launch geometry, so every kernel "
                         f"call in a @graph body spells one "
                         f"(`{func_name}[(blocks, threads)](...)` or "
                         f"`{func_name}[total](...)`)")
        arg_params: Dict[str, int]
        arg_consts: Dict[str, object]
        arg_created: Dict[str, str]
        arg_params, arg_consts, arg_created, arg_members = \
            self._binder.bind_site(call, kernel, func_name)
        parents: Set[int] = set(self._persistent)
        for scope in self._scopes:
            parents |= scope
        name: str = self._node_name(func_name)
        index: int = len(self._nodes)
        node: GraphNode = GraphNode(name, kernel, work_sizes, arg_params, parents,
                                    token)
        node.arg_consts = arg_consts
        node.arg_created = arg_created
        node.arg_members = arg_members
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
        if isinstance(target, ast.Attribute):
            # A method graph's receiver: `self.<kernel>(...)` records a node
            # whose kernel is the owner class's method kernel, and the
            # receiver's members travel for it per call. The receiver name
            # must be spelled directly (`obj.self.<kernel>` refuses -- the
            # callee's base is the receiver PARAMETER, not an outer name).
            if isinstance(target.value, ast.Name) \
                    and target.value.id == self._receiver_name:
                kernel: object = self._receiver_kernel_of(target.attr, func)
                return kernel, work_sizes, f"{self._receiver_name}.{target.attr}"
            self._refuse(func,
                         f"a graph body calls kernels by name (a method graph's "
                         f"receiver reaches its own through "
                         f"`{self._receiver_name or 'self'}.<kernel>(...)`)")
        if not isinstance(target, ast.Name):
            self._refuse(func, "a graph body calls kernels by name")
        name: str = target.id
        if name in self._tokens:
            self._refuse(func, f"'{name}' is a launch token, not a kernel")
        kernel_of: object = self._kernel_of(name, func)
        return kernel_of, work_sizes, name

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
