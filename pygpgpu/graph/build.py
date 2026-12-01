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
import inspect
from types import FunctionType
from typing import Callable, Dict, List, NoReturn, Optional, Set, Tuple

import numpy as np

from ..kernel import PyKernel
from ..kernel.translator.source_text import parse_kernel_body
from .plan import GraphNode, GraphPlan
from .vet import KernelVetMixin, _function_body, _positional_params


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
    :class:`KernelVetMixin`, which shares this class's state.
    """

    kernels: Dict[str, PyKernel]
    _vetted: Set[int]
    _counts: Dict[str, int]

    def __init__(self, func: FunctionType, param_names: List[str]) -> None:
        self._func: FunctionType = func
        self._filename: str = getattr(func.__code__, "co_filename", "")
        self._param_indexes: Dict[str, int] = {name: index
                                               for index, name in enumerate(param_names)}
        self._nodes: List[GraphNode] = []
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

    def build(self) -> GraphPlan:
        """The plan of the whole body: nodes in creation order, edges as declared."""
        statements: List[ast.stmt] = _body_statements(self._func)
        self._walk_body(statements)
        if not self._nodes:
            self._refuse(statements[0],
                         f"'{self._func.__name__}' launches no kernel: a graph body "
                         f"launches at least one kernel")
        return GraphPlan(list(self._nodes))

    # ---------- statements ----------

    def _walk_body(self, statements: List[ast.stmt]) -> None:
        for statement in statements:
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
            self._walk_assignment(statement)
        elif isinstance(statement, ast.With):
            self._walk_with(statement)
        elif isinstance(statement, ast.For):
            self._walk_for(statement)
        elif isinstance(statement, ast.Pass):
            return
        elif isinstance(statement, ast.If):
            self._refuse(statement,
                         "a graph body cannot branch: the topology is fixed per graph "
                         "(conditional nodes are not supported yet)")
        elif isinstance(statement, ast.While):
            self._refuse(statement,
                         "a graph body cannot loop on a runtime condition: the topology "
                         "is fixed per graph")
        elif isinstance(statement, ast.Return):
            self._refuse(statement,
                         "a graph body returns nothing: results travel through the "
                         "output arrays the caller passed")
        else:
            self._refuse(statement,
                         "a graph body's statements are kernel launches, token bindings "
                         "(`fa = kernel.launch(...)`), token waits, `with` joins and "
                         "literal `for` loops")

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
        arg_params: Dict[str, int] = self._bind_site(call, kernel, func_name)
        parents: Set[int] = set(self._persistent)
        for scope in self._scopes:
            parents |= scope
        name: str = self._node_name(func_name)
        index: int = len(self._nodes)
        self._nodes.append(GraphNode(name, kernel, work_sizes, arg_params, parents,
                                     token))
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

    def _bind_site(self, call: ast.Call, kernel: PyKernel,
                   func_name: str) -> Dict[str, int]:
        """Which graph parameter feeds each kernel parameter this call passes."""
        kernel_params: List[str] = _positional_params(kernel.raw_func)
        mapping: Dict[str, int] = {}
        position: int = 0
        for argument in call.args:
            if isinstance(argument, ast.Starred):
                self._refuse(call,
                             "a graph body's kernel calls name their arguments "
                             "directly (no *args)")
            position = self._bind_one(argument, position, mapping, kernel_params,
                                      func_name, call)
        for keyword in call.keywords:
            if keyword.arg is None:
                self._refuse(call,
                             "a graph body's kernel calls name their arguments "
                             "directly (no **kwargs)")
            if not isinstance(keyword.value, ast.Name):
                self._refuse(call,
                             "kernel call arguments must be the graph's own "
                             "parameters, named directly")
            if keyword.arg not in kernel_params:
                self._refuse(call,
                             f"'{keyword.arg}' is not a parameter of '{func_name}'")
            if keyword.arg in mapping:
                self._refuse(call,
                             f"the call of '{func_name}' binds '{keyword.arg}' twice")
            graph_index: Optional[int] = self._param_indexes.get(keyword.value.id)
            if graph_index is None:
                self._not_a_parameter(keyword.value, keyword.value.id)
            mapping[keyword.arg] = graph_index
        if position > len(kernel_params):
            self._refuse(call,
                         f"the call of '{func_name}' passes more arguments than the "
                         f"kernel declares")
        # A parameter the site does not pass travels with its default. An ARRAY
        # default is one object for the life of the process, shared by every
        # node that omits it, and no token can declare its ordering.
        signature_parameters = inspect.signature(kernel.raw_func).parameters
        for kernel_param in kernel_params:
            if kernel_param in mapping:
                continue
            default: object = signature_parameters[kernel_param].default
            if isinstance(default, np.ndarray):
                self._refuse(call,
                             f"'{func_name}' declares an array default for "
                             f"'{kernel_param}': a graph body cannot declare the "
                             f"ordering of a default it does not pass; pass it "
                             f"explicitly")
        return mapping

    def _bind_one(self, argument: ast.expr, position: int, mapping: Dict[str, int],
                  kernel_params: List[str], func_name: str,
                  call: ast.Call) -> int:
        if not isinstance(argument, ast.Name):
            self._refuse(call,
                         "kernel call arguments must be the graph's own parameters, "
                         "named directly")
        if position >= len(kernel_params):
            self._refuse(call,
                         f"the call of '{func_name}' passes more arguments than the "
                         f"kernel declares")
        graph_index: Optional[int] = self._param_indexes.get(argument.id)
        if graph_index is None:
            self._not_a_parameter(argument, argument.id)
        if kernel_params[position] in mapping:
            self._refuse(call,
                         f"the call of '{func_name}' binds "
                         f"'{kernel_params[position]}' twice")
        mapping[kernel_params[position]] = graph_index
        return position + 1

    def _not_a_parameter(self, node: ast.expr, name: str) -> NoReturn:
        self._refuse(node,
                     f"'{name}' is not a parameter of this graph: a kernel call's "
                     f"arguments are the graph's own parameters, named directly")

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
