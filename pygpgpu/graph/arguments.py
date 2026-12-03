# The kernel-call argument binding a @graph body's walk records.
#
# A call site names, for each of the kernel's parameters, WHERE the value
# comes from -- a graph parameter (an index into the call's values), a
# build-time scalar (a literal or a module constant, snapshotted into the
# plan), a body creation (the plan's own buffer, by name), or a receiver
# member of a method graph (`self.factor`, read fresh from the call's
# instance per launch). All four answers are facts of the plan, frozen at
# build -- the member's NAME is the frozen part, its VALUE is per call; a
# parameter the site omits travels with its own default, and an ARRAY in
# the parameter or constant position the body does not own is refused: an
# array argument is a data flow whose ordering the graph's edges must
# declare, so its identity belongs to the caller (pass it as a graph
# parameter).
from __future__ import annotations

import ast
import inspect
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..kernel import PyKernel
from .literals import LiteralFolder, _UNRESOLVED
from .vet import _positional_params


class ArgumentBinder:
    """The per-call-site binding one body walk uses.

    The class carries the walk's own scope facts through the folder (a name
    that is a graph parameter is the parameter, never an outer name) and the
    refusal positioner (every message lands on the call that caused it). A
    node argument names one of four sources -- a graph parameter (an index
    into the call's values), a build-time scalar (snapshotted into the
    plan), a body creation (the plan's own buffer, by name) or a receiver
    member (a method graph's `self.<attr>`, by member name) -- and the four
    answer tables are disjoint by construction.
    """

    def __init__(self, folder: LiteralFolder, param_indexes: Dict[str, int],
                 refuse_at, created_index: Optional[Dict[str, object]] = None,
                 receiver_name: Optional[str] = None) -> None:
        self._folder: LiteralFolder = folder
        self._param_indexes: Dict[str, int] = param_indexes
        # The method graph's receiver parameter name (`self`/`cls`), or None
        # for a plain graph: a `receiver_name.<attr>` argument names a
        # member of the call's instance.
        self._receiver_name: Optional[str] = receiver_name
        # The walk's LIVE creation table (the same dict object the builder
        # fills as it walks): a creation recorded before a call is visible to
        # that call's binding, python's own order. Never copied -- the
        # binder must see what the walk has seen so far.
        self._created_index: Dict[str, object] = (
            created_index if created_index is not None else {})
        # `refuse_at` is the walk's own `_refuse` -- a one-argument (node,
        # message) positioner that already knows the body function; the
        # binder's refusals land exactly where the walk's do.
        self._refuse = refuse_at

    def bind_site(self, call: ast.Call, kernel: PyKernel,
                  func_name: str
                  ) -> "Tuple[Dict[str, int], Dict[str, object], Dict[str, str], Dict[str, str], Dict[str, object]]":
        """Which source feeds each kernel parameter.

        The mapping answers by position for the parameters the call passes
        explicitly; a parameter the call omits travels with its default. The
        consts table carries the call's build-time scalars (a literal or a
        module constant the body names directly), the created table the
        body's own buffers by NAME, and the members table the receiver
        members (`self.<attr>`) by NAME -- all four answers are facts of the
        plan, frozen at build; the member's VALUE is read from the call's
        instance per launch.
        """
        kernel_params: List[str] = _positional_params(kernel.raw_func)
        if getattr(kernel, "_is_method", False):
            # A method kernel reached through the receiver: its first
            # parameter never passes through the call site (the executor
            # binds the receiver's packed members for it), so the binding
            # maps the call's arguments onto the remaining parameters.
            kernel_params = [name for name in kernel_params
                             if name != kernel._self_param]
        mapping: Dict[str, int] = {}
        consts: Dict[str, object] = {}
        # The argument's own expression, for every constant that is not a
        # bare literal (G-10): the executor re-folds it against the defining
        # module's CURRENT globals per call, so a changed constant answers
        # the changed value exactly as the python oracle does. A literal
        # stays frozen -- a literal cannot change, and python agrees.
        exprs: Dict[str, object] = {}
        created: Dict[str, str] = {}
        members: Dict[str, str] = {}
        position: int = 0
        for argument in call.args:
            if isinstance(argument, ast.Starred):
                self._refuse(call,
                             "a graph body's kernel calls name their arguments "
                             "directly (no *args)")
            position = self._bind_one(argument, position, mapping, consts,
                                      created, members, kernel_params,
                                      func_name, call, exprs)
        for keyword in call.keywords:
            keyword_name: Optional[str] = keyword.arg
            if keyword_name is None:
                self._refuse(call,
                             "a graph body's kernel calls name their arguments "
                             "directly (no **kwargs)")
                continue
            if keyword_name not in kernel_params:
                self._refuse(call,
                             f"'{keyword_name}' is not a parameter of '{func_name}'")
            if keyword_name in mapping or keyword_name in consts \
                    or keyword_name in created or keyword_name in members:
                self._refuse(call,
                             f"the call of '{func_name}' binds '{keyword_name}' twice")
            keyword_value: ast.expr = keyword.value
            if isinstance(keyword_value, ast.Name) \
                    and keyword_value.id in self._created_index:
                created[keyword_name] = keyword_value.id
                continue
            keyword_member: Optional[str] = self._member_of(keyword_value)
            if keyword_member is not None:
                members[keyword_name] = keyword_member
                continue
            keyword_const: object = self._folder.literal_object(keyword_value)
            if keyword_const is not _UNRESOLVED:
                self._refuse_an_array(keyword_value, keyword_name, keyword_const)
                consts[keyword_name] = keyword_const
                if not isinstance(keyword_value, ast.Constant):
                    exprs[keyword_name] = keyword_value
                continue
            if not isinstance(keyword_value, ast.Name):
                self._refuse(call,
                             f"the call of '{func_name}' passes '{keyword_name}' an "
                             f"expression the build cannot evaluate: a kernel call's "
                             f"arguments are the graph's own parameters, named "
                             f"directly, build-time scalars (literals and module "
                             f"constants), or a method graph's receiver members "
                             f"(`self.<attr>`)")
                continue
            keyword_source: str = keyword_value.id
            graph_index: Optional[int] = self._param_indexes.get(keyword_source)
            if graph_index is None:
                self._not_a_parameter(keyword_value, keyword_source)
                continue
            mapping[keyword_name] = graph_index
        if position > len(kernel_params):
            self._refuse(call,
                         f"the call of '{func_name}' passes more arguments than the "
                         f"kernel declares")
        # A parameter the site does not pass travels with its default. An ARRAY
        # default is one object for the life of the process, shared by every
        # node that omits it, and no token can declare its ordering. A scalar
        # default is a BUILD-TIME fact like any constant argument: the value
        # snapshots into the plan's consts table, so every executor's scalar
        # fill reads it from there -- an omitted default used to sit in no
        # table at all and the device fill raised KeyError naming it (G-09).
        # A parameter with NO default is a call mistake python would reject:
        # the node cannot launch without it.
        signature_parameters = inspect.signature(kernel.raw_func).parameters
        for kernel_param in kernel_params:
            if kernel_param in mapping or kernel_param in consts \
                    or kernel_param in created or kernel_param in members:
                continue
            parameter: object = signature_parameters[kernel_param]
            default: object = parameter.default
            if default is inspect.Parameter.empty:
                self._refuse(call,
                             f"the call of '{func_name}' passes no argument for "
                             f"'{kernel_param}' and the kernel declares no default: "
                             f"a graph node launches with every argument its call "
                             f"carries")
            if isinstance(default, np.ndarray):
                self._refuse(call,
                             f"'{func_name}' declares an array default for "
                             f"'{kernel_param}': a graph body cannot declare the "
                             f"ordering of a default it does not pass; pass it "
                             f"explicitly")
            consts[kernel_param] = default
        return mapping, consts, created, members, exprs

    def _member_of(self, argument: ast.expr) -> Optional[str]:
        """The receiver member a `self.<attr>` argument names, or None.

        The receiver must be spelled directly -- the bare parameter name the
        graph's own first parameter spells. A deeper chain
        (`self.inner.factor`) or a foreign object's attribute is not a
        member fact the plan can carry.
        """
        if self._receiver_name is None or not isinstance(argument, ast.Attribute):
            return None
        if not isinstance(argument.value, ast.Name) \
                or argument.value.id != self._receiver_name:
            return None
        return argument.attr

    def _bind_one(self, argument: ast.expr, position: int, mapping: Dict[str, int],
                  consts: Dict[str, object], created: Dict[str, str],
                  members: Dict[str, str], kernel_params: List[str],
                  func_name: str, call: ast.Call,
                  exprs: Dict[str, object]) -> int:
        if position >= len(kernel_params):
            self._refuse(call,
                         f"the call of '{func_name}' passes more arguments than the "
                         f"kernel declares")
        kernel_param: str = kernel_params[position]
        # A body creation (`tmp = np.zeros(4, ...)`) names the plan's own
        # buffer: the executor binds its graph-lifetime storage and the
        # oracle a fresh numpy array per call -- a data flow between nodes
        # the caller never sees, which the audit treats like a parameter's.
        if isinstance(argument, ast.Name) and argument.id in self._created_index:
            created[kernel_param] = argument.id
            return position + 1
        # A method graph's receiver member (`self.factor`): the NAME is a
        # fact of the plan, its VALUE is read from the call's instance per
        # launch -- a scalar member only (an ndarray member refuses at
        # executor build, where the instance is first in hand).
        member: Optional[str] = self._member_of(argument)
        if member is not None:
            members[kernel_param] = member
            return position + 1
        # A BUILD-TIME scalar (a literal, a module constant, or arithmetic over
        # them) is snapshotted into the plan: the value is this call's fact,
        # frozen like the bracket is, and no graph parameter carries it.
        literal: object = self._folder.literal_object(argument)
        if literal is not _UNRESOLVED:
            self._refuse_an_array(argument, kernel_param, literal)
            consts[kernel_param] = literal
            if not isinstance(argument, ast.Constant):
                exprs[kernel_param] = argument
            return position + 1
        if not isinstance(argument, ast.Name):
            self._refuse(call,
                         f"the call of '{func_name}' passes '{kernel_param}' an "
                         f"expression the build cannot evaluate: a kernel call's "
                         f"arguments are the graph's own parameters, named "
                         f"directly, build-time scalars (literals and module "
                         f"constants), or a method graph's receiver members "
                         f"(`self.<attr>`)")
            return position + 1
        argument_name: str = argument.id
        graph_index: Optional[int] = self._param_indexes.get(argument_name)
        if graph_index is None:
            self._not_a_parameter(argument, argument_name)
            return position + 1
        if kernel_param in mapping:
            self._refuse(call,
                         f"the call of '{func_name}' binds "
                         f"'{kernel_param}' twice")
        mapping[kernel_param] = graph_index
        return position + 1

    def _refuse_an_array(self, node: ast.expr, name: str, value: object) -> None:
        """An outer ARRAY is a hidden data flow: pass it as a graph parameter."""
        if isinstance(value, np.ndarray):
            self._refuse(node,
                         f"'{name}' cannot take an outer-scope array: "
                         f"an array argument is a data flow the graph's edges "
                         f"must declare; pass the array as a graph parameter")

    def _not_a_parameter(self, node: ast.expr, name: str) -> None:
        # The `self._refuse` this calls raises -- the refusal positioner is
        # the walk's own `_refuse`, which always raises SyntaxError -- but the
        # checker cannot see through the callback, so this is spelled `None`
        # rather than `NoReturn` and every caller treats the answer as
        # unreachable (the graph_index that follows is then Optional, which
        # is what `mapping` records).
        self._refuse(node,
                     f"'{name}' is not a parameter of this graph: a kernel call's "
                     f"arguments are the graph's own parameters, named directly")
