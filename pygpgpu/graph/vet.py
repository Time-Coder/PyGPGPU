# The kernel side of the graph build: resolving a body name to a @kernel and
# vetting the ones the plan admits.
#
# A graph node is ONE launch of ONE kernel, which rules out more of the kernel
# zoo than it admits: value-returning kernels (their claim-word read-back is a
# per-launch host operation), multi-pass bodies (one node per pass is the
# translator's business, not a graph's), nested launches (dynamic parallelism
# is its own feature) and array defaults the body does not pass (one object
# for the life of the process, ordering undeclarable). A method kernel is
# reached only through a method graph's receiver spelling (`self.<kernel>`);
# a bare NAME still refuses. Every refusal names its reason; each check runs
# once per kernel object, however many body names alias it.
#
# The mixin shares BodyBuilder's state: `kernels` (resolved per body name),
# `_vetted` (kernel objects already checked), `_counts` (node-name ordinals)
# and `_func` (the graph function, for refusals and name resolution).
from __future__ import annotations

import ast
import inspect
from types import FunctionType
from typing import Callable, Dict, List, NoReturn, Optional, Set, Tuple

from ..kernel import PyKernel
from ..kernel.translator.dispatch_domain import _is_magic_loop_stmt, _parameter_names_of
from ..kernel.translator.source_text import parse_kernel_body


class KernelVetMixin:
    """The name-to-kernel resolution and the per-kernel structural checks."""

    kernels: Dict[str, PyKernel]
    _vetted: Set[int]
    _counts: Dict[str, int]
    _func: FunctionType
    # A method graph's receiver name (`self`); set by the builder only when
    # the body reaches a receiver spelling.
    _receiver_name: str

    def _kernel_of(self, name: str, node: ast.expr) -> PyKernel:
        if name in self.kernels:
            return self.kernels[name]
        value: Optional[object] = _lookup_name(self._func, name)
        if value is None:
            self._refuse(node, f"'{name}' is not defined")
        if not isinstance(value, PyKernel):
            self._refuse(node,
                         f"'{name}' is not a @kernel function: a graph body may only "
                         f"call kernels")
        if getattr(value, "_is_method", False):
            self._refuse(node,
                         f"'{name}' is a method kernel: a graph body calls "
                         f"module-level kernels (a method takes a receiver), or "
                         f"reaches one through the receiver (`self.{name}(...)`) in "
                         f"a method graph")
        self._vet_kernel(value, name, node)
        self.kernels[name] = value
        return value

    def _receiver_kernel_of(self, attribute: str, node: ast.expr) -> PyKernel:
        """The method kernel a body's `self.<attribute>` call names.

        A method GRAPH's receiver joins the data flow: `self.scale[(4,)](x, out)`
        records a node whose kernel is the owner class's `scale` method kernel,
        and the executor binds the receiver's members for it per call -- the
        scalar ones packed into the struct the compiled kernel declares as its
        first device argument, the ndarray ones as their own `_self_<attr>`
        parameters. The owner resolves the same way a kernel's own classmethod
        does, from the graph function's qualname; a bare NAME still refuses
        (the receiver spelling is the only one that carries one).
        """
        full_name: str = f"{self._receiver_name}.{attribute}"
        if full_name in self.kernels:
            return self.kernels[full_name]
        owner: object = getattr(self, "_receiver_owner", None)
        value: object = getattr(owner, attribute, None)
        if value is None or not isinstance(value, PyKernel):
            self._refuse(node,
                         f"'{self._receiver_name}.{attribute}' is not a @kernel "
                         f"method of {getattr(owner, '__name__', owner)!r}: a graph "
                         f"body's receiver calls are the owner class's kernels")
        if not getattr(value, "_is_method", False):
            self._refuse(node,
                         f"'{self._receiver_name}.{attribute}' is not a method "
                         f"kernel: the receiver spelling is for the owner class's "
                         f"@kernel methods")
        self._vet_kernel(value, full_name, node)
        self._vet_receiver_writes(value, full_name, node)
        self.kernels[full_name] = value
        return value

    def _vet_receiver_writes(self, kernel: PyKernel, name: str,
                             node: ast.expr) -> None:
        """Refuse a method kernel that WRITES a receiver member.

        The receiver's members travel through a graph as read-only
        configuration: each node's struct is packed from the instance at
        launch-prep time, so a member one node writes would be invisible to
        the packed copies of the others (and to the next call's pack). The
        graph-parameter spelling is the way a data product crosses nodes.
        """
        for member in _receiver_member_writes(kernel):
            self._refuse(node,
                         f"'{name}' writes the receiver member '{member}': a graph "
                         f"node's receiver members are read-only configuration, "
                         f"packed per call from the instance. Mutate the member "
                         f"between calls, or carry the product in an array "
                         f"parameter the nodes share")


    def _vet_kernel(self, kernel: PyKernel, name: str, node: ast.expr) -> None:
        """The one-kernel structural checks, run once per kernel object."""
        if id(kernel) in self._vetted:
            return
        self._vetted.add(id(kernel))
        raw_func: Callable = kernel.raw_func
        tree: ast.Module = parse_kernel_body(raw_func)
        for inner in ast.walk(tree):
            if isinstance(inner, ast.Return) and inner.value is not None:
                self._refuse_at(inner, raw_func,
                                f"'{name}' returns a value: kernels that answer "
                                f"through the claim-word read-back cannot be graph "
                                f"nodes yet; write into an output array instead")
            if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Subscript):
                self._refuse_at(inner, raw_func,
                                f"'{name}' launches another kernel from device code "
                                f"(dynamic parallelism); a nested-launch kernel cannot "
                                f"be a graph node")
        params: Set[str] = _parameter_names_of(raw_func)
        dispatches: List[ast.stmt] = [
            statement for statement in _function_body(tree)
            if _is_magic_loop_stmt(statement, params)]
        if len(dispatches) > 1:
            self._refuse_at(dispatches[1], raw_func,
                            f"'{name}' has {len(dispatches)} dispatch loops: a "
                            f"multi-pass body launches once per pass, and a graph node "
                            f"is one launch")

    def _node_name(self, func_name: str) -> str:
        count: int = self._counts.get(func_name, 0) + 1
        self._counts[func_name] = count
        return func_name if count == 1 else f"{func_name}#{count}"

    def _refuse(self, node: ast.AST, message: str) -> NoReturn:
        raise NotImplementedError  # BodyBuilder's own; declared for `self.`

    def _refuse_at(self, node: ast.AST, func: Callable, message: str) -> NoReturn:
        raise NotImplementedError  # BodyBuilder's own; declared for `self.`


def _receiver_member_writes(kernel: PyKernel) -> "Set[str]":
    """The receiver members a method kernel's body WRITES.

    Three store shapes: `self.x = v`, `self.x += v` (augmented), and
    `self.arr[i] = v` (a subscript store into a member array). The scan is a
    store-root walk over the kernel's own body -- the same conservative
    shape the graph audit's `param_io` applies to parameters.
    """
    receiver: str = getattr(kernel, "_self_param", "") or ""
    if not receiver:
        return set()
    tree: ast.Module = parse_kernel_body(kernel.raw_func)
    written: Set[str] = set()
    for node in ast.walk(tree):
        target: object = None
        if isinstance(node, ast.Assign):
            target = node.targets[0] if node.targets else None
        elif isinstance(node, ast.AugAssign):
            target = node.target
        if not isinstance(target, (ast.Attribute, ast.Subscript)):
            continue
        base: object = target.value if isinstance(target, ast.Subscript) else target
        while isinstance(base, ast.Subscript):
            base = base.value
        if isinstance(base, ast.Attribute):
            base = base.value
        if isinstance(base, ast.Name) and base.id == receiver:
            member: str = ""
            if isinstance(target, ast.Attribute):
                member = target.attr
            elif isinstance(target.value, ast.Attribute):
                member = target.value.attr
            if member:
                written.add(member)
    return written


def _lookup_name(func: Callable, name: str) -> Optional[object]:
    """The value a body name resolves to: the function's globals, then its cells."""
    scope: Dict[str, object] = getattr(func, "__globals__", {})
    if name in scope:
        return scope[name]
    code: object = getattr(func, "__code__", None)
    freevars: Tuple[str, ...] = tuple(getattr(code, "co_freevars", ()) or ())
    for cell_name, cell in zip(freevars, getattr(func, "__closure__", None) or ()):
        if cell_name == name:
            try:
                return cell.cell_contents
            except ValueError:
                return None
    return None


def _positional_params(func: Callable) -> List[str]:
    """The parameter names a positional call binds, in declaration order.

    `_parameter_names_of` answers a SET -- the translator only ever tests
    membership -- and `list(set)` order is hash order, which would scramble
    the mapping from a call's positional arguments to the graph's parameters.
    """
    return [name for name, parameter in inspect.signature(func).parameters.items()
            if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                  inspect.Parameter.POSITIONAL_OR_KEYWORD)]


def _function_body(tree: ast.Module) -> List[ast.stmt]:
    definition: ast.stmt = tree.body[0]
    if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return definition.body
    return tree.body
