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
import builtins
import inspect
import types
from types import FunctionType
from typing import Callable, Dict, List, NoReturn, Optional, Set, Tuple

from ..kernel import PyKernel
from ..kernel.builtin_registry import builtin_name_of
from ..kernel.device_builtins.rt import TRACE_BUILTINS
from ..kernel.translator.dispatch_domain import _dispatch_indexes, _parameter_names_of
from ..kernel.translator.source_text import parse_kernel_body
from ..kernel.translator.walk import _BUILTIN_NAMES, _UNRESOLVED, _declared_scope_names


#: The refusal a traversal call spelled in a graph BODY gets (never a node kernel).
_TRACE_IN_A_GRAPH_BODY = (
    "a graph body cannot call '{name}' itself: ray traversal runs inside a node "
    "kernel -- write a @kernel whose body calls trace(scene, ...) with the rt.Scene "
    "as a parameter, and launch that kernel from the graph body")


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
            # A python builtin (`print`, `len`) is not in the graph's
            # globals -- the not-defined refusal it used to hit named no
            # cause. The body's statement kinds are what they are: a
            # `print` is host output the device has no channel for.
            if hasattr(builtins, name):
                self._refuse(node,
                             f"'{name}' is a python builtin: a graph body's "
                             f"statements are kernel launches, and '{name}' "
                             f"cannot be one (print runs on the host, and a "
                             f"graph launch has no host region of its own)")
            self._refuse(node, f"'{name}' is not defined")
        if not isinstance(value, PyKernel):
            if builtin_name_of(value) in TRACE_BUILTINS:
                # `trace` / `trace_any` named directly: traversal is device work
                # inside a node kernel, and a graph body only launches kernels.
                self._refuse(node, _TRACE_IN_A_GRAPH_BODY.format(name=name))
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

        The class attribute may carry a bound form rather than the kernel
        itself: an INSTANCE method reads through the kernel's `__get__` (a
        `_BoundKernelMethod`), and a CLASSMETHOD kernel reads through
        python's own `classmethod` descriptor (a bound `MethodType` wrapping
        the kernel) -- a classmethod graph's `cls.k` reaches exactly that.
        Both unwrap through `__func__` to the PyKernel the plan records (the
        G-14 fix: the vet demanded the PyKernel itself and refused every
        classmethod spelling).
        """
        full_name: str = f"{self._receiver_name}.{attribute}"
        if full_name in self.kernels:
            return self.kernels[full_name]
        owner: object = getattr(self, "_receiver_owner", None)
        attribute_value: object = getattr(owner, attribute, None)
        unwrapped: object = attribute_value
        if isinstance(unwrapped, types.MethodType):
            # python's own binding rule: the classmethod descriptor returned
            # a MethodType wrapping the PyKernel.
            unwrapped = unwrapped.__func__
        elif hasattr(unwrapped, "__func__"):
            # The kernel's own descriptor: `_BoundKernelMethod.__func__` is
            # the PyKernel it wraps.
            unwrapped = unwrapped.__func__
        if unwrapped is None or not isinstance(unwrapped, PyKernel):
            self._refuse(node,
                         f"'{full_name}' is not a @kernel "
                         f"method of {getattr(owner, '__name__', owner)!r}: a graph "
                         f"body's receiver calls are the owner class's kernels")
        if not getattr(unwrapped, "_is_method", False):
            self._refuse(node,
                         f"'{full_name}' is not a method "
                         f"kernel: the receiver spelling is for the owner class's "
                         f"@kernel methods")
        self._vet_kernel(unwrapped, full_name, node)
        self.kernels[full_name] = unwrapped
        return unwrapped

    def _vet_kernel(self, kernel: PyKernel, name: str, node: ast.expr) -> None:
        """The one-kernel structural checks, run once per kernel object.

        A node launches ONE kernel with ONLY the arguments the call carries --
        the binder maps parameters to graph parameters, build-time scalars,
        body creations and receiver members, and nothing else. A kernel whose
        translation adds hidden device parameters (host-region values, outer
        scope values, object structure pointers) cannot be a node: its
        compiled signature carries parameters the node's argument mapping
        does not know, and the launch would either fail to match a compiled
        entry or fill a scalar from a name the plan never recorded. Every
        such shape refuses here, at build, with the reason -- the device
        never sees one ([G-08] of the defect reference), and a body's tail
        after its loop is refused rather than dropped on the device ([G-03]).
        """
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
        node_body: List[ast.stmt] = _function_body(tree)
        dispatches: List[ast.stmt] = [node_body[index] for index in _dispatch_indexes(node_body)]
        if len(dispatches) > 1:
            self._refuse_at(dispatches[1], raw_func,
                            f"'{name}' has {len(dispatches)} dispatch loops: a "
                            f"multi-pass body launches once per pass, and a graph node "
                            f"is one launch")
        self._vet_body_shape(kernel, name, dispatches, tree, params)
        self._vet_outer_scope(kernel, name, tree)

    def _vet_body_shape(self, kernel: PyKernel, name: str,
                        dispatches: List[ast.stmt], tree: ast.Module,
                        params: Set[str]) -> None:
        """Refuse a node kernel whose body carries statements outside its loop.

        The region above the first magic loop and the tail after the last one
        are HOST code in this package's model -- the host runs them, the
        device never does, and a graph node's plan has no host region of its
        own. A statement above the loop compiled as a hidden host-region
        parameter the node's argument mapping does not carry; a tail was
        silently dropped (G-03). A gid-style body (`domain=...`) has no
        magic loop: every statement is per-work-item code and none of this
        applies. `pass` and a docstring are inert either way.
        """
        raw_func: Callable = kernel.raw_func
        body: List[ast.stmt] = _function_body(tree)
        if dispatches:
            first: int = body.index(dispatches[0])
            last: int = body.index(dispatches[-1])
            for statement in body[:first]:
                if _is_inert_statement(statement):
                    continue
                self._refuse_at(statement, raw_func,
                                f"'{name}' carries code above its dispatch loop: "
                                f"a graph node is one launch, and the statements "
                                f"above a magic loop are host work the device "
                                f"never runs -- move the work into the loop body "
                                f"or run it before the graph call")
            for statement in body[last + 1:]:
                if _is_inert_statement(statement) or isinstance(statement, ast.Return):
                    continue
                self._refuse_at(statement, raw_func,
                                f"'{name}' carries code after its dispatch loop: "
                                f"a graph node's launch covers only the loop's own "
                                f"work items, so a tail would be dropped -- move "
                                f"the work into the loop body or run it after the "
                                f"graph call")

    def _vet_outer_scope(self, kernel: PyKernel, name: str,
                         tree: ast.Module) -> None:
        """Refuse a node kernel that reads or writes an outer scope.

        A `global`/`nonlocal` name travels as a writable pointer parameter
        the host fills and copies back; a free variable or module global the
        body reads becomes a read-only parameter. Either way the compiled
        signature carries parameters the node's argument mapping does not
        know -- and a write would mutate the caller's scope from a graph
        call whose order no token declares. The value a node kernel reads
        must be a kernel parameter (pass it on the call), spelled as a
        build-time constant inside the body.
        """
        raw_func: Callable = kernel.raw_func
        code: object = getattr(raw_func, "__code__", None)
        if code is None:
            return
        declared: Set[str] = _declared_scope_names(tree)
        if declared:
            self._refuse_at(tree.body[0], raw_func,
                            f"'{name}' declares {'/'.join(sorted(declared))} with "
                            f"global/nonlocal: a graph node cannot write an outer "
                            f"scope (the write would escape every edge the body "
                            f"declares). Make the name a kernel parameter")
        # A free variable (a closure cell) is an outer value the same way: the
        # name the body loads resolves outside the function, and the launch
        # would carry it as a hidden parameter.
        freevars: Tuple[str, ...] = tuple(getattr(code, "co_freevars", ()) or ())
        if freevars:
            self._refuse_at(tree.body[0], raw_func,
                            f"'{name}' reads {'/'.join(freevars)} from its enclosing "
                            f"scope: a graph node's parameters are the call's own "
                            f"arguments -- make it a kernel parameter")
        # A module global the body loads as a plain variable (`np`, `math` and
        # the index builtins resolve their own way, and a name the body assigns
        # is a local). The read-only parameter the translation adds is a hidden
        # parameter the node's mapping does not carry.
        bound: Set[str] = set(_parameter_names_of(raw_func)) | _body_bound_names(tree)
        globalns: Dict[str, object] = getattr(raw_func, "__globals__", {})
        for read_name in sorted(_body_loaded_names(tree)):
            if read_name in bound or read_name in declared or read_name in freevars:
                continue
            if read_name in _BUILTIN_NAMES or read_name in _INDEX_RESOLVED_NAMES:
                continue
            value: object = globalns.get(read_name, _UNRESOLVED)
            if value is _UNRESOLVED or isinstance(value, types.ModuleType):
                continue
            if callable(value) and not isinstance(value, type):
                # A helper function the body calls resolves through its own
                # module -- the translation inlines it, never a parameter.
                continue
            self._refuse_at(tree.body[0], raw_func,
                            f"'{name}' reads the module global '{read_name}': a graph "
                            f"node's parameters are the call's own arguments, and the "
                            f"translation would carry this name as a hidden parameter "
                            f"the plan does not know. Make it a kernel parameter, or "
                            f"a build-time constant inside the body")

    def _node_name(self, func_name: str) -> str:
        count: int = self._counts.get(func_name, 0) + 1
        self._counts[func_name] = count
        return func_name if count == 1 else f"{func_name}#{count}"

    def _refuse(self, node: ast.AST, message: str) -> NoReturn:
        raise NotImplementedError  # BodyBuilder's own; declared for `self.`

    def _refuse_at(self, node: ast.AST, func: Callable, message: str) -> NoReturn:
        raise NotImplementedError  # BodyBuilder's own; declared for `self.`


def _trace_call_name(call: ast.AST, func: Optional[FunctionType] = None) -> Optional[str]:
    """The spelling of a ``trace`` / ``trace_any`` call, or None for any other node.

    Recognized by what the callee names: an attribute whose name is a traversal
    builtin (``scene.trace(...)``, ``rt.trace_any(...)``) or a bare name that
    resolves to the builtin object in ``func``'s scope -- the registry's own
    rule, so a user's ``def trace`` stays an ordinary name.
    """
    if not isinstance(call, ast.Call):
        return None
    callee: ast.expr = call.func
    if isinstance(callee, ast.Attribute) and callee.attr in TRACE_BUILTINS:
        return callee.attr
    if isinstance(callee, ast.Name) and func is not None \
            and builtin_name_of(_lookup_name(func, callee.id)) in TRACE_BUILTINS:
        return callee.id
    return None


def _is_inert_statement(statement: ast.stmt) -> bool:
    """Whether a region statement does nothing a plan would miss.

    A `pass` and a docstring (a bare constant expression) run no work and
    bind no name, so they are allowed on either side of the dispatch loop.
    """
    if isinstance(statement, ast.Pass):
        return True
    if isinstance(statement, ast.Expr) and isinstance(statement.value,
                                                      ast.Constant) \
            and isinstance(statement.value.value, str):
        return True
    return False


def _body_bound_names(tree: ast.Module) -> Set[str]:
    """The names the body assigns (locals), a loop binds, or defines."""
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
    return names


def _body_loaded_names(tree: ast.Module) -> Set[str]:
    """The names the body loads as a plain variable."""
    return {node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}


# The index work-item queries and CUDA's index vectors resolve through the
# translator's own tables -- never outer values -- so the vet leaves them out
# of the module-global check (the same exclusion `_bind_outer_variables`
# applies, spelled as a name set here because the vet reads no translator).
_INDEX_RESOLVED_NAMES: Set[str] = {
    "get_global_id", "get_local_id", "get_group_id", "get_local_size",
    "get_global_size", "get_num_groups", "get_work_dim", "get_global_offset",
    "get_enqueued_local_size", "get_platform_id", "get_device_id",
    "get_dimension_id", "get_max_work_dimensions",
    "blockIdx", "threadIdx", "blockDim", "gridDim",
}


def _receiver_member_touches(kernel: PyKernel) -> "Set[str]":
    """The receiver members a method kernel's body REFERENCES (reads or writes).

    Any `self.<attr>` attribute value in the body, scanned conservatively
    over the kernel's own AST -- the same shape `param_io` applies to a
    parameter (every load touches; a store also touches). At plan-build time
    the warm-up record does not exist yet, so the touches are read off the
    body itself; the write-back round re-reads the packed struct attrs,
    which carry the same names once the kernel has compiled.
    """
    receiver: str = getattr(kernel, "_self_param", "") or ""
    if not receiver:
        return set()
    tree: ast.Module = parse_kernel_body(kernel.raw_func)
    touches: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id == receiver:
            touches.add(node.attr)
    return touches


def _receiver_member_writes(kernel: PyKernel) -> "Set[str]":
    """The receiver members a method kernel's body WRITES.

    Three store shapes: `self.x = v`, `self.x += v` (augmented), and
    `self.arr[i] = v` (a subscript store into a member array). The scan is a
    store-root walk over the kernel's own body -- the same conservative
    shape the graph audit's `param_io` applies to parameters. The write-back
    round and the audit's member flows both read it: a member written by a
    node is copied home to the instance after the launch, and every other
    node touching it must be ordered against the writer by a declared edge.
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
