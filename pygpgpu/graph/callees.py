# Which callee a graph body's call names, and what its bracket carries.
#
# A body call names a KERNEL (by bare name, or the receiver's own through
# `self.<kernel>` on a method graph) or -- since section 8.4 -- another
# GRAPH, which `_record_call` hands to the subgraph expander. This module
# owns the resolution half of that dispatch: peeling the `.launch` and
# bracket spellings, classifying every bracket entry, and refusing every
# spelling that names neither a kernel nor a graph.
#
# `GraphBodySelectorWarning` lives here because it is RAISED here (the
# oracle's own selector absorption warns with it too, so the class's
# public spelling follows the raise site, and `build` composes the
# mixin).
from __future__ import annotations

import ast
import warnings
from types import FunctionType
from typing import Dict, List, NoReturn, Optional, Tuple

from ..kernel import PyKernel
from ..kernel.device_builtins.rt import TRACE_BUILTINS
from .subgraph import SubgraphExpander
from .vet import _TRACE_IN_A_GRAPH_BODY, _lookup_name


class GraphBodySelectorWarning(Warning):
    """A body bracket named a device selector, which a graph node cannot honour.

    The device is the TOP-LEVEL call's decision (`pipeline['cuda'](...)`),
    the same rule a kernel's device-side launch applies to a body selector:
    the plan ignores it with this warning instead of refusing or honouring
    it, so the spelling a reader carries over from a host launch site keeps
    working.
    """


def _unwrap_slice(node: ast.expr) -> ast.expr:
    """The expression a subscript's slice names, unwrapping 3.7/3.8's `ast.Index`."""
    index_class: Optional[type] = getattr(ast, "Index", None)  # 3.7/3.8 only
    if index_class is not None and isinstance(node, index_class):
        value: object = getattr(node, "value", None)
        if isinstance(value, ast.expr):
            return value
    return node


def _dotted_name(target: ast.Attribute) -> str:
    """The dotted spelling one attribute chain carries (`module.kernel`)."""
    parts: List[str] = []
    node: ast.expr = target
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _tuple_of_ints(value: tuple) -> bool:
    """Whether a bracket is (int...) at one or two ranks -- the work-size spellings."""
    for item in value:
        if isinstance(item, int) and not isinstance(item, bool):
            continue
        if isinstance(item, tuple) and _tuple_of_ints(item):
            continue
        return False
    return True


class _CalleeResolveMixin:
    """The callee-resolution half of a graph body's call recording.

    The mixin pattern `KernelVetMixin` established: the class declares the
    builder state it reads as class-level annotations (ty resolves a
    mixin's `self` attributes only through declarations on the mixin
    itself), and `BodyBuilder` composes it for the real state. The refusal
    and kernel-resolution members (`_refuse`, `_kernel_of`,
    `_receiver_kernel_of`) are `KernelVetMixin`'s own declarations, which
    this mixin reaches through the composed class -- one spelling per
    member. The COMPOSITION ORDER is load-bearing: `BodyBuilder` composes
    `KernelVetMixin` BEFORE this mixin, so the real `_kernel_of` wins the
    MRO over the stubs this mixin declares for `ty`'s `self` walk.
    """

    _func: FunctionType
    _receiver_name: str
    _tokens: Dict[str, List[int]]
    _expander: SubgraphExpander

    def _kernel_of(self, name: str, node: ast.expr) -> PyKernel:
        raise NotImplementedError  # KernelVetMixin's own; declared for `self.`

    def _receiver_kernel_of(self, attribute: str, node: ast.expr) -> PyKernel:
        raise NotImplementedError  # KernelVetMixin's own; declared for `self.`

    def _refuse(self, node: ast.AST, message: str) -> NoReturn:
        raise NotImplementedError  # BodyBuilder's own; declared for `self.`

    def _resolve_callee(self, func: ast.expr) -> "Tuple[object, Optional[object], str]":
        """The callee a call names, its literal bracket (if any), and the name.

        The bracket classification is the one a kernel's device-side launch
        applies (`translator/nested_launch.py`): every bracket is peeled, a
        STRING entry is a device selector the plan ignores with a warning
        (the device is the top-level call's decision -- a body bracket
        cannot re-decide it), and anything else is a work size. A call with
        no work-size bracket is a legal node: its geometry is derived from
        its own magic loop's domain at the first call (section 8.3). Two
        work-size entries still refuse -- a kernel call carries one. The
        answer is a `PyKernel` for a kernel callee or a `GraphKernel` for a
        subgraph callee (section 8.4); `_record_call` dispatches on it.
        """
        work_sizes: Optional[object] = None
        target: ast.expr = func
        if isinstance(target, ast.Attribute):
            if target.attr != "launch":
                if target.attr in TRACE_BUILTINS:
                    # `scene.trace(...)` / `rt.trace(...)`: the method spelling
                    # of the traversal builtins, refused like the bare name is.
                    self._refuse(func, _TRACE_IN_A_GRAPH_BODY.format(
                        name=_dotted_name(target)))
                # The attribute spelling names its own cause: an attribute of
                # a KERNEL has no `.foo` to call (the existing message), and
                # an attribute of anything else (a module -- the route a
                # kernel_import wrapper reaches through) is not a @kernel
                # function object in the body's scope at all (the G-16 row's
                # "a graph body calls kernels by name" named neither).
                dotted: str = _dotted_name(target)
                base: object = target.value
                if isinstance(base, ast.Name) \
                        and isinstance(_lookup_name(self._func, base.id), PyKernel):
                    self._refuse(func,
                                 f"'.{target.attr}' is not a launch: a graph body "
                                 f"calls kernels, optionally bracketed and with "
                                 f"`.launch()`")
                self._refuse(func,
                             f"'{dotted}' is not a @kernel function in the "
                             f"graph's scope: a graph body calls kernels by bare "
                             f"name (a method graph's receiver reaches its own "
                             f"through `{self._receiver_name or 'self'}.<kernel>(...)`), "
                             f"and a kernel_import kernel cannot be a node")
            target = target.value
        if isinstance(target, ast.Subscript):
            # Every bracket the call carries, classified in ONE walk: the
            # string entries are selectors (warned and dropped), the work
            # entries are at most one. `_bracket_of` peels them all.
            work_sizes = self._bracket_of(target, func)
            target = target.value
            while isinstance(target, ast.Subscript):
                target = target.value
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
            # A module attribute (`module.kernel`, the spelling a
            # kernel_import wrapper reaches through) is not a @kernel
            # function object in the body's scope -- the refusal names
            # that, not a generic "call kernels by name" (the G-16 row).
            self._refuse(func,
                         f"'{_dotted_name(target)}' is not a @kernel function "
                         f"in the graph's scope: a graph body calls kernels by "
                         f"bare name (a method graph's receiver reaches its own "
                         f"through `{self._receiver_name or 'self'}.<kernel>(...)`), "
                         f"and a kernel_import kernel cannot be a node")
        if not isinstance(target, ast.Name):
            self._refuse(func, "a graph body calls kernels by name")
        name: str = target.id
        if name in self._tokens:
            self._refuse(func, f"'{name}' is a launch token, not a kernel")
        subgraph: object = self._expander.callee_of(name, func)
        if subgraph is not None:
            return subgraph, work_sizes, name
        kernel_of: object = self._kernel_of(name, func)
        return kernel_of, work_sizes, name

    def _bracket_of(self, subscript: ast.Subscript,
                    call: ast.expr) -> Optional[object]:
        """Every bracket the call carries, classified outermost-first.

        The device-side launch's own rule (`translator/nested_launch.py`):
        ALL brackets are collected -- `k["cuda"][(1, 4)](...)` subscripts
        twice -- and classified by entry, not by the first one's shape. A
        STRING entry is a device selector the plan ignores with a warning
        (the device is the TOP-LEVEL call's decision,
        `pipeline['cuda'](...)` is the spelling that selects); a work-size
        entry is a `(blocks, threads)` pair, CUDA's spelling every backend
        takes, of which a call carries AT MOST ONE -- a selector and a work
        size together is exactly one work size, not a refusal, the same
        classification the nested launch applies. A call with no work-size
        entry at all is a legal node whose geometry the warm-up derives
        (section 8.3).
        """
        entries: List[ast.expr] = []
        probe: ast.expr = subscript
        while isinstance(probe, ast.Subscript):
            entries.append(probe.slice)
            probe = probe.value
        # Peel a `.launch` attribute sitting between the brackets and the
        # callee (`k[(1, 4)].launch(...)`) -- it was already handled above,
        # and its position relative to the brackets is irrelevant here.
        selectors: List[str] = []
        work_pairs: List[Tuple[ast.expr, object]] = []
        for entry in entries:
            try:
                value: object = ast.literal_eval(_unwrap_slice(entry))
            except (ValueError, TypeError, SyntaxError):
                self._refuse(entry,
                             "the work-size bracket must be a literal: a "
                             "(blocks, threads) pair")
            if isinstance(value, str):
                selectors.append(value)
                continue
            work_pairs.append((entry, value))
        if selectors:
            warnings.warn(
                f"a body bracket of a graph node names the selector "
                f"{', '.join(repr(selector) for selector in selectors)}, which "
                f"has no effect there: the device is the top-level call's "
                f"decision (`{self._func.__name__}[{selectors[0]!r}](...)` is "
                f"the spelling that selects) -- the node's work size, if this "
                f"call meant one, is the OTHER bracket",
                GraphBodySelectorWarning, stacklevel=1)
        if len(work_pairs) > 1:
            self._refuse(call,
                         "a kernel call carries one work-size bracket")
        if not work_pairs:
            return None
        entry: ast.expr = work_pairs[0][0]
        value_of: object = work_pairs[0][1]
        if not isinstance(value_of, int) and not (
                isinstance(value_of, tuple) and _tuple_of_ints(value_of)):
            self._refuse(entry,
                         "the bracket names a work size: a (blocks, threads) "
                         "pair")
        if isinstance(value_of, int) or (
                isinstance(value_of, tuple) and len(value_of) == 1):
            # A bare item count is not a work size: `k[(1, n)]` (one block of
            # n threads) and `None` (the automatic size) are different
            # launches, and a bare count does not say which the caller means
            # -- the work-size contract's own refusal, with both named.
            self._refuse(entry,
                         "a work-size bracket states a CUDA launch: `[(blocks, "
                         "threads)]`, or no bracket at all for the automatic "
                         "size -- a bare count does not say which launch the "
                         "caller means")
        return value_of
