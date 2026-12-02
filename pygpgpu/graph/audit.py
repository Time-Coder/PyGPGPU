# The dataflow audit: the safety net that makes declared-only dependencies sound.
#
# A graph's edges are exactly what the body declares -- CUDA orders nodes by
# edges, never by statement order, so a missing declaration is a silent race
# between two nodes that touch the same array. The audit closes that hole at
# build time: for every array a writer W shares with another node X (a reader,
# or a second writer), X must be transitively reachable from W through the
# declared edges. Missing -> refuse, naming both nodes and the array. EXTRA
# edges are always allowed (they only order work that could have run in
# parallel), so the audit's only failure mode is a refusal -- never a wrong
# graph.
#
# The per-parameter read/write facts come from a conservative walk over the
# kernel's python AST. A parameter is WRITTEN when it roots any store target
# (`a[i] = ...`, `s.member = ...`, `del a[i]`) or is handed to any call, and
# READ when it is loaded anywhere or handed to any call. Handing a parameter
# to a call counts as BOTH, because the callee may write through it -- the
# same escape rule the copy policy applies to a pointer that leaves the body.
# One refinement keeps the common idiom honest: a load that only feeds an
# attribute of the parameter itself (`out.shape[0]`) is host metadata, not a
# data read -- the copy policy reaches the same answer on the C side, where
# the extents arrive as host parameters rather than buffer loads. Conservative
# means the audit may refuse a graph two genuinely read-only sharers could
# have run in parallel; it never passes a graph that needed an order it did
# not declare.
from __future__ import annotations

import ast
from typing import Dict, List, Set, Tuple

from ..kernel import PyKernel
from ..kernel.translator.source_text import parse_kernel_body
from .plan import GraphPlan


def _root_names(target: ast.expr) -> Set[str]:
    """The names a store target roots at: the base of a chain, the parts of a tuple.

    The ctx flags cannot be trusted for this: a subscript target's base name
    carries Load context on current CPython (`out[i] = v` parses with
    `Name('out', ctx=Load())` under the Store-marked Subscript), so the write
    side is derived from the target expressions themselves.
    """
    names: Set[str] = set()
    pending: List[ast.expr] = [target]
    while pending:
        node: ast.expr = pending.pop()
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, (ast.Attribute, ast.Subscript, ast.Starred)):
            pending.append(node.value)
        elif isinstance(node, (ast.Tuple, ast.List)):
            pending.extend(node.elts)
    return names


def param_io(kernel: PyKernel) -> "Tuple[Set[str], Set[str]]":
    """The (read, written) parameter-name sets of one kernel, conservatively.

    Writes come from the store targets' roots (assignment, augmented
    assignment, deletion, loop bindings). Reads come from every load --
    including the Load-context base of a subscript target, which is why a
    writer of an array also counts as touching it -- EXCEPT a load that only
    feeds an attribute of the parameter itself (`out.shape[0]`): that is host
    metadata, not buffer data, the same answer the copy policy reaches on the
    C side where the extents arrive as host parameters. Every name handed to a
    call counts as WRITTEN as well (the callee may write through it -- the
    escape rule the copy policy applies), except a name handed over as pure
    metadata (`range(out.shape[0])` passes an extent, not the buffer).
    """
    tree: ast.Module = parse_kernel_body(kernel.raw_func)
    reads: Set[str] = set()
    writes: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                writes |= _root_names(target)
        elif isinstance(node, ast.AugAssign):
            roots: Set[str] = _root_names(node.target)
            writes |= roots
            reads |= roots
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                writes |= _root_names(target)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            writes |= _root_names(node.target)
        elif isinstance(node, ast.Call):
            # The escape rule: a name handed to a call may be written through.
            # A name passed as its own attribute's value (`range(out.shape[0])`)
            # hands over the extent, not the buffer, and is skipped.
            bases: Set[int] = {id(inner.value) for inner in ast.walk(node)
                               if isinstance(inner, ast.Attribute)
                               and isinstance(inner.value, ast.Name)}
            for inner in ast.walk(node):
                if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Load) \
                        and id(inner) not in bases:
                    writes.add(inner.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            reads.add(node.id)
    # Metadata trimming: a parameter whose every load is an attribute base
    # (`shape`, `dtype`, ...) is never read as data.
    attribute_base_ids: Set[int] = set()
    attribute_base_names: Set[str] = set()
    loads: Dict[str, List[ast.Name]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            attribute_base_ids.add(id(node.value))
            attribute_base_names.add(node.value.id)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loads.setdefault(node.id, []).append(node)
    metadata_only: Set[str] = {
        name for name, occurrences in loads.items()
        if name in attribute_base_names
        and all(id(occurrence) in attribute_base_ids for occurrence in occurrences)}
    reads -= metadata_only
    return reads, writes


def written_params_of(plan: GraphPlan) -> set:
    """The graph parameter indexes at least one node WRITES (the read-back set).

    The executor copies these arrays home after the launch; the audit's own
    facts are the source, so a parameter no node writes (or touches at all)
    never takes part in the copy-back round. A body CREATION is never in the
    set: its bytes live in the executor's own buffer between calls, and
    nothing travels home to the caller.
    """
    written: set = set()
    for node in plan.nodes:
        _reads: Set[str]
        writes: Set[str]
        _reads, writes = param_io(node.kernel)
        for kernel_param, graph_param in node.arg_params.items():
            if kernel_param in writes:
                written.add(graph_param)
    return written


def audit(plan: GraphPlan, array_flags: List[bool],
          param_names: List[str]) -> None:
    """Refuse a plan whose declared edges miss an ordering the arrays require.

    `array_flags[graph parameter index]` says whether the caller's value for
    that parameter is an array (a gnp/plain ndarray; scalars cannot alias and
    are skipped). The check runs per array: every node that WRITES it must
    reach every other node that touches it. A body CREATION is checked the
    same way under its own name -- it is a data flow between nodes exactly
    like a parameter's array, only one the caller never sees.
    """
    # The per-array node sets: a graph parameter is keyed by its INDEX, a
    # creation by its NAME (the two never collide -- a creation name is
    # refused at build if it shadows a parameter).
    writes_by_array: Dict[object, List[int]] = {}
    touches_by_array: Dict[object, List[int]] = {}
    io: List[Tuple[Set[str], Set[str]]] = [param_io(node.kernel)
                                           for node in plan.nodes]
    for index, node in enumerate(plan.nodes):
        reads: Set[str]
        writes: Set[str]
        reads, writes = io[index]
        for kernel_param, graph_param in node.arg_params.items():
            if not array_flags[graph_param]:
                continue
            if kernel_param in writes:
                writes_by_array.setdefault(graph_param, []).append(index)
            if kernel_param in reads:
                touches_by_array.setdefault(graph_param, []).append(index)
        for kernel_param, created_name in node.arg_created.items():
            if kernel_param in writes:
                writes_by_array.setdefault(created_name, []).append(index)
            if kernel_param in reads:
                touches_by_array.setdefault(created_name, []).append(index)

    for array in sorted(writes_by_array, key=str):
        array_name: str = (param_names[array] if isinstance(array, int)
                           else str(array))
        writer: int
        for writer in writes_by_array[array]:
            reachable: Set[int] = plan.descendants(writer)
            other: int
            for other in touches_by_array.get(array, []):
                if other == writer or other in reachable:
                    continue
                if writer in plan.descendants(other):
                    # Ordered the other way round: two writers (or a reader and
                    # a writer) that are sequenced in either direction cannot
                    # race, and an order is all the audit asks for.
                    continue
                writer_node = plan.nodes[writer]
                other_node = plan.nodes[other]
                if other < writer:
                    if other in writes_by_array[array]:
                        raise SyntaxError(
                            f"'{writer_node.name}' writes '{array_name}' and so does "
                            f"'{other_node.name}', with no declared order between "
                            f"them: wait '{other_node.name}'s token before "
                            f"'{writer_node.name}' launches, or reorder the body")
                    # Edges only point forward: an earlier reader of a later
                    # writer's array cannot be ordered behind it -- the body
                    # itself is in the wrong order.
                    raise SyntaxError(
                        f"'{other_node.name}' reads '{array_name}' that "
                        f"'{writer_node.name}' writes, and a dependence always "
                        f"points from an earlier launch to a later one: launch "
                        f"'{writer_node.name}' first")
                hint: str = (f"`{writer_node.token}.wait()` or a `with "
                             f"{writer_node.token}:` scope"
                             if writer_node.token
                             else "the writer's token (bind one: "
                                  f"`t = {writer_node.name}.launch(...)`) waits")
                raise SyntaxError(
                    f"'{writer_node.name}' writes '{array_name}' which "
                    f"'{other_node.name}' also touches, and the graph declares no "
                    f"dependence ordering them: before '{other_node.name}' "
                    f"launches, declare the dependence with {hint}")
