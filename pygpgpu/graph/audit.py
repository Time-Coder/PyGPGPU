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
from typing import Dict, List, Optional, Set, Tuple, Union

from ..kernel import PyKernel
from ..kernel.translator.source_text import parse_kernel_body
from .plan import GraphConditional, GraphNode, GraphPlan
from .vet import _receiver_member_touches, _receiver_member_writes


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


def _nodes_of(plan: GraphPlan) -> "List[GraphNode]":
    """The plan's nodes, conditionals flattened to (conditional, body_nodes) pairs.

    The consumers below need every KERNEL node there is -- a conditional's
    body nodes carry the same graph-parameter facts the outer ones do (they
    warm, bind and read back identically), and the CONDITIONAL itself
    carries the UNION of its bodies' IO for the outer reachability check.
    """
    flat: List[GraphNode] = []
    for node in plan.nodes:
        if isinstance(node, GraphConditional):
            for body in node.bodies:
                flat.extend(body)
        else:
            flat.append(node)
    return flat


def touched_members_of(plan: GraphPlan) -> "List[str]":
    """Every receiver-member NAME the plan's nodes carry an ARRAY for.

    The refresh round uploads each member's bytes ONCE per call, into the
    per-member buffer both the `_self_<attr>` parameters and the member
    ARGUMENTS bind; the write-back round reads the written ones home. The
    answer is every member any node references, in sorted order -- a member
    whose value on the instance is a scalar never enters (the struct pack
    carries it, not a buffer).
    """
    names: Set[str] = set()
    for node in _nodes_of(plan):
        names |= _member_touches_of(node)
    return sorted(names)


def written_params_of(plan: GraphPlan, skip: Optional[Set[int]] = None) -> set:
    """The graph parameter indexes at least one node WRITES (the read-back set).

    The executor copies these arrays home after the launch; the audit's own
    facts are the source, so a parameter no node writes (or touches at all)
    never takes part in the copy-back round. A body CREATION is never in the
    set: its bytes live in the executor's own buffer between calls, and
    nothing travels home to the caller. A CONDITIONAL body's writes count --
    the branch may run on any call, so its arrays come home regardless of
    whether it did.

    ``skip`` names graph parameters that are never written whatever a node's
    body says -- an ``rt.Scene``, which the conservative escape rule counts as
    written because a node hands it to ``trace``, and which no kernel can
    write: its arrays are the traversal's input and nothing reads them home.
    """
    written: set = set()
    skipped: Set[int] = skip if skip is not None else set()
    for node in _nodes_of(plan):
        _reads: Set[str]
        writes: Set[str]
        _reads, writes = param_io(node.kernel)
        for kernel_param, graph_param in node.arg_params.items():
            if kernel_param in writes and graph_param not in skipped:
                written.add(graph_param)
    return written


def written_members_of(plan: GraphPlan) -> "Set[str]":
    """The receiver members at least one node WRITES (the member write-back set).

    The executor copies these home to the instance after the launch -- the
    struct scalars through their packed holder, the array members through
    their per-member buffers. Members no node writes never take part in the
    round (their bytes are the caller's, untouched by the launch). A
    CONDITIONAL body's writes count: the branch may run on any call.
    """
    written: Set[str] = set()
    for node in _nodes_of(plan):
        written |= _member_writes_of(node)
    return written


def _member_touches_of(node: "Union[GraphNode, GraphConditional]") -> "Set[str]":
    """The receiver members one node's kernel TOUCHES (reads or writes).

    A method kernel carries each member it references: the scalar ones inside
    its packed struct, the ndarray ones as their own `_self_<attr>` pointer
    parameters. The refresh uploads all of them from the instance before the
    launch, so every one the kernel references is one it could read. The
    reference scan runs over the kernel's own body (`vet.
    _receiver_member_touches`) -- at plan-build time the warm-up record does
    not exist yet, and the body is the fact. A kernel's member-ARGUMENT
    facts (`self.table` feeding a pointer) touch their members the same way.
    A CONDITIONAL carries the union of its bodies' member facts, the same
    answer `_io_of_node` gives its parameter IO.
    """
    if isinstance(node, GraphConditional):
        touches: Set[str] = set()
        for body_node in (b for body in node.bodies for b in body):
            touches |= _member_touches_of(body_node)
        return touches
    member_touches: Set[str] = _receiver_member_touches(node.kernel)
    member_touches.update(node.arg_members.values())
    return member_touches


def _member_writes_of(node: "Union[GraphNode, GraphConditional]") -> "Set[str]":
    """The receiver members one node's kernel WRITES.

    A method kernel's body stores (`self.x = v`, `self.arr[i] = v`) are the
    scan in `vet._receiver_member_writes`; a member ARGUMENT handed to the
    kernel follows `param_io`'s escape rule over the kernel parameter that
    receives it. A CONDITIONAL carries the union of its bodies' writes.
    """
    if isinstance(node, GraphConditional):
        writes: Set[str] = set()
        for body_node in (b for body in node.bodies for b in body):
            writes |= _member_writes_of(body_node)
        return writes
    kernel_writes: Set[str]
    _reads: Set[str]
    _reads, kernel_writes = param_io(node.kernel)
    member_writes: Set[str] = _receiver_member_writes(node.kernel)
    for kernel_param, member in node.arg_members.items():
        if kernel_param in kernel_writes:
            member_writes.add(member)
    return member_writes


def _io_of_node(node: "Union[GraphNode, GraphConditional]") -> "Tuple[Set[str], Set[str]]":
    """One node's (reads, writes) over the GRAPH's parameters and creations.

    Retained for callers that want a conditional's IO as one union; the
    outer audit attributes each body node's IO to the conditional's slot
    instead (see `attribute` inside `audit`), which keeps the per-parameter
    mappings exact.
    """
    if isinstance(node, GraphConditional):
        reads: Set[str] = set()
        writes: Set[str] = set()
        for body_node in (body for body in node.bodies for body in body):
            body_reads: Set[str]
            body_writes: Set[str]
            body_reads, body_writes = param_io(body_node.kernel)
            reads |= body_reads
            writes |= body_writes
        return reads, writes
    return param_io(node.kernel)


def audit(plan: GraphPlan, array_flags: List[bool],
          param_names: List[str],
          array_members: Optional[Set[str]] = None) -> None:
    """Refuse a plan whose declared edges miss an ordering the arrays require.

    `array_flags[graph parameter index]` says whether the caller's value for
    that parameter is an array (a gnp/plain ndarray; scalars cannot alias and
    are skipped). The check runs per array: every node that WRITES it must
    reach every other node that touches it. A body CREATION is checked the
    same way under its own name -- it is a data flow between nodes exactly
    like a parameter's array, only one the caller never sees. A CONDITIONAL
    node carries the union of its bodies' IO (see `_io_of_node`), and each
    body is audited separately as its own plan -- two branches are mutually
    exclusive at runtime, so writes in different bodies never race.

    `array_members` names the receiver members whose value on the instance
    is an ndarray (the first call's fact). A member a node writes joins the
    audit as a data flow the same way: every other node touching it must be
    ordered against the writer by a declared edge. An ARRAY member flows
    device-side through the executor's per-member buffer, so an ordered
    pair answers the oracle's numbers. A SCALAR member lives inside each
    kernel's own packed struct -- the device has no channel carrying one
    kernel's write to another kernel's struct -- so a scalar member a node
    writes refuses any toucher whose kernel is not the writer's own.
    """
    # The per-array node sets: a graph parameter is keyed by its INDEX, a
    # creation by its NAME, a receiver member by its NAME prefixed with
    # "member:" (the three never collide -- a creation name that shadowed a
    # parameter is refused at build, and a member name is not a python
    # identifier of the body's scope).
    writes_by_array: Dict[object, List[int]] = {}
    touches_by_array: Dict[object, List[int]] = {}

    def attribute(node: GraphNode, index: int) -> None:
        """Attribute one node's IO to the plan slot `index` (a body node's lands on its conditional).

        The conditional joins the spine persistently -- everything before it
        is its ancestor, everything after it its descendant -- so recording
        each body node's touches against the CONDITIONAL's slot makes the
        outer reachability check sound: the branch boundary orders the
        arrays across it, whichever branch ran.
        """
        reads: Set[str]
        writes: Set[str]
        reads, writes = param_io(node.kernel)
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
        # The receiver's members: a method-kernel node touches every member
        # its kernel references (the refresh uploads all of them), and writes
        # the ones its body stores -- through the packed struct or through
        # an ndarray member's own parameter. A writer is also a toucher (a
        # store implies a touch, the same answer `param_io` reaches for an
        # array parameter's store-root base).
        if node.kernel is not None and getattr(node.kernel, "_is_method", False):
            touches: Set[str] = _member_touches_of(node)
            member_writes: Set[str] = _member_writes_of(node)
            for member in sorted(touches | member_writes):
                key: object = ("member", member)
                if member in member_writes:
                    writes_by_array.setdefault(key, []).append(index)
                    touches_by_array.setdefault(key, []).append(index)
                else:
                    touches_by_array.setdefault(key, []).append(index)

    for index, node in enumerate(plan.nodes):
        if isinstance(node, GraphConditional):
            for body_node in (b for body in node.bodies for b in body):
                attribute(body_node, index)
            continue
        attribute(node, index)

    for array in sorted(writes_by_array, key=str):
        if isinstance(array, tuple) and len(array) == 2 and array[0] == "member":
            # A receiver member's flow: the name is the message's own quoting
            # (`writes 'count'`), so the value is the bare member name.
            array_name: str = array[1]
        else:
            array_name = (param_names[array] if isinstance(array, int)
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

    _audit_member_flows(plan, array_members if array_members is not None else set())

    # Each conditional body is its own little plan: audited with the same
    # rules over body-local edges. Two branches are mutually exclusive at
    # runtime, so writes in different bodies never race and are never
    # checked against each other.
    for node in plan.nodes:
        if not isinstance(node, GraphConditional):
            continue
        for body in node.bodies:
            audit(GraphPlan(list(body), None), array_flags, param_names,
                  array_members)


def _audit_member_flows(plan: GraphPlan, array_members: Set[str]) -> None:
    """The member-specific audit rules the array walk cannot spell.

    Two checks over the member flows the attribute pass recorded, both
    run at build on every backend:

    1. A SCALAR member a node writes refuses any toucher whose kernel is
       not the writer's own. A scalar member travels inside each kernel's
       packed struct -- kernel A's write lands in A's struct buffer, and
       kernel B's node reads the copy B's struct was packed with (the
       instance's pre-call value), so the device would answer a number the
       python oracle does not. The same kernel's nodes share one struct
       buffer, so its own ordered pairs answer the oracle exactly.
    2. Two nodes writing one member through DIFFERENT kernels refuse as
       well, for the same reason: their writes land in different buffers,
       and neither carries the other's value -- the write-home order could
       be declared, but the values would not chain, and the answer would
       not be python's.

    An ARRAY member needs neither rule: the executor binds ONE buffer per
    member name, so every kernel touching it reads and writes the same
    device bytes and an ordered pair flows exactly like a body creation's.
    """
    # The flat node list: every kernel node, outer or in a conditional body
    # (a branch may run on any call, so its writes count).
    flat: List[GraphNode] = _nodes_of(plan)
    writers_by_member: Dict[str, List[GraphNode]] = {}
    touchers_by_member: Dict[str, List[GraphNode]] = {}
    for node in flat:
        member_writes: Set[str] = _member_writes_of(node)
        touches: Set[str] = _member_touches_of(node)
        for member in member_writes:
            writers_by_member.setdefault(member, []).append(node)
        for member in touches - member_writes:
            touchers_by_member.setdefault(member, []).append(node)
    for member, writer_nodes in sorted(writers_by_member.items()):
        if member in array_members:
            continue
        kernels: Set[int] = {id(node.kernel) for node in writer_nodes}
        if len(kernels) > 1:
            names: str = ", ".join(node.name for node in writer_nodes)
            raise SyntaxError(
                f"'{member}' is a scalar receiver member and {names} write it "
                f"through different kernels: a scalar member travels inside "
                f"each kernel's own packed struct, so one kernel's write "
                f"cannot reach another kernel's node -- carry the product in "
                f"an array member or a graph parameter, or have one kernel "
                f"do the writes")
        others: List[GraphNode] = [
            node for node in touchers_by_member.get(member, [])
            if id(node.kernel) not in kernels]
        if others:
            writer_node: GraphNode = writer_nodes[0]
            other_names: str = ", ".join(node.name for node in others)
            raise SyntaxError(
                f"'{writer_node.name}' writes the scalar receiver member "
                f"'{member}' which {other_names} read through other kernels: "
                f"a scalar member travels inside each kernel's own packed "
                f"struct, so the reader would see the instance's pre-call "
                f"value, not the write -- carry the product in an array "
                f"member or a graph parameter")
