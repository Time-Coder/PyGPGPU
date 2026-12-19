# The plan a @graph body builds: the nodes, the declared edges, the reduction.
#
# A plan is STATIC per graph function: it records which kernel each node
# launches, which graph parameter feeds each kernel argument, and which edges
# the body declared (spine self-waits and `with` scopes). Nothing in it depends
# on argument dtypes or shapes -- those belong to the per-signature graph-exec
# cache the driver binding builds, not to the body's structure.
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from ..kernel import PyKernel


class GraphNode:
    """One kernel launch recorded from a `@graph` body.

    `arg_params` maps the kernel's own parameter names to the indexes of the
    graph parameters that feed them -- only the parameters the call site
    passes explicitly; a scalar default the body omits is absent (and an ARRAY
    default the body omits is refused at build, because its ordering cannot be
    declared). `parents` is the declared edge set, as node indexes.
    """

    def __init__(self, name: str, kernel: PyKernel, work_sizes: Optional[object],
                 arg_params: Dict[str, int], parents: Set[int],
                 token: Optional[str] = None) -> None:
        self.name: str = name
        self.kernel: PyKernel = kernel
        self.work_sizes: Optional[object] = work_sizes
        self.arg_params: Dict[str, int] = arg_params
        self.parents: Set[int] = set(parents)
        # The body name the launch's token was bound to (None for a bare call,
        # whose self-wait is the spine): the audit's refusals name it, so a
        # missing edge comes with the spelling that declares it.
        self.token: Optional[str] = token
        # A kernel parameter whose call-site argument is a BUILD-TIME scalar
        # (a literal or a module constant, `_literal_object`'s answer): the
        # value is SNAPSHOTTED into the plan at build, the same fact a literal
        # work-size bracket is. A parameter here is NOT in `arg_params` -- it
        # reads no graph parameter -- and the executors fill its slot from
        # this table instead of the call's values. An outer-scope ARRAY is
        # refused at build (its ordering cannot be declared; it is a hidden
        # data flow).
        self.arg_consts: Dict[str, object] = {}
        # The PROVENANCE of those build-time scalars (G-10): kernel parameter
        # -> the argument's own expression, for every one that is NOT a bare
        # literal. A literal stays frozen (python would too -- a literal cannot
        # change); a module constant or arithmetic over one is RE-READ per call
        # (`plan.const_folder` re-folds the expression against the defining
        # module's current globals), which is what makes the device agree with
        # the python oracle on a changed constant. Empty for every literal-only
        # call site, which is the common shape.
        self.const_exprs: Dict[str, object] = {}
        # A kernel parameter whose call-site argument is a BODY CREATION
        # (`tmp = np.zeros(4, ...)`, by name): the executor binds its own
        # graph-lifetime buffer, the oracle a fresh numpy array per call.
        # The audit treats these exactly like `arg_params`' flows.
        self.arg_created: Dict[str, str] = {}
        # A kernel parameter whose call-site argument is a RECEIVER MEMBER
        # (a method graph's `self.<attr>`, by member name): the executor
        # reads the value fresh from the call's instance per launch -- the
        # NAME is the plan's frozen fact, the VALUE is per call. A scalar
        # member only (an ndarray member refuses at executor build: an
        # array argument is a data flow the graph's edges must declare).
        self.arg_members: Dict[str, str] = {}
        # The warm-up's own argument values, by kernel parameter name: a
        # body creation's domain extent reads the fresh array the warm-up
        # built (its shape IS the plan's frozen shape). Set by the device
        # path's warm-up; empty until then.
        self._warm_values: Dict[str, object] = {}
        # The compiled entry's coverage facts: the launch dimensions, the
        # parameter-name table and the receiver-member extent names. The
        # per-call invoke re-runs the coverage check with them -- a counted
        # domain reads the call's own n, and only the VALUE decides the
        # comparison. None until the warm-up resolved them (then the check
        # is the gid-style no-op).
        self._coverage_dims: Optional[object] = None
        self._coverage_param_names: Dict[int, str] = {}
        self._coverage_member_names: List[str] = []
        # Whether the body's call spelled its work-size bracket (None means
        # the geometry is DERIVED per warm-up, section 8.3). The plan is one
        # object shared by every executor, so a derived bracket cannot live
        # on the node alone: a second call of a different shape re-warms with
        # ITS signature, and the derivation must answer THAT shape's
        # geometry -- which is why the resolution RESETS `work_sizes` to None
        # before deriving, instead of skipping on a leftover from the first
        # call. A stated bracket never re-derives.
        self.bracket_stated: bool = work_sizes is not None
        # Which traversal a node taking an ``rt.Scene`` runs, and why it is not
        # OptiX on CUDA: set by the device path's warm-up ("linear" on CUDA,
        # "hiprt" on HIP); empty for a node that takes no scene.
        self.rt_path: str = ""
        self.optix_reason: str = ""

    def __repr__(self) -> str:
        return (f"GraphNode({self.name!r}, parents={sorted(self.parents)}, "
                f"args={self.arg_params}, consts={self.arg_consts}, "
                f"created={self.arg_created}, members={self.arg_members})")


class CreatedBuffer:
    """A body-created intermediate: `tmp = np.zeros(4, dtype=np.float32)`.

    The shape is a build-time literal (or arithmetic over them) and the
    dtype a numpy spelling -- the SIZE is a fact of the plan, frozen the way
    a work-size bracket is. On the device the executor allocates ONE
    graph-lifetime buffer for it (`GraphBuffer`, the same owner the graph's
    array parameters get); on the python path the oracle creates a fresh
    numpy array per call. The nodes read and write it as an ordinary array
    argument -- the audit treats it exactly like a graph parameter, because
    it IS a data flow between nodes, only one the caller never sees.
    """

    def __init__(self, name: str, shape: Tuple[int, ...], dtype: np.dtype) -> None:
        self.name: str = name
        self.shape: Tuple[int, ...] = shape
        self.dtype: np.dtype = dtype
        self.nbytes: int = int(np.prod(shape, dtype=np.int64) or 1) * dtype.itemsize

    def __repr__(self) -> str:
        return (f"CreatedBuffer({self.name!r}, shape={self.shape}, "
                f"dtype={self.dtype})")


class GraphConditional:
    """A runtime `if` in a `@graph` body: one condition, one or two bodies.

    Spelled `if flag:` over a graph parameter. The condition VALUE is set on
    the device by a generated kernel upstream of the node (`cudaGraphSetConditional`
    -- the handle travels to that kernel as an argument), so the branch the
    launches take is decided per call, on the device, with no host round
    trip. `bodies` carries the taken branch and (when the body spelled an
    `else`) the else branch, each as a node list whose parents and tokens
    are BODY-LOCAL: the body is its own little plan, audited and launched
    as one. The node joins the spine persistently -- every node recorded
    after the statement inherits an edge from it, the same reach a bare
    call's self-wait gives -- so the branch boundary orders the arrays
    across it, and the caller's arrays are written by whichever branch ran.
    """

    def __init__(self, name: str, condition_param: str,
                 bodies: "List[List[GraphNode]]", parents: Set[int]) -> None:
        self.name: str = name
        self.condition_param: str = condition_param
        self.bodies: List[List[GraphNode]] = bodies
        self.parents: Set[int] = set(parents)
        # The statement that spelled the condition names this node in the
        # audit's refusals, the way a launch token does.
        self.token: Optional[str] = None

    def __repr__(self) -> str:
        return (f"GraphConditional({self.name!r}, on={self.condition_param!r}, "
                f"bodies={len(self.bodies)}, parents={sorted(self.parents)})")


class _Recording:
    """One walk context: the outer plan, or one conditional body's.

    Nodes, the persistent set, the `with` scopes and the launch tokens are
    per context: a body's edges are BODY-LOCAL node indexes (the body is its
    own little plan, audited and launched as one), and a token bound inside
    a branch is forgotten when the branch ends -- the branch may never run,
    so a wait outside it would block forever.
    """

    def __init__(self) -> None:
        self.nodes: List[object] = []
        self.persistent: Set[int] = set()
        self.scopes: List[Set[int]] = []
        # name -> the node indexes the token covers: ONE index for a kernel
        # launch, the whole BLOCK for a subgraph call (`fa.wait()` and
        # `with fa:` connect every node of the block to what follows --
        # section 8.4). A token bound inside a branch is forgotten when the
        # branch ends, as before.
        self.tokens: Dict[str, List[int]] = {}


class GraphPlan:
    """The node list and edge set of one `@graph` body, in creation order.

    The order is a topological order by construction: an edge only ever points
    from an earlier-recorded node to a later one (a token exists only after its
    node), so no cycle check is needed -- the spelling cannot build a cycle.
    """

    def __init__(self, nodes: List[GraphNode],
                 returned_params: Optional[List[str]] = None) -> None:
        self.nodes: List[GraphNode] = nodes
        # The graph parameters a body `return` statement named, in the
        # statement's own order (`return out` carries one, `return a, b`
        # carries two). The caller's answer rebuilds the tuple spelling from
        # these names; an array graph parameter IS the caller's own object,
        # so the return hands back what the launches wrote -- python's
        # identity semantics, with nothing copied. A bare `return` carries
        # the empty list and answers None.
        self.returned_params: List[str] = list(returned_params or [])
        # Whether the winning `return` spelled a tuple (`return a, b`), which
        # decides the shape of the call's answer exactly as it decides a
        # python function's.
        self.return_is_tuple: bool = False
        # The build-time folder the plan's constants were folded with (G-10):
        # the per-call re-read re-folds a constant argument's own expression
        # against the defining module's CURRENT globals, so a changed module
        # constant answers the changed value on the device exactly as the
        # python oracle does. A literal argument stays frozen -- this folder
        # is never asked for one.
        self.const_folder: object = None
        # The buffers the body creates (`tmp = np.zeros(4, ...)`), in
        # creation order. A node argument may name one instead of a graph
        # parameter: the executor binds its own graph-lifetime buffer, the
        # oracle a fresh numpy array per call.
        self.created: List[CreatedBuffer] = []
        # `np.full`'s fill value per creation name (0 for the other
        # spellings, whose constructors' own initial value is zero -- the
        # oracle's `np.zeros` answer must not depend on it, the device's
        # buffer is zero-initialised by the driver, and a `full` buffer's
        # device contents are the FIRST writer's business: no node may
        # assume the fill is there).
        self.creation_fill: Dict[str, object] = {}
        # The per-node constant folders (G-10): a spliced subgraph node's own
        # constant expressions were spelled in the CALLEE's scope, while the
        # call-site constants the parent passed were spelled in the PARENT'S
        # -- the per-call re-read folds each through the folder of the scope
        # its expression came from, falling back to `const_folder` for a
        # node the parent spelled itself. Keyed by node name (unique per
        # plan, prefix-deduplicated at the splice).
        self.const_folders: Dict[str, object] = {}

    def children(self) -> List[Set[int]]:
        """The edge set inverted: the direct descendants of each node."""
        children: List[Set[int]] = [set() for _ in self.nodes]
        for index, node in enumerate(self.nodes):
            for parent in node.parents:
                children[parent].add(index)
        return children

    def descendants(self, source: int) -> Set[int]:
        """Every node `source` transitively reaches through declared edges."""
        seen: Set[int] = set()
        pending: List[int] = list(self.children()[source])
        while pending:
            index: int = pending.pop()
            if index in seen:
                continue
            seen.add(index)
            pending.extend(self.children()[index])
        return seen

    def reduce(self) -> None:
        """Drop the edges a longer path already implies (transitive reduction).

        A direct edge (p -> v) is redundant when v is reachable from p through
        v's OTHER parents: the path forces v to start no earlier than the
        direct edge does, so removing it cannot start any node sooner. The
        audit's reachability checks run on the same reachability either way --
        reduction only shrinks the edge set the driver layer materializes.
        """
        for index, node in enumerate(self.nodes):
            redundant: Set[int] = set()
            for parent in node.parents:
                others: Set[int] = node.parents - {parent}
                # (p -> v) is implied by a longer path iff p reaches another
                # parent q of v: p => q => v. The check direction matters --
                # `parent in descendants(other)` would test the reverse reach.
                if any(other in self.descendants(parent) for other in others):
                    redundant.add(parent)
            node.parents -= redundant
