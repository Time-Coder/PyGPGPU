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
        # A kernel parameter whose call-site argument is a BODY CREATION
        # (`tmp = np.zeros(4, ...)`, by name): the executor binds its own
        # graph-lifetime buffer, the oracle a fresh numpy array per call.
        # The audit treats these exactly like `arg_params`' flows.
        self.arg_created: Dict[str, str] = {}

    def __repr__(self) -> str:
        return (f"GraphNode({self.name!r}, parents={sorted(self.parents)}, "
                f"args={self.arg_params}, consts={self.arg_consts}, "
                f"created={self.arg_created})")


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
