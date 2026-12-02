# The shared device-side shapes of the CUDA graph executor: one graph-owned
# buffer, one node's per-call binding, and the bracket-to-grid derivation.
#
# Both halves of the executor import from here -- `graph_exec.py` (the
# lifecycle and the per-call rounds) and `graph_conditional.py` (the runtime
# `if` mixin, which composes into the executor class and so cannot import it)
# -- which is what keeps the two halves free of an import cycle.
from __future__ import annotations

from typing import List, Optional, Tuple

from ..driver.cuinfo_sig_graph import CUDA_KERNEL_NODE_PARAMS
from .context import Context


class GraphBuffer:
    """A device buffer owned by a graph for its whole lifetime.

    Not a pool buffer: `context.get_buffer` hands out blocks a launch releases
    on completion, and a graph's baked pointers must survive between calls.
    The backing `Buffer` is created directly and never returned to the pool.
    The buffer's `_host_ptr` is re-bound per call (`set_data` does it for the
    upload; `bind_data` for a read-only argument), which is what points the
    device-to-host copy of the read-back round at the right array.
    """

    def __init__(self, context: Context, nbytes: int) -> None:
        self.buffer: object = context.create_buffer(nbytes)
        self.nbytes: int = nbytes


class _NodeBinding:
    """One node's per-call binding state: the slots the parameters point at.

    `kernel_params` is rebuilt per call (the driver copies the array's
    contents at update time); `scalar_slots` and `array_slots` are the stable
    storage the pointers name -- the ctypes objects live as long as this
    binding does, which is as long as the graph does.
    """

    def __init__(self) -> None:
        self.scalar_order: List[Tuple[str, object, Optional[object]]] = []
        self.array_order: List[Tuple[str, GraphBuffer]] = []
        # The PERSISTENT c_void_p objects whose addresses the parameter array
        # holds: a `cast(pointer(c_void_p(...)), c_void_p)` built inline dies
        # at the end of the expression, leaving every pointer in the array
        # dangling -- the illegal-address launch this class existed to avoid.
        # The device pointer of each array slot and each scalar slot lives on
        # this list for the graph's lifetime.
        self.pointers: List[object] = []
        self.params: CUDA_KERNEL_NODE_PARAMS = CUDA_KERNEL_NODE_PARAMS()
        self.params.extra = None
        self.params.sharedMemBytes = 0
        # The pointer array the LAST SetParams (or Add) baked must stay alive:
        # the driver reads it during the update call only, but ctypes would
        # free an unreferenced array the moment the call returns, and the NEXT
        # call's rebuild would be too late if this binding's params struct is
        # the one the graph's baked state points through.
        self.param_array: Optional[object] = None


def _dispatch_of(work_sizes: Optional[object], kernel: object) -> Tuple[Tuple[int, int, int],
                                                                        Tuple[int, int, int]]:
    """The (grid, block) triple a node's bracket names, CUDA's pair spelling.

    The graph freezes the launch geometry, so a node's bracket is REQUIRED --
    the automatic-size machinery reads argument shapes per call, and a shape
    that changed between calls would either refuse or silently launch the old
    grid. The graph path demands the bracket be spelled in the body.
    """
    if work_sizes is None:
        raise ValueError(
            f"the graph node launching '{kernel.raw_func.__name__}' carries no "
            f"work-size bracket: a graph freezes the launch geometry, so every "
            f"kernel call inside a @graph body spells one "
            f"(`kernel[(blocks, threads)](...)`) or "
            f"`kernel[total](...)` for a bare item count")
    sizes: object = work_sizes
    if isinstance(sizes, int) or (isinstance(sizes, tuple) and len(sizes) == 1):
        # A bare item count: one thread per item, matching the plain path's
        # spelling (blocks = total, threads = 1).
        total: int = int(sizes[0]) if isinstance(sizes, tuple) else int(sizes)
        return (total, 1, 1), (1, 1, 1)
    if not isinstance(sizes, tuple):
        raise ValueError(f"the bracket {sizes!r} is not a work size")
    if len(sizes) == 2 and all(isinstance(part, int) for part in sizes):
        blocks: int = int(sizes[0])
        threads: int = int(sizes[1])
        return (blocks, 1, 1), (threads, 1, 1)
    raise ValueError(
        f"the bracket {sizes!r} is not a graph launch shape: a graph node takes "
        f"`[total]` or `[(blocks, threads)]`")
