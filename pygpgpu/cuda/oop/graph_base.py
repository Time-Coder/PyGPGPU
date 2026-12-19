# The shared device-side shapes of the CUDA graph executor: one graph-owned
# buffer, one node's per-call binding, the receiver state a method-kernel
# node packs its instance through, and the bracket-to-grid derivation.
#
# Both halves of the executor import from here -- `graph_exec.py` (the
# lifecycle and the per-call rounds) and `graph_conditional.py` (the runtime
# `if` mixin, which composes into the executor class and so cannot import
# it) -- which is what keeps the two halves free of an import cycle.
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Set, Tuple

from inspect import signature

import numpy as np

from ..driver import CUDA, CUdeviceptr
from ..driver.cuinfo_sig_graph import CUDA_KERNEL_NODE_PARAMS
from .context import Context


def _pad_struct() -> object:
    """A one-byte ctypes struct, for a method kernel with no scalar members.

    A body that reads only ndarray members carries no struct in its device
    signature; the state still allocates a one-byte buffer (the driver
    refuses a zero-size allocation), whose contents nothing reads.
    """
    import ctypes

    class _Pad(ctypes.Structure):
        _fields_ = [("_pad", ctypes.c_uint8)]

    return _Pad


class _BufferShim:
    """One graph-owned buffer, whatever shape the context answers.

    The CUDA and HIP contexts answer a `GraphBuffer` whose `.buffer` is the
    device buffer; the OpenCL one answers the device buffer itself. The
    bindings and the launch round only ever touch `.buffer.id` and
    `.buffer.set_data`, so the shim gives the OpenCL shape the same face.
    """

    def __init__(self, buffer: object) -> None:
        self.buffer: object = buffer


def _make_member_buffer_of(member_buffers: "Dict[str, GraphBuffer]",
                           context: object) -> Callable:
    """The per-member buffer route a graph executor's receiver states share.

    A receiver member's ndarray travels in ONE graph-lifetime buffer keyed
    by the member NAME (`table`), whichever kernel's node carries it -- a
    member argument's pointer and a `_self_<attr>` parameter both bind the
    same buffer, which is what makes a member flow device-side across
    kernels and gives the write-back round one place to read. The dict is
    the executor's own state (`_member_buffers`); the callable answers the
    buffer, sizing it from the first call's array when it is new.
    """
    table: Dict[str, GraphBuffer] = member_buffers

    def member_buffer_of(member: str, array: object = None) -> GraphBuffer:
        buffer: Optional[GraphBuffer] = table.get(member)
        if buffer is not None:
            return buffer
        if array is None:
            raise RuntimeError(
                f"the member '{member}' has no buffer yet: the first call's "
                f"array is what sizes it")
        nbytes: int = int(np.prod(array.shape, dtype=np.int64) or 1) \
            * array.dtype.itemsize
        buffer = GraphBuffer(context, nbytes)
        table[member] = buffer
        return buffer

    return member_buffer_of


class ReceiverState:
    """One method-KERNEL's receiver facts: struct, members, buffers.

    The compiled kernel leads its device signature with the receiver struct
    pointer (the kernel's own first parameter, `self`/`cls`) when the body
    has scalar members, and trails the caller's params with one parameter
    per ndarray member (`_self_<attr>`).
    Every node launching that kernel binds the SAME graph-owned buffers, so
    the state is keyed per kernel and the per-call launch refreshes their
    contents from the instance once. The struct buffer is the state's own;
    an ndarray member's buffer comes from the executor's per-MEMBER table
    (`member_buffer_of`) -- one buffer per member NAME, shared by every
    kernel that touches the member, which is what makes a member flow
    device-side across kernels and gives the write-back one place to read.
    """

    def __init__(self, struct_class: object, struct_attrs: List[str],
                 instance: object, context: object,
                 self_param: str,
                 member_buffer_of: Optional[Callable] = None) -> None:
        import ctypes
        self._context: object = context
        self.self_param: str = self_param
        self.struct_class: object = struct_class
        self.struct_attrs: List[str] = list(struct_attrs)
        # The instance the members pack from (and copy home to): kept so the
        # write-back's host half reads and writes the caller's object.
        self._instance: object = instance
        # The per-call holder, packed from the instance; its bytes are what
        # the upload copies.
        self.holder: object = struct_class()
        self.struct_buffer: object = self._make_buffer(
            max(ctypes.sizeof(struct_class), 1))
        # The executor's per-member table (member NAME -> GraphBuffer), or
        # None: `member_buffer_of` routes an ndarray member's buffer there.
        self._member_buffer_of: Optional[Callable] = member_buffer_of
        # The `_self_<attr>` device parameters this state's kernel declares,
        # by member NAME (`size_member` records them).
        self._member_names: Set[str] = set()
        self.pack(instance)

    def _make_buffer(self, nbytes: int) -> object:
        """One graph-owned buffer, created through the context's own call.

        The CUDA and HIP contexts take `create_buffer(nbytes)` and answer the
        device `Buffer`; the OpenCL one spells `(data, size, flags)` -- a
        positional int would land in `data` (host data) and its `flags=None`
        crashes the flag arithmetic, so the branch tests for a `data`
        parameter and calls `(None, nbytes, 0)`, the graph's own creation
        spelling. The `_BufferShim` gives whichever shape lacks a `.buffer`
        the face the bindings read.
        """
        creator = getattr(self._context, "create_buffer")
        if "data" in str(signature(creator).parameters.keys()):
            # OpenCL's spelling: (data, size, flags). An int in `data` binds
            # as host data and `flags=None` crashes the flag arithmetic, so
            # the graph's own creation spelling (None, nbytes, 0) is used.
            answer: object = creator(None, nbytes, 0)
        else:
            answer = creator(nbytes)
        if hasattr(answer, "buffer"):
            return answer
        return _BufferShim(answer)

    def pack(self, instance: object) -> object:
        """Fill the holder from the instance; answer the holder.

        The assignment is the same direct member store the plain path's
        launch prep does; a complex member would need its conversion, which
        a graph node's receiver does not carry in this round.
        """
        for name in self.struct_attrs:
            setattr(self.holder, name, getattr(instance, name))
        return self.holder

    def member_buffer(self, arg_name: str) -> object:
        """The graph-owned buffer one member array's device parameter binds.

        The executor's per-member table owns it, keyed by the member NAME
        the device parameter carries (`_self_table` -> `table`): one buffer
        per member, shared by every kernel that touches it.
        """
        member: str = arg_name[len(f"_{self.self_param}_"):]
        if self._member_buffer_of is None:
            raise RuntimeError(
                f"the member '{member}' has no buffer table: the executor's "
                f"per-member table is what a receiver state's member buffers "
                f"come from")
        return self._member_buffer_of(member)

    def member_names(self) -> List[str]:
        """The member NAMES the `_self_<attr>` parameters carry, in sorted order."""
        return sorted(self._member_names)

    def size_member(self, arg_name: str, array: object) -> None:
        """Record one member array's device parameter and size its buffer."""
        member: str = arg_name[len(f"_{self.self_param}_"):]
        self._member_names.add(member)
        if self._member_buffer_of is None:
            return
        self._member_buffer_of(member, array)

    def as_bytes(self) -> bytes:
        """The holder's bytes, the upload's source."""
        return bytes(self.holder)

    def holder_view(self) -> object:
        """A writable uint8 view over the holder's own memory.

        The write-back's device-to-host copy lands here (the same bytes the
        pack uploaded), so the holder then carries the device's final member
        values for the host copy onto the instance.
        """
        import ctypes
        size: int = ctypes.sizeof(self.struct_class)
        backing = (ctypes.c_ubyte * size).from_buffer(self.holder)
        return np.frombuffer(backing, dtype=np.uint8)

    def copy_written_members_home(self, members: "List[str]",
                                  instance: object) -> None:
        """Copy the holder's written members onto the instance.

        The host half of the write-back round, run after the device-to-host
        copy has landed in the holder's own memory: each written scalar
        member is the direct attribute store the plain path's write-back
        makes, and a complex member unwraps through the same helper the
        plain path's binding uses (`_member_home_value`). `instance` is the
        CALL's own receiver -- the state's first-call instance sizes the
        buffers only, so the values land where the caller reads them.
        """
        from ...kernel.objects.binding import _member_home_value
        for member in members:
            value: object = getattr(self.holder, member)
            setattr(instance, member, _member_home_value(value))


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

    def initialize(self, data: np.ndarray) -> None:
        """Write one host array into the buffer, once, synchronously (G-17).

        A creation's buffer is a long-lived allocation no launch ever uploads: the
        oracle reads `np.zeros` (and `np.full`'s fill) every call, so the buffer's ONE
        write at instantiation has to say the same thing, or the device reads whatever
        pages the allocation landed on. The synchronous copy is safe here -- the
        instantiation runs before any launch of this graph, with the context current.
        """
        host_ptr, contiguous = self.buffer._host_pointer_of(data)
        CUDA.cuMemcpyHtoD_v2(CUdeviceptr(self.buffer.id.value), host_ptr, self.nbytes)


class _NodeBinding:
    """One node's per-call binding state: the slots the parameters point at.

    `kernel_params` is rebuilt per call (the driver copies the array's
    contents at update time); `scalar_slots` and `array_slots` are the stable
    storage the pointers name -- the ctypes objects live as long as this
    binding does, which is as long as the graph does.
    """

    def __init__(self) -> None:
        self.scalar_order: List[Tuple[str, object, Optional[object]]] = []
        # `(name, buffer)` per non-scalar pointer parameter; a scene-derived
        # pointer is listed with None (its bytes are uploaded per call).
        self.array_order: List[Tuple[str, Optional[GraphBuffer]]] = []
        # The pointer holder one array parameter's slot owns, by kernel
        # parameter name: `pointers` follows the DEVICE parameter order
        # (`args.items()`), which is not "scalars first, arrays after" --
        # a per-call re-point of an array slot (a gnp argument binds the
        # array's own buffer) needs the holder by NAME, not by offset.
        self.array_pointers: Dict[str, object] = {}
        # The pointer parameters derived from a node SCENE parameter, as
        # (device name, kernel scene parameter, graph parameter index): their
        # bytes are re-flattened and uploaded every call.
        self.scene_order: List[Tuple[str, str, int]] = []
        self.scene_names: Set[str] = set()
        # A method-kernel node's receiver facts (None for a plain kernel
        # node): the state the per-call launch packs the instance's members
        # through, and the member parameters the launch uploads.
        self.receiver_state: Optional[ReceiverState] = None
        self.member_order: List[Tuple[str, str]] = []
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

    The graph freezes the launch geometry, so a node's bracket is RESOLVED
    before this runs: a call that spelled one is taken verbatim, and a
    bracket-less call was derived from its own magic loop's domain at the
    warm-up (section 8.3) -- `None` reaching here means the resolution never
    ran, so the refusal is the safety net that names it, never the normal
    path's answer.
    """
    if work_sizes is None:
        raise ValueError(
            f"the graph node launching '{kernel.raw_func.__name__}' carries no "
            f"work-size bracket and its geometry was never derived: the warm-up "
            f"that precedes the instantiation freezes every bracket-less node's "
            f"shape, so this is a wiring error, not a caller's -- a call in a "
            f"@graph body spells `kernel[(blocks, threads)](...)` or none at all")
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
