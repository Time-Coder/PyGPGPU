# The gnp-argument binding a graph executor's launch applies.
#
# A gnp array owns its device copy: its bytes travel through the array's OWN
# binding (`_to_device`, the plain launch path's spelling), and the node's
# parameter pointer is re-pointed at that buffer per call -- the kernel reads
# and writes the bytes the array's family tracks. The skip the first graph
# layer answered ("the graph reads the array's own buffer") left the recorded
# pointer naming the executor's buffer, whose writes the array's family never
# learned about: the epoch bump found no binding carrying it and the host
# bytes went stale -- the G-05 zeros. The read-back marks THE ARRAY'S OWN
# binding written, which is what makes the host read answer the kernel.
#
# The CUDA and HIP executors are structurally identical here; what differs is
# the backend name and the device object the target resolves from, which the
# composed executor supplies (`_gnp_upload_target`). The pointer holders are
# ctypes POINTER(c_void_p)s whose element READ answers an int (c_void_p
# arrays convert), so a re-point is the element assignment, never an
# attribute write.
from __future__ import annotations

from typing import Dict, Optional, Tuple

from ... import numpy as gnp
from ...constants import KernelFlags


class _GraphGnpMixin:
    """The gnp-argument half of a graph executor's per-call round.

    The composed executor carries `_stream` (the launch's own stream), the
    context, `_written_by` (the audited write set), `_array_buffers` and the
    graph-parameter names -- declared here as annotations, the pattern the
    builder's mixins established.
    """

    _stream: object
    _written_by: set
    _gnp_bindings: Dict[int, Tuple[object, object]]

    def _gnp_upload_target(self) -> Tuple[str, object]:
        raise NotImplementedError  # the executor's own (backend, device)

    def _upload(self, pointer_slot: object, value: object,
                graph_index: Optional[int] = None) -> None:
        """Queue one array's bytes before the launch on the launch stream.

        The launch stream is the right queue: the upload must complete before
        the graph's kernels read the buffer, and a stream orders them. A gnp
        array uploads through its OWN binding; a plain array keeps the
        executor's buffer.
        """
        if not isinstance(value, gnp.ndarray):
            if graph_index is not None:
                buffer: object = self._array_buffer(graph_index)
                buffer.buffer.set_data(self._stream, value)
            return
        kernel_flags: KernelFlags = (KernelFlags.Readed | KernelFlags.Writed
                                     if graph_index in self._written_by
                                     else KernelFlags.Readed)
        backend: str
        device: object
        backend, device = self._gnp_upload_target()
        mem_obj: object
        event: object
        mem_obj, event = value._to_device(
            self._stream, f"graph-parameter-{graph_index}",
            kernel_flags=kernel_flags, backend=backend, device=device)
        if graph_index is not None:
            self._gnp_bindings[graph_index] = (mem_obj, event)
        pointer_slot[0] = _device_address_of(mem_obj)

    def _repoint_gnp(self, binding: object, name: str,
                     graph_index: int) -> None:
        """Re-point one more node's parameter slot at the array's own buffer.

        The upload ran once per graph parameter (the `uploaded` guard), but
        EVERY node binding that parameter must name the array's buffer -- a
        second node's slot still holds the executor's own address, and its
        kernel would read the graph buffer the upload skipped.
        """
        binding.array_pointers[name][0] = \
            _device_address_of(self._gnp_bindings[graph_index][0])

    def _mark_gnp_written(self, graph_index: int, host: object) -> None:
        """Mark the array's own binding written after the launch landed."""
        host._mark_device_written(self._gnp_bindings[graph_index][0])


def _device_address_of(mem_obj: object) -> int:
    """The device address one gnp binding's buffer carries, as an int.

    The handle spellings differ (`id` is an int on some objects, a
    `c_void_p` on others); the CUObject hash is the one normalization both
    answer.
    """
    return int(hash(mem_obj))
