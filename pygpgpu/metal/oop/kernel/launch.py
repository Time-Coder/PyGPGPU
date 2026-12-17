"""The launch made on a Metal entry point.

`BoundKernel` is what a caller holds after `kernel[work_sizes]`: the kernel plus its fixed
work size. It owns the two things a launch does -- bind and encode, and commit -- and the
blocking call waits here (`waitUntilCompleted`) and copies back on the calling thread.

The non-blocking half (`launch()`, the deferred form, and how a commit completes) lives in
`launch_async.py`, mixed into this class. Splitting them keeps each module to one subject:
what a launch *is*, and what happens to it after the caller has walked away.

Neither half owns a queue. A launch takes one from the context's pool, which is what
decides whether it overlaps another launch (see `../queue_pool.py`); a blocking call
returns its queue when the command buffer has finished, and a non-blocking one returns it
from the completion that finishes the launch.
"""
from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from ...driver.metal import MetaMetal, _wait_ready
from ...driver.objc import ObjC
from .copyback import _finish_buffer
from .launch_async import _Entries, _BoundKernelAsyncMixin
from .scalars import (BOUND_ACCELERATION, BOUND_BUFFER, BOUND_SAMPLER, BOUND_TEXTURE,
                      BoundEntry, Extents, MTLSize, _axis_extents, _mtl_size)

if TYPE_CHECKING:
    from ..buffer import Buffer
    from ..context import CommandQueue
    from . import MetalKernel


class BoundKernel(_BoundKernelAsyncMixin):
    """A kernel with its work size fixed: the object a launch is made on."""

    def __init__(self, kernel:"MetalKernel",
                 work_sizes:Optional[Extents])->None:
        self._kernel = kernel
        self._work_sizes = work_sizes

    def __call__(self, *args:object, **kwargs:object)->None:
        """The synchronous launch: take a queue, encode, commit, wait, copy back."""
        _wait_ready()
        kernel = self._kernel
        context = kernel.program.context
        completion = context.completion
        queue: "CommandQueue" = context.get_sync_queue()
        entries:List[Tuple["Buffer", object, object]] = []
        # Counted before the command buffer exists: a concurrent `sync()` must not
        # answer "nothing in flight" while this thread is about to bind the
        # caller's arrays. A blocking launch is not watched (it waits for its own
        # buffer), so the counter is how `sync()` learns about it at all.
        completion.enter_blocking()
        try:
            command_buffer:int = queue.new_command_buffer()
            try:
                bound, entries = kernel._bind_args(args, kwargs, queue)
                self._encode(command_buffer, bound)
                self._log_launch(kernel)
                ObjC.send(command_buffer, "commit", (), ctypes.c_void_p)
                # The unlocked spelling on purpose: `send` holds the bridge's lock
                # across the call, and this one blocks for the whole kernel, which
                # would serialize every other thread's launches behind the GPU.
                ObjC.wait_until_completed(command_buffer)
                # The launch has waited, so the copies back can happen inline. The
                # read-back flag decides the copy home; the claim serial validates the
                # release.
                error_obj:int = ObjC.send_ptr(command_buffer, "error")
                encode_error:Optional[BaseException] = None
                if error_obj:
                    encode_error = RuntimeError(
                        f"the metal launch failed: {ObjC.describe(error_obj)}")
                for buffer, host_value, need, claim in self._claim_entries(entries):
                    _finish_buffer(buffer, host_value, need, encode_error,
                                   claim_serial=claim)
                if MetaMetal.print_info:
                    # One line per argument copied home, after the copy-backs ran --
                    # the same per-argument accounting OpenCL's `on_completed` reports.
                    arg_names = list(kernel._args.keys())
                    for index, value, kind in bound:
                        if kind == BOUND_BUFFER and \
                                kernel._args[arg_names[index]].need_read_back:
                            print(f"copy data to host for argument "
                                  f"'{arg_names[index]}'", flush=True)
            except BaseException:
                # The launch failed before (or while) the copy-backs returned the
                # claims: hand them back here, or every failed launch leaks its
                # buffers. A claim a copy-back already returned makes this release a
                # no-op.
                for buffer, _host_value, _need in entries:
                    buffer.unuse(buffer.claim_serial)
                raise
            finally:
                # The command buffer is this call's own object, and it is released
                # before the queue goes back -- a queue is never handed out while a
                # buffer that still names it is alive.
                ObjC.release(int(command_buffer))
        finally:
            context.release_sync_queue(queue)
            completion.exit_blocking()

    def _log_launch(self, kernel:"MetalKernel")->None:
        """The launch line the other backends print, when verbose output is on.

        `_dispatch_shape` is the one place that normalises every bracket spelling (a
        bare count, `(4, 256)`, a per-axis pair), so the log matches what the encoder
        actually dispatches rather than what the caller wrote.
        """
        if not MetaMetal.print_info:
            return
        grid3, threads3 = self._dispatch_shape()
        print(f"launch Metal Kernel('{kernel._name}') on Device("
              f"'{kernel.program.context.device.name}') with grid_dim={grid3}, "
              f"block_dim={threads3}", flush=True)

    def _prepare(self, queue:"CommandQueue", args:Tuple[object, ...],
                 kwargs:Dict[str, object]
                 )->Tuple[int, List[BoundEntry], _Entries]:
        """Bind the arguments and make the command buffer; nothing is committed yet.

        Answers `(command_buffer, bound, entries)`: the buffer the completion will
        watch, one `(index, value, kind)` per host-bound argument for the
        encoder, and one `(buffer, host_value, need_read_back, claim_serial)` per
        pointer argument -- the flag decides the copy home, the serial the release
        must carry so it cannot free a claim the buffer no longer holds
        (see `Buffer.unuse`).

        The bind comes second, inside the `try` that already owns the command
        buffer: a refused argument leaves the buffer to be released on the failure
        path, and `_bind_args` returns the claims it made when it refuses, so a
        failed launch never leaks a buffer either way.
        """
        _wait_ready()
        command_buffer:int = queue.new_command_buffer()
        try:
            bound, entries = self._kernel._bind_args(args, kwargs, queue)
        except BaseException:
            # `_bind_args` returns the claims it made when it raises, so the buffer
            # is all this step owns.
            ObjC.release(int(command_buffer))
            raise
        return command_buffer, bound, self._claim_entries(entries)

    def _commit(self, command_buffer:int, bound:List[BoundEntry])->None:
        """Encode and commit: the half of a launch that can no longer be undone."""
        self._encode(command_buffer, bound)
        self._log_launch(self._kernel)
        ObjC.send(command_buffer, "commit", (), ctypes.c_void_p)

    def _encode(self, command_buffer:int, bound:List[BoundEntry])->None:
        """The encode half of a launch, shared by the synchronous and async paths."""
        kernel = self._kernel
        encoder:int = ObjC.send_ptr(command_buffer, "computeCommandEncoder")
        if not encoder:
            raise RuntimeError("Metal could not create a compute command encoder")
        ObjC.send(encoder, "setComputePipelineState:", (ctypes.c_void_p,),
                  ctypes.c_void_p, kernel.pipeline)
        # Only the host-bound indices are set: a dispatch-supplied parameter has
        # nothing for the host to write (see the module docstring). A buffer takes
        # `setBuffer:offset:atIndex:` and a scalar takes `setBytes:length:atIndex:`;
        # binding a scalar as a buffer would present a pointer where MSL declared a
        # value, and the pipeline rejects that launch. A texture and a sampler each
        # have their own argument table and their own binding call.
        for index, value, kind in bound:
            if kind == BOUND_BUFFER:
                # A zero-copy buffer that wraps the caller's page window binds at
                # the array's own offset into it: the window's start is aligned to
                # Metal's 16 KiB, the array may sit inside it, and the parameter's
                # device address is the window plus that offset. A buffer of our
                # own carries no offset (the attribute defaults to 0).
                ObjC.send(encoder, "setBuffer:offset:atIndex:",
                          (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t),
                          ctypes.c_void_p, value.id,
                          int(getattr(value, "_gnp_offset", 0) or 0), index)
            elif kind == BOUND_TEXTURE:
                ObjC.send(encoder, "setTexture:atIndex:",
                          (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t),
                          ctypes.c_void_p, value.id, index)
            elif kind == BOUND_SAMPLER:
                ObjC.send(encoder, "setSamplerState:atIndex:",
                          (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t),
                          ctypes.c_void_p, value.id, index)
            elif kind == BOUND_ACCELERATION:
                # An acceleration structure occupies a slot in the buffer argument
                # table like a buffer, but is bound by its own selector and the
                # value is the MTLAccelerationStructure handle itself.
                ObjC.send(encoder, "setAccelerationStructure:atBufferIndex:",
                          (ctypes.c_void_p, ctypes.c_size_t),
                          ctypes.c_void_p, int(value), index)
            else:
                payload:bytes = value
                # `setBytes:` reads from the pointer for the duration of the call
                # only, which is what the encoder copies from -- so a temporary
                # ctypes array is the right holder, not a buffer the launch must
                # keep alive.
                data = (ctypes.c_ubyte * len(payload)).from_buffer_copy(payload)
                ObjC.send(encoder, "setBytes:length:atIndex:",
                          (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t),
                          ctypes.c_void_p,
                          ctypes.cast(data, ctypes.c_void_p), len(payload), index)
        # The threadgroup-space parameters (`threadgroup float* _local0`) are
        # neither buffers nor bytes: Metal allocates them per threadgroup, and the
        # encoder only learns the size through `setThreadgroupMemoryLength:atIndex:`.
        # Skipping the call leaves the allocation at 0 bytes -- reads and writes
        # through the parameter fall off it, and the kernel runs "fine" with nothing
        # behind the pointer. The byte count is the element width times the count
        # the translator rendered into the declaration (`local_sizes` carries it).
        for name, byte_length in kernel.threadgroup_allocations():
            index:int = list(kernel.args).index(name)
            ObjC.send(encoder, "setThreadgroupMemoryLength:atIndex:",
                      (ctypes.c_size_t, ctypes.c_size_t), ctypes.c_void_p,
                      int(byte_length), int(index))
        threadgroups, threads = self._dispatch_shape()
        ObjC.send(encoder, "dispatchThreadgroups:threadsPerThreadgroup:",
                  (MTLSize, MTLSize), ctypes.c_void_p,
                  _mtl_size(threadgroups), _mtl_size(threads))
        ObjC.send(encoder, "endEncoding", (), ctypes.c_void_p)

    def _claim_entries(self,
                       entries:List[Tuple["Buffer", object, object]]
                       )->List[Tuple["Buffer", object, object, int]]:
        """One `(buffer, host_value, need_read_back, claim_serial)` per pointer argument.

        The read-back flag and the claim serial travel together but answer different
        questions: the flag decides whether the bytes are copied home, the serial
        validates the release (`Buffer.unuse`). Conflating them -- passing the serial
        where the flag belongs -- silently skips every copy-back, which is exactly
        what a launch that "ran fine" but left the caller's array untouched looks
        like from the outside.
        """
        return [(buffer, host_value, need, buffer.claim_serial)
                for buffer, host_value, need in entries]

    def _dispatch_shape(self)->Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """The `(threadgroups, threads_per_threadgroup)` pair for this launch."""
        work_sizes:Optional[Extents] = self._work_sizes
        if work_sizes is None:
            # Automatic: the caller did not bracket, so one threadgroup of one
            # thread is the safe launch -- work items that ask for an id get 0.
            return (1, 1, 1), (1, 1, 1)
        if isinstance(work_sizes, int):
            work_sizes = (work_sizes,)
        extents:List[Extents] = list(work_sizes)
        if len(extents) == 1:
            # A bare item count: that many one-thread groups, so every item is one
            # thread. The shared work-size code derived the same total on the other
            # backends; Metal expresses it as a one-axis grid.
            return (int(extents[0]), 1, 1), (1, 1, 1)
        if len(extents) != 2:
            raise ValueError(
                "the work size bracket must be n, (blocks,), or "
                "(blocks_per_grid, threads_per_block)")
        # The pair is CUDA's `(blocks_per_grid, threads_per_block)`, and either side
        # may be written as a scalar (`(4, 256)`) or as a per-axis tuple
        # (`((4, 1, 1), (256, 1, 1))`). Both spellings are accepted here, because the
        # bracket is shared with the other backends and `k[(4, 256)]` is the common
        # form -- the scalar spelling used to raise `TypeError: 'int' object is not
        # iterable`, which made the ordinary case fail.
        threadgroups = _axis_extents(extents[0], "blocks_per_grid")
        threads = _axis_extents(extents[1], "threads_per_block")
        return threadgroups, threads
