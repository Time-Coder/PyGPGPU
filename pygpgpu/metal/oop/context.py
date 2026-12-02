"""A context, the queues its launches run on, and the buffers they read.

Metal has no context object separate from the device: a `MTLCommandQueue` belongs
to a device, so the Context here holds the device plus the queues its launches
draw from. That is enough for the shape the rest of the package expects
(`context.id`, `context.create_buffer`, `context.device`), and it avoids inventing
a second level of state Metal does not have.

A launch is: take a queue, make a command buffer, set the pipeline, bind the
buffers, dispatch the threadgroups, and commit. A blocking call then waits for its
own command buffer; a non-blocking one hands the buffer to the context's
completion watcher and returns. **The queue decides what may overlap**: two
command buffers on one queue run in order, so the queues are pooled
(`queue_pool.py`) and launches on different queues run at the same time.

Nothing about ordering depends on that, though. A multi-pass body's passes are
ordered by its own completion chain (`kernel/decorator/_phase_async.py`) or by the
blocking call before them, never by sharing a queue -- which is what lets the
passes land on different queues, exactly as they do on the other backends.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from ..driver.metal import _wait_ready
from ..driver.objc import ObjC
from .completion import CompletionWatcher
from .metalobject import MTLObject
from .queue_pool import STREAM_POOL_SIZE, _QueuePoolMixin

if TYPE_CHECKING:
    from ...constants import KernelFlags
    from .buffer import Buffer
    from .devices import Device
    from .event import Event
    from .texture import SamplerState


class CommandQueue(MTLObject):
    """One `MTLCommandQueue`: a serial stream of command buffers.

    `context` is the Context that owns the queue, matching the shared launch
    surface: every other backend's queue carries a back-pointer to its context,
    and `ArgInfo.use_buffer` reaches the buffer pool through
    `cmd_queue.context.get_buffer`. A Metal queue has no separate context object,
    so the device-holding Context hands the queue itself over.

    `busy` is the pool's bookkeeping, not the framework's: True while a launch
    holds the queue, so an idle one can be handed to another caller.
    """

    def __init__(self, context:"Context")->None:
        _wait_ready()
        queue_id:int = ObjC.send_ptr(context.device.id, "newCommandQueue")
        if not queue_id:
            raise RuntimeError("Metal could not create a command queue")
        MTLObject.__init__(self, queue_id)
        self._context:"Context" = context
        self._device:"Device" = context.device
        self._busy:bool = False

    @property
    def context(self)->"Context":
        return self._context

    @property
    def device(self)->"Device":
        return self._device

    @property
    def busy(self)->bool:
        """Whether a launch holds this queue (the pool's flag, not the framework's)."""
        return self._busy

    @busy.setter
    def busy(self, busy:bool)->None:
        self._busy = busy

    def new_command_buffer(self)->int:
        """A fresh `MTLCommandBuffer`, ready for encoding."""
        command_buffer:int = ObjC.send_ptr(self.id, "commandBuffer")
        if not command_buffer:
            raise RuntimeError("Metal could not create a command buffer")
        return command_buffer


class Context(_QueuePoolMixin, MTLObject):
    """The device, the queue pool its launches draw from, and the buffer pool.

    `id` is the *device's* handle, not a queue's. Every backend's Context answers
    `id` with something that identifies the device + context pair, and the array
    layer compares those values to tell "the same device" from "another device". A
    queue handle is recreated per Context, so two Contexts over one GPU would
    compare unequal and the array layer would treat them as different devices --
    re-uploading, and never reusing the buffer that is already there. The device
    handle is the same object for the life of the process, so it is the honest
    answer.
    """

    def __init__(self, device:"Device")->None:
        _wait_ready()
        self._device:"Device" = device
        MTLObject.__init__(self, device.id)
        self._buffers:Dict[int, List["Buffer"]] = {}

        # The queue pool (see queue_pool.py). One budget of live queues, shared by
        # the per-thread cache and the asynchronous pool.
        self._sync_queues:OrderedDict[int, CommandQueue] = OrderedDict()
        self._async_queues:List[CommandQueue] = []
        self._async_slots:threading.Semaphore = threading.Semaphore(STREAM_POOL_SIZE)
        self._queue_lock:threading.RLock = threading.RLock()

        # The launches this context has committed and not yet finished. `sync`
        # waits for it to empty; a non-blocking launch registers with it.
        self._completion:CompletionWatcher = CompletionWatcher()

        # The sampler states, by (filter, address). One state serves every
        # image that shares the pair; see get_sampler.
        self._samplers:Dict[Tuple[str, str], "SamplerState"] = {}

    @property
    def device(self)->"Device":
        return self._device

    @property
    def completion(self)->CompletionWatcher:
        """The watcher the non-blocking launch path registers its buffers with."""
        return self._completion

    def create_command_queue(self)->CommandQueue:
        """A new queue owned by this context, added to no pool."""
        return CommandQueue(self)

    def get_sampler(self, filter_name:str, address_name:str)->"SamplerState":
        """The `MTLSamplerState` for one (filter, address) pair, cached.

        A kernel's `sampler __sampler_for_X` parameter is bound with this at
        launch. The state carries the filter and the address mode -- the two
        Image properties a sampler expresses -- and one state serves every
        image that shares the pair, which is why it is cached here rather than
        built per launch. An integer image sampled with LINEAR filtering is
        refused before this point (see `decorator.images._metal_sampler`),
        because the hardware sampler has no filtering rule for integers and
        OpenCL's is undefined in the same place.
        """
        key:Tuple[str, str] = (str(filter_name), str(address_name))
        state:"SamplerState" = self._samplers.get(key)
        if state is None:
            from .texture import SamplerState
            state = SamplerState(self.device.id, filter_name, address_name)
            self._samplers[key] = state
        return state


    # ---- the surface shared with the other backends' contexts ----

    def make_current(self)->None:
        """Metal has no per-thread context to bind; this exists for interface parity.

        Unlike CUDA's `cuCtxSetCurrent` and HIP's `hipSetDevice`, Metal has no per-thread
        current context: a command queue is usable from any thread, and the objects
        built here carry their own device. The shared copy code calls this
        unconditionally, so the method exists and does nothing -- exactly as OpenCL's
        does, and for the same reason.
        """

    def create_buffer(self, size:int=0,
                      flags:Optional["KernelFlags"]=None)->"Buffer":
        from .buffer import Buffer
        return Buffer(self, size=size)

    def get_buffer(self, size:int=0)->"Buffer":
        """A reusable device buffer of `size` bytes, per the shared allocation path.

        Taken under the queue lock, as OpenCL's pool is: a pooled launch binds on a
        worker while another thread binds its own, so the scan and the append have to
        be one step. The lock is never held across a launch, only across the lookup.
        """
        from .buffer import Buffer
        with self._queue_lock:
            available:Optional["Buffer"] = None
            for buffer in self._buffers.get(size, []):
                if not buffer.using:
                    available = buffer
                    break
            if available is None:
                available = Buffer(self, size=size)
                self._buffers.setdefault(size, []).append(available)
            available.use()
            return available

    def sync(self)->None:
        """Wait until every launch this context has in flight has finished.

        It used to be a no-op, on the grounds that a launch waits for its own
        command buffer and the queue was serial, so a completed launch was a
        completed queue. Neither half holds now: a non-blocking launch has not
        finished when it returns, there can be several of them, one per pooled
        queue, and a blocking launch on another thread is still running when this
        one asks. The watcher knows both, so this waits for both -- the
        context-wide barrier Metal does not provide, and the same question
        `cuCtxSynchronize` and OpenCL's `clFinish`-every-queue answer.
        """
        self._completion.wait_idle()

    def wait_event(self, event:"Event")->None:
        event.wait()
