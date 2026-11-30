# The CUDA/HIP shared oop layer: the async launch machinery the two backends' kernel
# classes share, built per backend by `build_kernel_async` with the backend's driver
# object, launch entry point, and log name. The two hand copies differed only in
# those three names and in one docstring's wording -- a fix to the queue-behind-busy-
# streams path (see `_launch_async`) used to be a two-file edit.
from __future__ import annotations

import concurrent.futures
from typing import Callable


def build_kernel_async(DRIVER:object, LAUNCH_NAME:str, LOG_NAME:str,
                       workers:Callable[[], object], deliver:Callable,
                       set_future_error:Callable)->type:
    """The async mixin one backend's Kernel class composes."""

    launch = getattr(DRIVER, LAUNCH_NAME)

    class _KernelAsyncMixin:

        def _launch_async(self, args, kwargs, future_type:type):
            """Launch without waiting, drawing from the asynchronous stream pool.

            The launch itself is what must not block, so when every pooled stream is
            busy this returns a pending future immediately and performs the launch on
            a worker thread once a stream frees up. Kernel arguments are bound at call
            time (see _before_call), before any hand-off, so mutating an array
            afterwards cannot change what is eventually launched.
            """
            future = future_type()
            context = self._program.context
            # This may run on any thread, so the context has to be bound before the first
            # driver call (`get_async_stream` itself is one).
            context.make_current()
            stream = context.get_async_stream(blocking=False)

            if stream is None:
                # Every stream is in flight: queue the launch behind them.
                workers().submit(self._launch_when_free, future, args, kwargs, future_type)
                return future

            try:
                self._launch_on(stream, args, kwargs)
            except BaseException as error:
                self._release_stream(stream, async_launch=True)
                future.set_exception(error)
                return future

            self._attach_completion(stream, future, future_type)
            return future


        def _launch_when_free(self, future, args, kwargs, future_type:type)->None:
            """Worker-thread half of an asynchronous launch that had to wait."""
            context = self._program.context
            # A worker thread may never have launched before, so bind the context here too.
            context.make_current()
            try:
                stream = context.get_async_stream(blocking=True)
            except BaseException as error:
                set_future_error(future, error)
                return

            try:
                self._launch_on(stream, args, kwargs)
            except BaseException as error:
                self._release_stream(stream, async_launch=True)
                set_future_error(future, error)
                return

            self._attach_completion(stream, future, future_type)


        def _attach_completion(self, stream, future:object, future_type:type)->None:
            """Mirror the stream's completion onto ``future`` and return the stream."""
            def relay(pending:concurrent.futures.Future)->None:
                deliver(future, pending)
                self._release_stream(stream, async_launch=True)

            stream.create_future(future_type).add_done_callback(relay)


        def _launch_on(self, stream, args, kwargs)->None:
            """Bind the arguments and enqueue the launch on an already-taken stream."""
            grid_dims, block_dims, value_ptrs, bound = self._prepare_call(args, kwargs, stream)
            launch(
                self.id,
                grid_dims[0], grid_dims[1], grid_dims[2],
                block_dims[0], block_dims[1], block_dims[2],
                0, stream.id, value_ptrs, None
            )
            if DRIVER.print_info:
                print(f"launch {LOG_NAME} {self} on {stream.device} with grid_dim={tuple(grid_dims)}, block_dim={tuple(block_dims)}", flush=True)

            self._after_call(stream, bound)


        def _release_stream(self, stream, async_launch:bool)->None:
            context = self._program.context
            if async_launch:
                context.release_async_stream(stream)
            else:
                context.release_sync_stream(stream)

    return _KernelAsyncMixin
