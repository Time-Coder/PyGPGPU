# The CUDA/HIP shared oop layer: the dtype and async helpers the two backends' kernel
# modules share, built per backend by `build_kernel_support` with the backend's pool
# thread name. The bodies were byte-identical except for that name -- which is exactly
# the kind of drift the shared copy removes (a fix to `_deliver` used to be a two-file
# edit). The namespace is a class of staticmethods rather than a module of functions:
# the two backends' bindings re-export the names their kernel modules import, so the
# import sites do not change.
from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from typing import Optional

import numpy as np


def build_kernel_support(thread_prefix:str)->type:
    """The helpers one backend's kernel modules import, named for its pool threads."""
    _executor:Optional[concurrent.futures.ThreadPoolExecutor] = None
    _executor_lock = threading.Lock()

    @staticmethod
    def complex_of_dtype(dtype:object)->object:
        """The complex dtype behind a numpy record layout of two reals, or None.

        A complex array's bytes *are* the record's bytes: `complex64` is a `float` pair and
        `complex128` a `double` pair, in that order. So an argument declared against one of the
        package's fixed complex structures binds a complex array unchanged, and the upload and
        read-back have to speak the *complex* dtype -- a record and a complex array will not
        assign to one another under numpy's casting rules.
        """
        if not isinstance(dtype, np.dtype) or dtype.fields is None:
            return None
        if tuple(dtype.names or ()) != ("re", "im"):
            return None
        first:np.dtype = np.dtype(dtype.fields["re"][0])
        if first != np.dtype(dtype.fields["im"][0]):
            return None
        if first.name == "float32":
            return np.dtype(np.complex64)
        if first.name == "float64":
            return np.dtype(np.complex128)
        return None

    def _async_workers()->concurrent.futures.ThreadPoolExecutor:
        """Lazily create the worker pool that completes asynchronous launches.

        A launch that finds every pooled stream busy is finished here instead of on
        the caller's thread, so submit()/async_call() never block. The pool is created
        on first use so importing the backend stays free of threads.
        """
        nonlocal _executor
        with _executor_lock:
            if _executor is None:
                _executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=4, thread_name_prefix=thread_prefix)
            return _executor

    @staticmethod
    def _set_future_error(future:object, error:BaseException)->None:
        """Deliver an exception to an asyncio or concurrent future from any thread."""
        if isinstance(future, asyncio.Future):
            loop = future.get_loop()
            if loop.is_running():
                loop.call_soon_threadsafe(future.set_exception, error)
                return
        future.set_exception(error)

    @staticmethod
    def _deliver(future:object, pending:concurrent.futures.Future)->Optional[BaseException]:
        """Move a completed stream future onto the caller's future; return any error."""
        try:
            error = pending.exception()
        except BaseException as caught:
            error = caught
        if error is None:
            if isinstance(future, asyncio.Future):
                loop = future.get_loop()
                if loop.is_running():
                    loop.call_soon_threadsafe(future.set_result, None)
                else:
                    future.set_result(None)
            else:
                future.set_result(None)
        else:
            _Support._set_future_error(future, error)
        return error

    @staticmethod
    def _structure_bytes(value)->bytes:
        """The raw bytes of one record value, from any of the shapes a caller passes.

        A `ctypes` instance converts through `bytes()`, which is what backs it. A numpy record
        does not: `bytes(record)` goes through the buffer protocol, and a dtype whose members
        overlap (a union layout) or whose offsets do not ascend is refused there with "dtypes
        with overlapping or out-of-order fields are not representable as buffers". `tobytes()`
        copies the element's raw memory instead, so it answers for every layout.
        """
        if isinstance(value, (bytes, bytearray)):
            return bytes(value)
        if isinstance(value, np.void):
            return value.tobytes()
        return bytes(value)

    class _Support:
        """The namespace the backend bindings re-export."""

    _Support.complex_of_dtype = staticmethod(complex_of_dtype)
    _Support._async_workers = staticmethod(_async_workers)
    _Support._set_future_error = staticmethod(_set_future_error)
    _Support._deliver = staticmethod(_deliver)
    _Support._structure_bytes = staticmethod(_structure_bytes)
    return _Support
