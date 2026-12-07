# The per-launch frame, the thread pool the non-blocking launches use, and their futures.
from __future__ import annotations
import concurrent.futures
import threading
from typing import TYPE_CHECKING, Dict, Optional, Tuple

if TYPE_CHECKING:
    # The element type is numpy's own; naming it here keeps this module import-light while
    # still annotating the storage a block-local buffer keeps.
    import numpy as np
    from numpy.typing import DTypeLike



class PythonFrame:
    """The launch state the builtin implementations read while a body runs serially.

    Only launch state lives here: the launch shape, the current work item, and the
    work-group storage the body has allocated so far. The operations themselves are the
    bodies in ``builtins.py``. One frame is installed per thread for the duration of a
    kernel call, so two concurrent launches never see each other's work item.
    """

    def __init__(self, global_size: Tuple[int, ...] = (),
                 local_size: Tuple[int, ...] = ()) -> None:
        self.global_size: Tuple[int, ...] = tuple(int(g) for g in global_size)
        self.local_size: Tuple[int, ...] = tuple(int(l) for l in local_size)
        # Global id per dimension of the work item being run; None for the plain call of
        # a magic-loop body, where there is no current work item.
        self.coords: Optional[Tuple[int, ...]] = None
        # True only for a launch that runs the body once *per work item* -- the gid style.
        # A magic-loop body runs once and stands for the whole launch, so the block-local
        # builtins (whose value is the caller's own block) have no meaning there.
        self.per_work_item: bool = False
        # The work-group arrays this launch has handed out, keyed by (call site, block id).
        # A serial run still has to give every work item of one block the *same* array:
        # that is what a work group's shared memory is, and it is what lets a body read a
        # slot a different work item wrote.
        self.shared: Dict[Tuple[str, Tuple[int, ...]], "np.ndarray"] = {}
        # Which work item last wrote each slot of each shared array, keyed like `shared`
        # and then by the slot: the fact the cross-work-item read refusal needs (K-32).
        self.slot_tables: Dict[Tuple[str, Tuple[int, ...]], Dict[object, object]] = {}


    def block_of(self, coords: Tuple[int, ...]) -> Tuple[int, ...]:
        """The work-group id a global position belongs to, one index per launch axis."""
        block: list = []
        for axis, coordinate in enumerate(coords):
            local: int = self.local_size[axis] if axis < len(self.local_size) else 1
            block.append(int(coordinate) // max(1, local))
        return tuple(block)


    def shared_array(self, site: str, block: Tuple[int, ...], shape: Tuple[int, ...],
                     dtype: "DTypeLike") -> "np.ndarray":
        """The array this block owns at one creation site, created on first use.

        The site is part of the key because one body may declare several buffers; the block
        id is the other half, because that is which group's storage is meant.
        """
        import numpy as np

        key: Tuple[str, Tuple[int, ...]] = (site, tuple(int(b) for b in block))
        store: "np.ndarray" = self.shared.get(key)
        if store is None:
            store = np.zeros(tuple(int(s) for s in shape), dtype=dtype)
            self.shared[key] = store
        return store

    def slot_writers(self, site: str, block: Tuple[int, ...]) -> Dict[object, object]:
        """The per-slot writer table of one block's array, created with the array.

        Shared by every work item of the block, which is what lets a read tell whether the
        value it is about to return was written by THIS work item or by a neighbour.
        """
        key: Tuple[str, Tuple[int, ...]] = (site, tuple(int(b) for b in block))
        table: Dict[object, object] = self.slot_tables.get(key)  # type: ignore[assignment]
        if table is None:
            table = {}
            self.slot_tables[key] = table
        return table



_POOL_LOCK = threading.Lock()


_POOL = None  # type: Optional[concurrent.futures.ThreadPoolExecutor]



def _pool() -> concurrent.futures.ThreadPoolExecutor:
    """The shared executor behind launch() (created on first use)."""
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = concurrent.futures.ThreadPoolExecutor(
                    thread_name_prefix="pygpgpu-python")
    return _POOL



def shutdown_thread_pool(wait: bool = True) -> None:
    """Shut the shared executor down (it is recreated on the next launch)."""
    global _POOL
    with _POOL_LOCK:
        pool: Optional[concurrent.futures.ThreadPoolExecutor] = _POOL
        _POOL = None
    if pool is not None:
        pool.shutdown(wait=wait)

