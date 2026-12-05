"""The interpreter refuses a shared-memory read that depends on a neighbour (K-32).

A gid-style body that writes its own slot and then, after `barrier()`, reads a NEIGHBOUR's
slot answered ZEROS on the python backend while every device answered the value:

    buf[l] = x[l] * 2
    barrier()
    out[l] = buf[(l + 1) % 8]        # device: [4, 6, 8, ..., 2]; oracle: [0, 0, ..., 0]

The cause had two halves. `local_array_per_group(...)` rebuilt a FRESH zeroed array on every
call -- one per work item, so nothing was shared at all -- and `barrier()` is a no-op in a
serial run, so for `local_array(...)` a neighbour that had not run yet had written nothing.
The oracle was wrong for exactly the tree-reduction shape the reduction example is built on.

A real barrier needs phased execution or coroutine resumption, which the interpreter's
one-call-per-work-item loop cannot express, so the honest answer is the refusal: the read
whose value depends on a neighbour having run first is the shape the oracle cannot compute.
The frame now records which work item last wrote each slot, and a read of a slot another work
item wrote refuses, naming both work items.

The two shapes that DO work are untouched and pinned here: each group writing and reading its
OWN slot, and a slot this work item wrote itself. Both answer the device's value.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import barrier, blockIdx, get_local_id, kernel, local_array, local_array_per_group

X = np.arange(1, 9, dtype=np.int32)
# Every device answers this for the neighbour read; the oracle refuses it.
NEIGHBOUR = [4, 6, 8, 10, 12, 14, 16, 2]
OWN = [2, 4, 6, 8, 10, 12, 14, 16]


@kernel(domain="x")
def per_group_own_slot(x, out):
    lane = get_local_id(0)
    buf = local_array_per_group(8, np.int32)
    buf[blockIdx][lane] = x[lane] * 2
    barrier()
    out[lane] = buf[blockIdx][lane]


@kernel(domain="x")
def per_group_neighbour(x, out):
    lane = get_local_id(0)
    buf = local_array_per_group(8, np.int32)
    buf[blockIdx][lane] = x[lane] * 2
    barrier()
    out[lane] = buf[blockIdx][(lane + 1) % 8]


@kernel(domain="x")
def block_local_own_slot(x, out):
    lane = get_local_id(0)
    buf = local_array(8, np.int32)
    buf[lane] = x[lane] * 2
    barrier()
    out[lane] = buf[lane]


@kernel(domain="x")
def block_local_neighbour(x, out):
    lane = get_local_id(0)
    buf = local_array(8, np.int32)
    buf[lane] = x[lane] * 2
    barrier()
    out[lane] = buf[(lane + 1) % 8]


@pytest.mark.parametrize("kernel_object", [per_group_neighbour, block_local_neighbour],
                         ids=["per_group", "block_local"])
def test_a_cross_work_item_read_is_refused(kernel_object):
    """The defect: the oracle used to answer zeros here, where every device answers a value."""
    out = np.zeros(8, dtype=np.int32)
    with pytest.raises(SyntaxError) as caught:
        kernel_object["python"][(1, 8)](X, out)
    message = str(caught.value)
    assert "depends on another work item having written it first" in message, message
    assert "wrote the slot and work item" in message, (
        "the refusal must name both work items")


@pytest.mark.parametrize("kernel_object", [per_group_neighbour, block_local_neighbour],
                         ids=["per_group", "block_local"])
def test_a_cross_work_item_read_is_correct_on_a_device(gpu_backend, kernel_object):
    """The device is right, and the oracle's refusal is the honest answer about itself."""
    out = np.zeros(8, dtype=np.int32)
    kernel_object[gpu_backend][(1, 8)](X, out)
    assert out.tolist() == NEIGHBOUR, f"'{gpu_backend}' answered {out.tolist()}"


@pytest.mark.parametrize("kernel_object", [per_group_own_slot, block_local_own_slot],
                         ids=["per_group", "block_local"])
def test_reading_the_own_slot_works_on_every_backend(backend, kernel_object):
    """The shape that always worked, and must keep working: the slot this work item wrote."""
    out = np.zeros(8, dtype=np.int32)
    kernel_object[backend][(1, 8)](X, out)
    assert out.tolist() == OWN, f"'{backend}' answered {out.tolist()}"


def test_the_per_group_buffer_is_shared_across_work_items():
    """The other half of the cause: the per-group array used to be rebuilt per work item.

    Pinned on the frame's own table, because READING the slot from a second work item is
    exactly what the refusal above now forbids -- the fact under test is that both work
    items resolve to ONE array, which is what makes the refusal meaningful rather than a
    tautology over two separate zeroed buffers.
    """
    from pygpgpu.kernel.host_runtime import set_host_frame, get_host_frame
    from pygpgpu.kernel.python_backend.frame import PythonFrame

    frame = PythonFrame((8, ), (8, ))
    frame.per_work_item = True
    previous = get_host_frame()
    set_host_frame(frame)
    try:
        frame.coords = (0, )
        first = local_array_per_group(4, np.int32)[blockIdx]
        frame.coords = (1, )
        second = local_array_per_group(4, np.int32)[blockIdx]
        # Two calls at the same site: the frame must have handed out ONE array, not two.
        assert len(frame.shared) == 1, (
            f"the per-group array was rebuilt per work item: {len(frame.shared)} arrays")
        # The wrapper is per call; the STORAGE is what has to be one array.
        assert first._store is second._store, "two work items of one group got different storage"
        assert first._writers is second._writers, "the writer table is not shared either"
    finally:
        set_host_frame(previous)
