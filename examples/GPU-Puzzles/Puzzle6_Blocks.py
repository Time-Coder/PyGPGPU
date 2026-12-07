import numpy as np
from numpy.typing import NDArray
from pygpgpu import list_devices, kernel, threadIdx, blockIdx, blockDim


def map_block_spec(a: NDArray) -> NDArray:
    return a + 10

@kernel
def map_block_test1(a: NDArray) -> NDArray:
    out = np.zeros_like(a)
    for i in range(a.shape[0]):
        out[i] = a[i] + 10

    return out

@kernel
def map_block_test2(a: NDArray, out: NDArray)->None:
    i = blockIdx.x * blockDim.x + threadIdx.x
    if i >= a.shape[0]:
        return

    out[i] = a[i] + 10


if __name__ == "__main__":

    # A device backend runs the brackets for real; a machine with none (the
    # Tier-0 GPU-less runners) runs the same brackets on the interpreter backend,
    # where the asserts below are still the spec.
    pick = (lambda k: k["python"]) if not list_devices() else (lambda k: k)
    SIZE = 9
    out2 = np.zeros((SIZE,))
    a = np.arange(SIZE)

    out1 = pick(map_block_test1)[(3, 1), (4, 1)](a)
    pick(map_block_test2)[(3, 1), (4, 1)](a, out2)

    out_spec = map_block_spec(a)

    assert np.all(out1 == out_spec)
    assert np.all(out2 == out_spec)