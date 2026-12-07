import numpy as np
from numpy.typing import NDArray
from pygpgpu import list_devices, kernel, threadIdx


def zip_spec(a: NDArray, b: NDArray) -> NDArray:
    return a + b


@kernel
def zip_test1(a: NDArray, b: NDArray) -> NDArray:
    out = np.zeros_like(a)
    for i in np.ndindex(out.shape[0]):
        out[i] = a[i] + b[i]

    return out


@kernel
def zip_test2(a: NDArray, b: NDArray, out: NDArray) -> None:
    i = threadIdx.x
    out[i] = a[i] + b[i]


if __name__ == "__main__":

    # A device backend runs the brackets for real; a machine with none (the
    # Tier-0 GPU-less runners) runs the same brackets on the interpreter backend,
    # where the asserts below are still the spec.
    pick = (lambda k: k["python"]) if not list_devices() else (lambda k: k)
    SIZE = 4
    a = np.arange(SIZE)
    b = np.arange(SIZE)

    out_spec = zip_spec(a, b)
    out1 = pick(zip_test1)[(1, 1), (SIZE, 1)](a, b)

    out2 = np.zeros_like(a)
    pick(zip_test2)[(1, 1), (SIZE, 1)](a, b, out2)

    assert np.all(out1 == out_spec)
    assert np.all(out2 == out_spec)