"""Helpers the @graph defect tests share."""
import pytest

BACKENDS = ("cuda", "hip", "opencl")


def _device(gpu_backend: str) -> str:
    """A graph launches on a device backend; the skip is the test's own."""
    if gpu_backend not in BACKENDS:
        pytest.skip("a graph launches on cuda, hip or opencl")
    return gpu_backend


def _build_raises(graph_obj, *values, match: str) -> None:
    """The plan build refuses, on the python backend's own path."""
    with pytest.raises((SyntaxError, ValueError), match=match):
        graph_obj._plan_for(tuple(values))
