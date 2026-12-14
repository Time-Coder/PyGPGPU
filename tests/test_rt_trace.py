"""``trace`` / ``trace_any`` on the device, against the oracle.

The device path is one loop over the scene's flattened triangles; the oracle walks the same
triangles with the same Moller-Trumbore test. These tests therefore assert the two agree
field by field, which is the contract ``docs/rt-plan.md`` section 4 states.

Only CUDA has a device implementation today; the other device backends refuse the call by
name, and that refusal is pinned too. The ray is built from a literal ``float3(...)`` in the
body: a float3 **argument array** goes through the vector binding, which is a separate
mechanism from this layer.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace, trace_any
from pygpgpu.rt import oracle

F3 = float3

#: The device backends with a traversal implementation.
TRACING_BACKENDS = ("cuda",)


@kernel
def shoot(out, scene):
    """One ray, every field of the answer written out for comparison."""
    h = trace(scene, F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))
    if h:
        out[0] = h.t
        out[1] = float(h.prim_id)
        out[2] = float(h.inst_id)
        out[3] = h.uv[0]
        out[4] = h.uv[1]
        out[5] = h.normal[2]
        out[6] = 1.0
    else:
        out[6] = 0.0


@kernel
def occluded(out, scene):
    out[0] = 1.0 if trace_any(scene, F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0)) else 0.0
    out[1] = 1.0 if trace_any(scene, F3(5.0, 5.0, 1.0), F3(0.0, 0.0, -1.0)) else 0.0


def _scene(instance_id: int = 3) -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    return rt.Scene([rt.Instance(rt.Triangles(vertices, indices), id=instance_id)])


def _oracle_fields(scene: rt.Scene) -> list:
    hit = oracle.trace(scene, np.array([0.25, 0.25, 1.0]), np.array([0.0, 0.0, -1.0]))
    return [hit.t, int(hit.prim_id), int(hit.inst_id),
            float(hit.uv[0]), float(hit.uv[1]), float(hit.normal[2])]


def test_the_python_backend_traces_through_a_kernel_body():
    out = np.zeros(7, np.float32)
    shoot["python"](out, _scene())
    assert out[6] == 1.0
    assert out[0] == pytest.approx(1.0)
    assert out[1] == pytest.approx(0.0)
    assert out[2] == pytest.approx(3.0)


def test_cuda_answers_the_oracles_fields():
    from pygpgpu.kernel.decorator import _probe_backend

    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    scene = _scene()
    out = np.zeros(7, np.float32)
    shoot["cuda"](out, scene)
    assert out[6] == 1.0, "the ray should have hit"
    expected = _oracle_fields(scene)
    for got, want in zip(out[:6].tolist(), expected):
        assert got == pytest.approx(want, abs=1e-5)


def test_cuda_trace_any_matches_the_oracle():
    from pygpgpu.kernel.decorator import _probe_backend

    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    out = np.zeros(2, np.float32)
    occluded["cuda"](out, _scene())
    assert out.tolist() == [1.0, 0.0]


def test_a_transformed_instance_moves_the_hit():
    from pygpgpu.kernel.decorator import _probe_backend

    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    vertices, indices = rt.samples.unit_triangle()
    move = np.eye(4, dtype=np.float32)
    move[2, 3] = -3.0                     # push the triangle away from the ray origin
    scene = rt.Scene([rt.Instance(rt.Triangles(vertices, indices), transform=move)])

    @kernel
    def reach(out, scene):
        h = trace(scene, F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))
        out[0] = h.t if h else -1.0

    out = np.zeros(1, np.float32)
    reach["cuda"](out, scene)
    assert out[0] == pytest.approx(4.0)


@pytest.mark.parametrize("backend", ["hip", "opencl"])
def test_a_backend_without_a_traversal_refuses_by_name(backend):
    from pygpgpu.kernel.decorator import _probe_backend

    if not _probe_backend(backend):
        pytest.skip(f"no {backend} device to ask")
    out = np.zeros(7, np.float32)
    with pytest.raises(SyntaxError, match=f"no {backend} implementation"):
        shoot[backend](out, _scene())


@kernel
def shoot_many(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i] = h.t if h else -1.0


def _rays(*points: "tuple[float, float, float]") -> np.ndarray:
    rays = np.zeros(len(points), dtype=F3)
    for index, point in enumerate(points):
        rays[index] = F3(*point)
    return rays


def test_python_reads_a_ray_from_a_float3_array():
    scene = _scene()
    out = np.zeros(3, np.float32)
    shoot_many["python"](out, scene,
                         _rays((0.25, 0.25, 1.0), (0.75, 0.10, 1.0), (5.0, 5.0, 1.0)),
                         _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0)))
    assert out[0] == pytest.approx(1.0)
    assert out[1] == pytest.approx(1.0)
    assert out[2] == pytest.approx(-1.0)     # a miss


def test_cuda_reads_a_ray_from_a_float3_array():
    from pygpgpu.kernel.decorator import _probe_backend

    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    scene = _scene()
    out = np.zeros(3, np.float32)
    shoot_many["cuda"](out, scene,
                       _rays((0.25, 0.25, 1.0), (0.75, 0.10, 1.0), (5.0, 5.0, 1.0)),
                       _rays((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0)))
    expected = [oracle.trace(scene, np.array(point), np.array([0.0, 0.0, -1.0])).t
                for point in ((0.25, 0.25, 1.0), (0.75, 0.10, 1.0), (5.0, 5.0, 1.0))]
    assert out[0] == pytest.approx(expected[0], abs=1e-5)
    assert out[1] == pytest.approx(expected[1], abs=1e-5)
    assert out[2] == pytest.approx(-1.0)     # the oracle's inf is this kernel's -1
