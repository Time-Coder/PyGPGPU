"""A handwritten ``kernel_import`` source using the unified ray-tracing layer.

A ``.cu`` / ``.hip`` / ``.cl`` source has no Python AST, so the scene is flattened on
the HOST by the same function a ``@kernel`` launch uses: the source declares a scene
``scene`` as the flattened device parameters the traversal helper reads --
``_rt_vertices_scene``, ``_rt_indices_scene``, ``_rt_instances_scene``,
``_rt_count_scene`` (plus ``_rt_handle_scene`` on HIP and Metal) -- and calls the
helper (``__pygpgpu_rt_trace`` on CUDA, ``__pygpgpu_rt_trace_hiprt`` on HIP). The
Python wrapper expands a single ``rt.Scene`` argument into those parameters, validates
the scene at the declaration boundary (surface arguments go through the backend's own
dtype check; custom ``rt.Prim`` scenes are refused by name), and publishes a stub and
a signature spelled ``(out, scene: Scene, ...)``. OpenCL is refused by name.
"""
from __future__ import annotations

import sys
import textwrap

import numpy as np
import pytest

from pygpgpu import kernel_import, rt

CUDA_SOURCE = textwrap.dedent("""
    struct Hit { float hit; float t; float position[3]; float normal[3];
                 unsigned int prim_id; float uv[2]; unsigned int inst_id; };
    __global__ void shoot(float* out, const float* _rt_vertices_scene,
                          const unsigned int* _rt_indices_scene,
                          const unsigned int* _rt_instances_scene,
                          int _rt_count_scene)
    {
        unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= 1) return;
        struct Hit h;
        h.hit = 0.0f; h.t = 1.0f / 0.0f; h.prim_id = 0xFFFFFFFFu; h.inst_id = 0xFFFFFFFFu;
        h.position[0] = 0.0f; h.position[1] = 0.0f; h.position[2] = 0.0f;
        h.normal[0] = 0.0f; h.normal[1] = 0.0f; h.normal[2] = 0.0f;
        h.uv[0] = 0.0f; h.uv[1] = 0.0f;
        if (__pygpgpu_rt_trace(_rt_vertices_scene, _rt_indices_scene,
                               _rt_instances_scene, _rt_count_scene,
                               0.25f, 0.25f, 1.0f, 0.0f, 0.0f, -1.0f,
                               1e-3f, 3.402823466e+38f, 0,
                               &h.t, h.position, h.normal, h.uv, &h.prim_id, &h.inst_id))
        {
            h.hit = 1.0f;
        }
        out[0] = h.t; out[1] = (float)h.prim_id; out[2] = (float)h.inst_id;
        out[3] = h.uv[0]; out[4] = h.normal[2]; out[5] = h.hit;
    }
""").strip() + "\n"

HIP_SOURCE = textwrap.dedent("""
    struct Hit { float hit; float t; float position[3]; float normal[3];
                 unsigned int prim_id; float uv[2]; unsigned int inst_id; };
    __global__ void shoot(float* out, const float* _rt_vertices_scene,
                          const unsigned int* _rt_indices_scene,
                          const unsigned int* _rt_instances_scene,
                          int _rt_count_scene, unsigned long long _rt_handle_scene)
    {
        unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= 1) return;
        struct Hit h;
        h.hit = 0.0f; h.t = 1.0f / 0.0f; h.prim_id = 0xFFFFFFFFu; h.inst_id = 0xFFFFFFFFu;
        h.position[0] = 0.0f; h.position[1] = 0.0f; h.position[2] = 0.0f;
        h.normal[0] = 0.0f; h.normal[1] = 0.0f; h.normal[2] = 0.0f;
        h.uv[0] = 0.0f; h.uv[1] = 0.0f;
        if (__pygpgpu_rt_trace_hiprt((hiprtScene)_rt_handle_scene, _rt_instances_scene,
                                     0.25f, 0.25f, 1.0f, 0.0f, 0.0f, -1.0f,
                                     1e-3f, 3.402823466e+38f, 0,
                                     &h.t, h.position, h.normal, h.uv, &h.prim_id, &h.inst_id))
        {
            h.hit = 1.0f;
        }
        out[0] = h.t; out[1] = (float)h.prim_id; out[2] = (float)h.inst_id;
        out[3] = h.uv[0]; out[4] = h.normal[2]; out[5] = h.hit;
    }
""").strip() + "\n"

OPENCL_SOURCE = textwrap.dedent("""
    __kernel void shoot(__global float* out, __global const float* _rt_vertices_scene,
                        __global const uint* _rt_indices_scene,
                        __global const uint* _rt_instances_scene, int _rt_count_scene)
    {
        if (get_global_id(0) >= 1) return;
        out[0] = 1.0f;
    }
""").strip() + "\n"


@pytest.fixture(scope="module")
def handwritten(tmp_path_factory):
    directory = tmp_path_factory.mktemp("rt_handwritten")
    (directory / "rayk.cu").write_text(CUDA_SOURCE)
    (directory / "rayk.hip").write_text(HIP_SOURCE)
    (directory / "rayk.cl").write_text(OPENCL_SOURCE)
    sys.path.insert(0, str(directory))
    kernel_import.install()
    try:
        import rayk
        yield rayk, directory
    finally:
        kernel_import.uninstall()
        try:
            sys.path.remove(str(directory))
        except ValueError:
            pass
        sys.modules.pop("rayk", None)


def _scene(instance_id=3, offset=(0.0, 0.0, 0.0)):
    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32)
    tri = tri + np.array(offset, np.float32)
    tri = np.ascontiguousarray(tri.reshape(3, 3))
    return rt.Scene([rt.Instance(rt.Triangles(tri), id=instance_id)])


def _available(backend):
    from pygpgpu.kernel.decorator import _probe_backend

    return bool(_probe_backend(backend))


def _skip(backend):
    if not _available(backend):
        pytest.skip(f"no {backend} device")


# ---------- the declaration, the stub, and the boundary ----------

def test_the_scene_param_is_declared_as_the_flattened_device_parameters(handwritten):
    rayk, _directory = handwritten
    cuda = dict(rayk.shoot.declarations()["cuda"])
    assert cuda["_rt_vertices_scene"] == "float*"
    assert cuda["_rt_indices_scene"] == "uint*"
    assert cuda["_rt_instances_scene"] == "uint*"
    assert cuda["_rt_count_scene"] == "int"
    hip = dict(rayk.shoot.declarations()["hip"])
    assert hip["_rt_handle_scene"] == "ulong"


def test_the_stub_spells_the_scene_parameter_as_one_typed_argument(handwritten):
    rayk, directory = handwritten
    stub = (directory / "rayk.pyi").read_text()
    assert "from pygpgpu.rt import Scene" in stub
    assert "def __call__(self, out: NDArray[np.float32], scene: Scene)->None" in stub
    assert "def launch(self, out: NDArray[np.float32], scene: Scene)->Future" in stub
    assert "_rt_vertices_scene" not in stub
    assert "_rt_handle_scene" not in stub


def test_a_partial_scene_declaration_is_refused_at_import(tmp_path):
    (tmp_path / "partial_cl.cu").write_text(textwrap.dedent("""
        __global__ void shoot(float* out, const float* _rt_vertices_scene) {
            out[0] = 1.0f;
        }
    """).strip() + "\n")
    sys.path.insert(0, str(tmp_path))
    kernel_import.install()
    try:
        sys.modules.pop("partial_cl", None)
        with pytest.raises(SyntaxError) as caught:
            importlib_import("partial_cl")
        message = str(caught.value)
        assert "_rt_indices_scene" in message
        assert "_rt_count_scene" in message
    finally:
        kernel_import.uninstall()
        sys.path.remove(str(tmp_path))


def importlib_import(name):
    import importlib

    return importlib.import_module(name)


def test_a_wrong_scene_argument_type_is_refused_before_launch(handwritten):
    rayk, _directory = handwritten
    out = np.zeros(6, np.float32)
    with pytest.raises(TypeError) as caught:
        rayk.shoot["cuda"](out, np.zeros(3, np.float32))
    # A non-Scene there reaches the backend's own arity check (the expansion maps
    # one Scene onto the flattened parameters); a bare call also names the declaration.
    message = str(caught.value)
    assert "_rt_indices_scene" in message or "declaration" in message
    with pytest.raises(TypeError):
        rayk.shoot(out, np.zeros(3, np.float32))


def test_a_scene_with_custom_primitives_is_refused_by_name(handwritten):
    rayk, _directory = handwritten

    class Dot(rt.Prim):
        def bounds(self):
            return np.zeros(3, np.float32) - 0.25, np.zeros(3, np.float32) + 0.25

        def intersect(self, ray):
            return None

        def any_hit(self, ray):
            return False

    prim_scene = rt.Scene([rt.Instance([Dot()])])
    out = np.zeros(6, np.float32)
    with pytest.raises(NotImplementedError) as caught:
        rayk.shoot["cuda"](out, prim_scene)
    message = str(caught.value)
    assert "rt.Prim" in message
    assert "triangle scene" in message
    # The refusal happens before any reconciliation: the scene's own state for the
    # device was never touched.
    from pygpgpu.kernel.decorator import _resolve_device

    device, _key = _resolve_device("cuda", None)
    assert prim_scene.reconcile("cuda", device).value == "rebuild"
    assert prim_scene.prim_pack("cuda", device) is None


def test_opencl_refuses_a_traversing_handwritten_kernel_by_name(handwritten):
    rayk, _directory = handwritten
    if not _available("opencl"):
        pytest.skip("no opencl device")
    out = np.zeros(6, np.float32)
    with pytest.raises(NotImplementedError) as caught:
        rayk.shoot["opencl"](out, _scene())
    message = str(caught.value)
    assert "opencl" in message
    assert "no ray tracing implementation" in message
    assert "python" in message


# ---------- the device paths ----------

@pytest.mark.parametrize("backend", ("cuda", "hip"))
def test_a_handwritten_cuda_and_hip_tracing_kernel_matches_the_oracle(handwritten, backend):
    rayk, _directory = handwritten
    _skip(backend)
    out = np.zeros(6, np.float32)
    rayk.shoot[backend](out, _scene())
    hit = rt.Scene([rt.Instance(rt.Triangles(_scene().instances[0].geometry.vertices), id=3)])
    from pygpgpu.rt import oracle

    expected = oracle.trace(hit, np.array([0.25, 0.25, 1.0]), np.array([0.0, 0.0, -1.0]))
    assert out[5] == 1.0
    assert out[0] == pytest.approx(expected.t, abs=1e-5)
    assert out[1] == pytest.approx(float(expected.prim_id))
    assert out[2] == pytest.approx(float(expected.inst_id))
    assert out[3] == pytest.approx(float(expected.uv[0]), abs=1e-5)
    assert out[4] == pytest.approx(float(expected.normal[2]), abs=1e-5)


@pytest.mark.parametrize("backend", ("cuda", "hip"))
def test_a_handwritten_kernel_reconciles_a_moved_scene_every_call(handwritten, backend):
    rayk, _directory = handwritten
    _skip(backend)
    scene = _scene()
    out = np.zeros(6, np.float32)
    rayk.shoot[backend](out, scene)
    assert out[0] == pytest.approx(1.0)
    moved = np.eye(4, dtype=np.float32)
    moved[2, 3] = -2.0
    scene.instances[0].transform = moved
    rayk.shoot[backend](out, scene)
    assert out[0] == pytest.approx(3.0)
    assert out[5] == 1.0


def test_a_handwritten_kernel_can_be_called_with_a_keyword_scene(handwritten):
    rayk, _directory = handwritten
    _skip("cuda")
    out = np.zeros(6, np.float32)
    rayk.shoot["cuda"](out, scene=_scene())
    assert out[0] == pytest.approx(1.0)
