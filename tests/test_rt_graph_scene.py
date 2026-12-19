"""A ``@graph`` whose node kernels trace an ``rt.Scene``.

The graph body stays ordinary Python whose statements are kernel launches; the traversal
runs inside a node kernel that takes the scene as a parameter. Every backend keeps the
launch-time contract: the scene is reconciled (rebuild / refit) before every graph call
and flattened into the node's device parameters; the executor cache keys the scene by
what a graph freezes about it (triangle and primitive counts, primitive classes), so a
changed scene never reuses a stale instantiation; and the backends without a traversal
refuse the scene node by name (OpenCL traversal; Metal's graph executor has no scene
binding yet). On CUDA a node runs the linear kernel -- ``optixLaunch`` cannot be
captured by a CUDA graph -- and says so on the node.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, graph, kernel, rt, trace, trace_any
from pygpgpu.graph import selection

F3 = float3
TRACING_DEVICE_BACKENDS = ("cuda", "hip", "metal")


# ---------- the kernels and graphs under test ----------

@kernel
def shade(out, scene, ro, rd):
    for i in range(out.shape[0]):
        h = trace(scene, ro[i], rd[i])
        out[i] = h.t if h else -1.0


@kernel
def block(out, scene, ro, rd):
    for i in range(out.shape[0]):
        out[i] = 1.0 if trace_any(scene, ro[i], rd[i]) else 0.0


@kernel
def shade_direct(out, scene, ro, rd):
    for i in range(out.shape[0]):
        ray = rt.Ray(ro[i], rd[i])
        h = scene.trace(ray)
        out[i] = h.t if h else -1.0


@kernel
def shade_any(out, scene, ro, rd):
    for i in range(out.shape[0]):
        ray = rt.Ray(ro[i], rd[i])
        out[i] = 1.0 if scene.trace_any(ray) else 0.0


@graph
def trace_graph(out, scene, ro, rd):
    shade(out, scene, ro, rd)


@graph
def trace_graph_two(out, blocked, scene, ro, rd):
    # Two readers of one scene: both touch it, neither writes it, so no ordering
    # between them is needed (an audit that counted the scene as written would
    # refuse this body for a missing dependence).
    shade(out, scene, ro, rd)
    block(blocked, scene, ro, rd)


@graph
def trace_graph_direct(out, scene, ro, rd):
    shade_direct(out, scene, ro, rd)


@graph
def trace_graph_any(out, scene, ro, rd):
    shade_any(out, scene, ro, rd)


@graph
def trace_graph_writes_first(scene, out, ro, rd):
    # A writer BEFORE a reader of one array: the audit orders the pair, and the
    # scene (never written) takes no part in the ordering.
    fill_then_trace(scene, out, ro, rd)


@kernel
def fill_then_trace(scene, out, ro, rd):
    for i in range(out.shape[0]):
        h = trace(scene, ro[i], rd[i])
        out[i] = h.t if h else -1.0


@kernel
def write_out(out, ro):
    for i in range(out.shape[0]):
        out[i] = 7.0


@graph
def write_then_read(out, scene, ro, rd):
    write_out(out, ro)
    shade(out, scene, ro, rd)


@kernel
def invalidate_out(out):
    for i in range(out.shape[0]):
        out[i] = 0.0


@graph
def read_then_write(out, blocked, scene, ro, rd):
    # `blocked` is READ by `block` and WRITTEN by `invalidate_out` after it, with a
    # free limb that joins later: the audit must refuse the unordered pair.
    a = block.launch(blocked, scene, ro, rd)
    b = invalidate_out.launch(blocked)
    b.wait()
    a.wait()


# ---------- fixtures ----------

def _soup(offset=(0.0, 0.0, 0.0)):
    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32)
    tri = tri + np.array(offset, np.float32)
    return np.ascontiguousarray(tri.reshape(3, 3))


def _scene(instance_id=3, offset=(0.0, 0.0, 0.0)):
    return rt.Scene([rt.Instance(rt.Triangles(_soup(offset)), id=instance_id)])


def _rays(count=8):
    ro = np.zeros((count,), dtype=F3)
    rd = np.zeros((count,), dtype=F3)
    for i in range(count):
        x = (i + 0.5) / count
        ro[i] = F3(float(x), float(x), 1.0)
        rd[i] = F3(0.0, 0.0, -1.0)
    return ro, rd


def _device_available(backend: str) -> bool:
    from pygpgpu.kernel.decorator import _probe_backend

    return bool(_probe_backend(backend))


def _skip_unavailable(backend: str) -> None:
    if backend in TRACING_DEVICE_BACKENDS and not _device_available(backend):
        pytest.skip(f"no {backend} device")
    if backend == "metal":
        from pygpgpu.rt import metal_scene

        usable, reason = metal_scene.available()
        if not usable:
            pytest.skip(f"metal ray tracing unavailable: {reason}")


# ---------- the image before running: what each backend refuses ----------

def test_direct_trace_in_a_graph_body_is_refused_at_its_statement():
    @graph
    def direct(out, scene):
        h = trace(scene, F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))
        out[0] = h.t

    with pytest.raises(SyntaxError) as caught:
        direct["python"](np.zeros(1, np.float32), _scene())
    message = str(caught.value)
    assert "cannot call 'trace'" in message
    assert "node kernel" in message
    assert "line" in message


def test_a_direct_trace_any_expression_statement_names_the_helper():
    @graph
    def direct(out, scene):
        trace_any(scene, F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))
        out[0] = 1.0

    with pytest.raises(SyntaxError) as caught:
        direct["python"](np.zeros(1, np.float32), _scene())
    assert "trace_any" in str(caught.value)


def test_a_scene_method_trace_in_the_graph_body_is_refused():
    @graph
    def direct(out, scene):
        scene.trace(F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))

    with pytest.raises(SyntaxError) as caught:
        direct["python"](np.zeros(1, np.float32), _scene())
    assert "scene.trace" in str(caught.value)


def test_graph_and_kernel_surface_still_accept_the_scene_parameter():
    # A scene is a legal graph parameter and a legal node argument; the plan builds
    # on the oracle without any device.
    out = np.zeros(4, np.float32)
    ro, rd = _rays(4)
    scene = _scene()
    trace_graph["python"](out, scene, ro, rd)
    assert out[0] == pytest.approx(1.0)


# ---------- the oracle ----------

def test_the_python_backend_runs_the_tracing_node_through_the_oracle():
    out = np.zeros(8, np.float32)
    blocked = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    scene = _scene()
    trace_graph["python"](out, scene, ro, rd)
    assert out[0] == pytest.approx(1.0)
    assert out[4] == pytest.approx(-1.0)            # the ray misses the triangle
    trace_graph_two["python"](out, blocked, scene, ro, rd)
    assert blocked[:4].tolist() == [1.0] * 4
    assert blocked[4:].tolist() == [0.0] * 4


def test_the_python_backend_keeps_the_scene_across_moved_and_dirty_calls():
    out = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    scene = _scene()
    trace_graph["python"](out, scene, ro, rd)
    assert out[0] == pytest.approx(1.0)
    moved = np.eye(4, dtype=np.float32)
    moved[2, 3] = -2.0
    scene.instances[0].transform = moved
    trace_graph["python"](out, scene, ro, rd)
    assert out[0] == pytest.approx(3.0)
    # A geometry edit (the adopted or copied buffer rewritten) rebuilds the oracle's
    # view of the scene on the next call.
    vertices = scene.instances[0].geometry.vertices
    vertices[2] = (0.0, 0.9, 0.0)
    trace_graph["python"](out, scene, ro, rd)
    assert out[0] == pytest.approx(3.0)


def test_ray_and_scene_method_spellings_run_inside_a_tracing_node():
    out = np.zeros(4, np.float32)
    blocked = np.zeros(4, np.float32)
    ro, rd = _rays(4)
    scene = _scene()
    trace_graph_direct["python"](out, scene, ro, rd)
    assert out[0] == pytest.approx(1.0)
    trace_graph_any["python"](blocked, scene, ro, rd)
    assert blocked[:2].tolist() == [1.0, 1.0]


# ---------- the audit: a scene is read, never written ----------

def test_two_nodes_reading_one_scene_need_no_ordering():
    out = np.zeros(8, np.float32)
    blocked = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    scene = _scene()
    trace_graph_two["python"](out, blocked, scene, ro, rd)
    assert blocked[0] == 1.0


def test_a_plain_array_still_gets_the_dependence_audit():
    out = np.zeros(8, np.float32)
    blocked = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    scene = _scene()
    with pytest.raises(SyntaxError) as caught:
        read_then_write["python"](out, blocked, scene, ro, rd)
    message = str(caught.value)
    assert "'block'" in message and "'invalidate_out'" in message
    assert "blocked" in message


def test_a_declared_order_before_a_scene_reader_audits_cleanly():
    out = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    scene = _scene()
    write_then_read["python"](out, scene, ro, rd)
    assert out[0] == pytest.approx(1.0)


# ---------- the executor cache keys a scene by what a graph freezes ----------

def test_the_scene_signature_changes_with_counts_and_primitives():
    one = _scene()
    two = rt.Scene([rt.Instance(rt.Triangles(_soup()), id=0),
                    rt.Instance(rt.Triangles(_soup((2.0, 0.0, 0.0))), id=1)])
    first = selection._signature_of((one,), "cuda")
    second = selection._signature_of((two,), "cuda")
    assert first != second
    assert "triangles=1" in first and "triangles=2" in second
    assert "prims=0" in first

    class Dot(rt.Prim):
        def __init__(self, center):
            self.center = np.asarray(center, np.float32)

        def bounds(self):
            return self.center - 0.25, self.center + 0.25

        def intersect(self, ray):
            return None

        def any_hit(self, ray):
            return False

    prims = rt.Scene([rt.Instance([Dot((0.0, 0.0, 0.0))])])
    prim_signature = selection._signature_of((prims,), "cuda")
    assert prim_signature != first
    assert "prims=1" in prim_signature


def test_an_edited_callback_class_moves_the_scene_signature():
    class Dot(rt.Prim):
        def bounds(self):
            return np.zeros(3, np.float32) - 0.25, np.zeros(3, np.float32) + 0.25

        def intersect(self, ray):
            return None

        def any_hit(self, ray):
            return False

    prims = rt.Scene([rt.Instance([Dot()])])
    first = selection._signature_of((prims,), "cuda")
    from pygpgpu.rt import prim_pack

    original = prim_pack._source_digest
    try:
        prim_pack._source_digest = lambda func: "moved-callback-source"  # type: ignore[assignment]
        moved = selection._signature_of((prims,), "cuda")
    finally:
        prim_pack._source_digest = original
    assert first != moved


def test_the_scene_signature_ignores_what_a_call_refreshes():
    scene = _scene()
    before = selection._signature_of((scene,), "cuda")
    scene.instances[0].transform = np.eye(4, dtype=np.float32) * 2.0
    scene.instances[0].id = 9
    after = selection._signature_of((scene,), "cuda")
    assert before == after


def test_a_changed_scene_invalidates_the_executor_cache():
    if not _device_available("cuda"):
        pytest.skip("no cuda device")
    out = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    one = _scene()
    trace_graph["cuda"](out, one, ro, rd)
    first_keys = set(trace_graph._executors)
    two = rt.Scene([rt.Instance(rt.Triangles(_soup()), id=0),
                    rt.Instance(rt.Triangles(_soup((3.0, 0.0, 0.0))), id=1)])
    trace_graph["cuda"](out, two, ro, rd)
    assert len(trace_graph._executors) == len(first_keys) + 1
    assert out[0] == pytest.approx(1.0)


# ---------- the device backends ----------

@pytest.mark.parametrize("backend", ("python", "cuda", "hip", "metal"))
def test_every_available_backend_runs_the_tracing_node_against_the_oracle(backend):
    _skip_unavailable(backend)
    out = np.zeros(8, np.float32)
    reference = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    scene = _scene()
    trace_graph[backend](out, scene, ro, rd)
    trace_graph["python"](reference, scene, ro, rd)
    np.testing.assert_allclose(out, reference, atol=1e-4)
    assert out[0] == pytest.approx(1.0)


@pytest.mark.parametrize("backend", ("cuda", "hip", "metal"))
def test_a_moved_or_host_edited_scene_reconciles_before_each_graph_call(backend):
    _skip_unavailable(backend)
    out = np.zeros(8, np.float32)
    reference = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    scene = _scene()
    trace_graph[backend](out, scene, ro, rd)
    assert out[0] == pytest.approx(1.0)
    moved = np.eye(4, dtype=np.float32)
    moved[2, 3] = -2.0
    scene.instances[0].transform = moved
    trace_graph[backend](out, scene, ro, rd)
    trace_graph["python"](reference, scene, ro, rd)
    np.testing.assert_allclose(out, reference, atol=1e-4)
    assert out[0] == pytest.approx(3.0)


@pytest.mark.parametrize("backend", ("cuda", "hip", "metal"))
def test_two_tracing_nodes_in_one_graph_share_the_scene(backend):
    _skip_unavailable(backend)
    out = np.zeros(8, np.float32)
    blocked = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    trace_graph_two[backend](out, blocked, _scene(), ro, rd)
    assert out[0] == pytest.approx(1.0)
    assert blocked[:4].tolist() == [1.0] * 4
    assert blocked[4:].tolist() == [0.0] * 4


@pytest.mark.parametrize("backend", ("cuda", "hip", "metal"))
def test_a_tracing_node_waits_for_a_declared_order(backend):
    _skip_unavailable(backend)
    out = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    write_then_read[backend](out, _scene(), ro, rd)
    assert out[0] == pytest.approx(1.0)


@pytest.mark.parametrize("backend", ("cuda", "hip"))
def test_scene_methods_and_ray_records_work_in_a_device_node(backend):
    _skip_unavailable(backend)
    out = np.zeros(4, np.float32)
    blocked = np.zeros(4, np.float32)
    ro, rd = _rays(4)
    scene = _scene()
    trace_graph_direct[backend](out, scene, ro, rd)
    assert out[0] == pytest.approx(1.0)
    trace_graph_any[backend](blocked, scene, ro, rd)
    assert blocked[:2].tolist() == [1.0, 1.0]


def test_cuda_graph_nodes_record_the_linear_traversal_not_optix():
    if not _device_available("cuda"):
        pytest.skip("no cuda device")

    @graph
    def own_trace_graph(out, scene, ro, rd):
        shade(out, scene, ro, rd)

    out = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    own_trace_graph["cuda"](out, _scene(), ro, rd)
    node = own_trace_graph._plan.nodes[0]
    assert node.rt_path == "linear"
    assert "optixLaunch cannot be captured" in node.optix_reason
    # The compiled entry still carries the OptiX lowering for a plain call; the
    # graph selected the linear `__global__` kernel from it.
    entry = None
    for key, cached in node.kernel._cache.items():
        if key.startswith("cuda|") and cached[0] is node.device_kernel:
            entry = cached
    assert entry is not None
    assert entry[8].get("optix_enabled") in (True, False)


# ---------- the named refusals ----------

def test_opencl_refuses_a_tracing_node_by_name():
    if not _device_available("opencl"):
        pytest.skip("no opencl device")
    out = np.zeros(8, np.float32)
    ro, rd = _rays(8)
    with pytest.raises(NotImplementedError) as caught:
        trace_graph["opencl"](out, _scene(), ro, rd)
    message = str(caught.value)
    assert "opencl" in message
    assert "no ray traversal" in message
    assert "python" in message


def test_metal_refuses_a_scene_node_with_the_executor_reason():
    # The Metal graph executor binds arguments positionally and has no route for a
    # scene's flattened parameters and acceleration-structure handle: refused
    # before anything compiles, with the reason (hardware-free).
    from pygpgpu.graph.scene_node import refuse_and_name_scene_node

    @graph
    def metal_scene_graph(out, scene, ro, rd):
        shade(out, scene, ro, rd)

    vec = np.dtype([("x", np.float32), ("y", np.float32), ("z", np.float32)])
    bound = (np.zeros(8, np.float32), _scene(), np.zeros(8, vec), np.zeros(8, vec))
    plan = metal_scene_graph._plan_for(bound)
    node = plan.nodes[0]
    with pytest.raises(NotImplementedError) as caught:
        refuse_and_name_scene_node("metal", node, {"scene": 1}, tuple(bound), ["metal:0"])
    assert "metal graph executor cannot bind a scene" in str(caught.value)


def test_a_scene_arg_that_is_not_a_scene_is_still_refused_as_a_plain_object():
    @graph
    def fresh_trace(out, scene, ro, rd):
        shade(out, scene, ro, rd)

    out = np.zeros(8, np.float32)
    ro, rd = _rays(8)

    class Foreign:
        pass

    with pytest.raises(ValueError) as caught:
        fresh_trace["python"](out, Foreign(), ro, rd)
    assert "python object cannot be a node argument" in str(caught.value)
