"""Zero-copy geometry: an adopted ``pygpgpu.numpy`` vertex buffer already resident on the
traversal device is used directly instead of pulled home and re-uploaded.

The conditions are narrow on purpose -- one triangle instance at the identity transform,
an adopted contiguous float32 buffer whose binding on that ``(backend, device)`` is
current -- and everything else falls back to the host flatten and stays correct. The
tests pin:

* when a scene's geometry IS resident device memory (``rt.device_geometry``);
* that a launch over such a scene never calls ``_ensure_host_bytes`` on the array, and
  the device traversal agrees with the oracle (CUDA linear and OptiX, HIP RT);
* that a host edit of the adopted array or a transform edit moves the geometry back to
  the flatten path, triggering a rebuild or refit, with the oracle still correct;
* that an array resident on a DIFFERENT device (or not resident at all, or non-contiguous)
  falls back to the host flatten safely.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel, rt, trace
from pygpgpu.rt import oracle
from pygpgpu.rt.device_geometry import scene_device_geometry

F3 = float3


@kernel
def shoot(out, scene):
    h = trace(scene, F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))
    if h:
        out[0] = h.t
        out[1] = float(h.prim_id)
        out[2] = float(h.uv[0])
        out[3] = h.normal[2]
        out[4] = 1.0
    else:
        out[4] = 0.0


def _soup(offset=(0.0, 0.0, 0.0)):
    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32)
    tri = tri + np.array(offset, np.float32)
    return np.ascontiguousarray(tri.reshape(3, 3))


def _resident(backend: str, device=None, offset=(0.0, 0.0, 0.0)):
    """A gnp copy of the unit triangle whose bytes are current on ``(backend, device)``."""
    import pygpgpu.numpy as gnp

    array = gnp.asarray(_soup(offset))
    target = backend if device is None else (backend, device)
    array.to_device(target, wait=True)
    return array


def _available(backend: str) -> bool:
    from pygpgpu.kernel.decorator import _probe_backend

    return bool(_probe_backend(backend))


def _device(backend: str):
    from pygpgpu.kernel.decorator import _resolve_device

    return _resolve_device(backend, None)[0]


def _oracle(scene: rt.Scene):
    hit = oracle.trace(scene, np.array([0.25, 0.25, 1.0]), np.array([0.0, 0.0, -1.0]))
    return [hit.t, float(hit.prim_id), float(hit.uv[0]), float(hit.normal[2])]


# ---------- the predicate: when IS the scene resident? ----------

def test_a_resident_adopted_buffer_names_its_device_geometry():
    if not _available("cuda"):
        pytest.skip("no cuda device")
    array = _resident("cuda")
    scene = rt.Scene([rt.Instance(rt.Triangles(array), id=3)])
    resident = scene_device_geometry(scene, "cuda", _device("cuda"))
    assert resident is not None
    assert resident.address != 0
    assert resident.triangle_count == 1
    assert resident.vertex_count == 3
    assert resident.indices is None
    # The resident address is the gnp binding's own buffer, not a copy: its id is the
    # same handle the array's binding carries.
    from pygpgpu.numpy._devices import target_of

    binding = array.resident_binding("cuda", _device("cuda"))
    assert binding is not None
    assert int(hash(binding)) == resident.address
    del target_of


def test_the_predicate_rejects_what_is_not_the_buffer_bytes():
    if not _available("cuda"):
        pytest.skip("no cuda device")
    device = _device("cuda")
    # Not a gnp array: the flatten copied it, so there is no device binding.
    plain = _soup()
    scene = rt.Scene([rt.Instance(rt.Triangles(plain))])
    assert scene_device_geometry(scene, "cuda", device) is None
    # A non-identity transform re-flattens on the host.
    array = _resident("cuda")
    moved = np.eye(4, dtype=np.float32)
    moved[2, 3] = -1.0
    scene = rt.Scene([rt.Instance(rt.Triangles(array), transform=moved)])
    assert scene_device_geometry(scene, "cuda", device) is None
    # Two instances re-flattens into a concatenation.
    two = rt.Scene([rt.Instance(rt.Triangles(array), id=0),
                    rt.Instance(rt.Triangles(array), id=1)])
    assert scene_device_geometry(two, "cuda", device) is None
    # An indexed geometry -- the device buffer names N vertices, the flatten's soup
    # names 3T -- is not the flatten's bytes (an index gather happens on the host).
    indices = np.zeros((1, 3), dtype=np.uint32)
    indexed = rt.Scene([rt.Instance(rt.Triangles(array, indices), id=0)])
    indexed_geometry = scene_device_geometry(indexed, "cuda", device)
    # The predicate answers the resident vertex buffer with its index rows, but an
    # indexed buffer is not a soup: the consumer asks for `indices is None` before
    # adopting it, since only a soup buffer's bytes are the world-space flatten.
    assert indexed_geometry is None or indexed_geometry.indices is not None
    # A primitives-only scene has no triangle buffer.
    class Dot(rt.Prim):
        def bounds(self):
            return np.zeros(3, np.float32) - 0.25, np.zeros(3, np.float32) + 0.25

        def intersect(self, ray):
            return None

        def any_hit(self, ray):
            return False

    prims = rt.Scene([rt.Instance([Dot()])])
    assert scene_device_geometry(prims, "cuda", device) is None


def test_an_array_not_resident_or_resident_elsewhere_has_no_device_geometry():
    if not _available("cuda") or not _available("hip"):
        pytest.skip("needs a cuda and a hip device")
    import pygpgpu.numpy as gnp

    array = gnp.asarray(_soup())
    scene = rt.Scene([rt.Instance(rt.Triangles(array), id=3)])
    # Never copied anywhere.
    assert scene_device_geometry(scene, "cuda", _device("cuda")) is None
    # Resident on hip only: not cuda's.
    array.to_device("hip", wait=True)
    assert scene_device_geometry(scene, "hip", _device("hip")) is not None
    assert scene_device_geometry(scene, "cuda", _device("cuda")) is None
    # After a host write the hip binding is stale until it is refreshed: the array's
    # bytes changed, so the device copy is no longer its newest content.
    array[2, 1] = 0.5
    assert scene_device_geometry(scene, "hip", _device("hip")) is None


def test_a_non_contiguous_gnp_array_is_copied_and_never_resident():
    if not _available("cuda"):
        pytest.skip("no cuda device")

    back = _resident("cuda")
    back.to_host(wait=True)
    # A non-contiguous view: Triangles copies it (its copy path), so no adoption.
    view = back.T
    assert not view.flags["C_CONTIGUOUS"]
    geometry = rt.Triangles(view)
    assert not geometry.vertices_adopted
    assert scene_device_geometry(rt.Scene([rt.Instance(geometry)]), "cuda",
                                 _device("cuda")) is None


# ---------- the launch: no host pull, same answer ----------

@pytest.mark.parametrize("backend", ("cuda", "hip"))
def test_a_resident_scene_traces_without_pulling_its_bytes_to_the_host(monkeypatch, backend):
    if not _available(backend):
        pytest.skip(f"no {backend} device")
    import pygpgpu.numpy as gnp

    array = _resident(backend)
    scene = rt.Scene([rt.Instance(rt.Triangles(array), id=3)])
    assert scene_device_geometry(scene, backend, _device(backend)) is not None

    # An _ensure_host_bytes that records the call: the device path must not ask for
    # the bytes. (The oracle below asks separately, with the patch removed.)
    calls = []
    from pygpgpu.numpy.ndarray import _host_state

    original = _host_state._HostStateMixin._ensure_host_bytes

    def recording(self):
        if self is array:
            calls.append("host")
        return original(self)

    monkeypatch.setattr(_host_state._HostStateMixin, "_ensure_host_bytes", recording)
    out = np.zeros(5, np.float32)
    shoot[backend](out, scene)
    # The kernel's own path must not have asked for host bytes. (The scene's
    # reconciliation reads the scene's facts -- counts, identity, epochs -- none of
    # which is a host-byte read; and gnp arrays reach the device through their own
    # buffers.)
    assert "host" not in calls, calls
    assert out[4] == 1.0
    monkeypatch.undo()
    expected = _oracle(scene)
    assert out[:4].tolist() == pytest.approx(expected, abs=1e-5)
    del gnp


def test_the_cuda_optix_path_builds_on_the_resident_buffer():
    if not _available("cuda"):
        pytest.skip("no cuda device")
    from pygpgpu.rt import optix_kernel, optix_tracer

    usable, reason = optix_tracer.available()
    if not usable:
        # Without the OptiX runtime the launch takes the linear CUDA fallback, which
        # builds no OptiX entry at all -- there is nothing for this check to inspect.
        pytest.skip(f"OptiX is unavailable: {reason}")

    # A unique scene identity (a newly allocated array) so the cached OptiX entry
    # this call creates was not built by another test: the entry's adopted-buffer
    # reference list names the resident buffer it was built on.
    array = _resident("cuda")
    scene = rt.Scene([rt.Instance(rt.Triangles(array), id=3)])
    resident = scene_device_geometry(scene, "cuda", _device("cuda"))
    assert resident is not None
    out = np.zeros(5, np.float32)
    shoot["cuda"](out, scene)
    assert out[4] == 1.0
    assert out[:4].tolist() == pytest.approx(_oracle(scene), abs=1e-5)
    entries = [entry for entry in optix_kernel._ENTRIES.values()
               if any(buffer is resident.buffer for buffer in entry.adopted)]
    assert entries, "the OptiX entry built for the scene did not adopt its resident buffer"
    # The entry holds the binding's buffer object itself: the device memory the
    # structure was built on is kept alive by that reference.
    assert any(entry.adopted for entry in entries)


@pytest.mark.parametrize("backend", ("cuda", "hip"))
def test_a_host_edit_after_a_resident_trace_triggers_a_rebuild_and_stays_correct(backend):
    if not _available(backend):
        pytest.skip(f"no {backend} device")
    array = _resident(backend)
    scene = rt.Scene([rt.Instance(rt.Triangles(array), id=3)])
    out = np.zeros(5, np.float32)
    shoot[backend](out, scene)
    assert out[0] == pytest.approx(1.0)
    # Rewrite the buffer through the array's own indexing: its epoch moves, the
    # binding goes stale, and the device geometry falls back to the flatten.
    array[2, 1] = 0.9
    assert scene_device_geometry(scene, backend, _device(backend)) is None
    out = np.zeros(5, np.float32)
    shoot[backend](out, scene)
    assert out[4] == 1.0
    expected = _oracle(scene)
    assert out[:4].tolist() == pytest.approx(expected, abs=1e-5)
    assert out[3] == pytest.approx(expected[3], abs=1e-5)


@pytest.mark.parametrize("backend", ("cuda", "hip"))
def test_a_transform_edit_refits_and_the_oracle_sees_the_move(backend):
    if not _available(backend):
        pytest.skip(f"no {backend} device")
    array = _resident(backend)
    instance = rt.Instance(rt.Triangles(array), id=3)
    scene = rt.Scene([instance])
    out = np.zeros(5, np.float32)
    shoot[backend](out, scene)
    assert out[0] == pytest.approx(1.0)
    moved = np.eye(4, dtype=np.float32)
    moved[2, 3] = -2.0
    instance.transform = moved
    assert scene_device_geometry(scene, backend, _device(backend)) is None
    out = np.zeros(5, np.float32)
    shoot[backend](out, scene)
    assert out[0] == pytest.approx(3.0)
    assert out[:4].tolist() == pytest.approx(_oracle(scene), abs=1e-5)


def test_the_oracle_reads_the_latest_bytes_of_a_resident_array():
    if not _available("cuda"):
        pytest.skip("no cuda device")
    array = _resident("cuda")
    scene = rt.Scene([rt.Instance(rt.Triangles(array), id=3)])
    first = _oracle(scene)
    assert first[0] == pytest.approx(1.0)
    # A device write (a kernel writing the array's own buffer) bumps the family
    # epoch; the oracle must pull the newest bytes, not read its stale host copy.
    from pygpgpu import kernel as kdec

    @kdec
    def touch(out, data):
        for i in range(data.shape[0]):
            # Widen the triangle towards the ray at (0.25, 0.25): rows 0..2 are the
            # triangle's vertices; rows 3..5 are the second triangle's (a copy).
            data[1, 0] = 2.0
            data[1, 1] = 2.0
            out[i] = 1.0

    flags = np.zeros(3, np.float32)
    touch["cuda"](flags, array)
    # The launch's upload has left the cuda binding stale (the family epoch moved):
    # the predicate answers None until the array is copied again, and the oracle
    # still reads the newest bytes (pulled from the device).
    moved = _oracle(scene)
    assert moved[0] == pytest.approx(1.0)
    assert moved[2] == pytest.approx(0.125, abs=1e-4)
