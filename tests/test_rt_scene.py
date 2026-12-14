"""The host-side scene model: ownership, validation, and the three reconciliation tiers.

Nothing here needs a device: a scene's facts are read from ordinary python objects, and the
reconciliation is a pure decision over them. The device half of a launch consumes the same
facts, which is why this file can pin the contract on a GPU-less runner.
"""
from __future__ import annotations

import numpy as np
import pytest

import pygpgpu.numpy as gnp
from pygpgpu import rt


# ---------- fixtures ----------

def _triangle() -> "tuple[np.ndarray, np.ndarray]":
    return rt.samples.unit_triangle()


def _square() -> "tuple[np.ndarray, np.ndarray]":
    # Two triangles over four unique vertices, so a transposed buffer keeps shape (N, 3)
    # and the case under test stays the ownership rule rather than the shape check.
    return rt.samples.quad()


# ---------- Triangles: the adopt-or-copy rule ----------

def test_a_contiguous_gnp_array_is_adopted_not_copied():
    vertices, indices = _triangle()
    owned = gnp.array(vertices, dtype=np.float32)
    owned_idx = gnp.array(indices, dtype=np.uint32)
    tri = rt.Triangles(owned, owned_idx)
    assert tri.vertices is owned
    assert tri.indices is owned_idx
    assert tri.vertices_adopted and tri.indices_adopted


def test_a_plain_numpy_array_is_copied_and_writes_do_not_reach_the_scene():
    vertices, indices = _triangle()
    tri = rt.Triangles(vertices, indices)
    assert not tri.vertices_adopted
    assert tri.vertices is not vertices
    before = float(tri.vertices[0, 0])
    vertices[0, 0] = 99.0
    assert float(tri.vertices[0, 0]) == before


def test_a_float64_array_is_refused_with_the_astype_spelling():
    vertices, indices = _triangle()
    with pytest.raises(ValueError) as failure:
        rt.Triangles(vertices.astype(np.float64), indices)
    assert "astype(np.float32)" in str(failure.value)


def test_a_non_contiguous_gnp_array_falls_back_to_the_copy_path():
    # A transposed gnp array is not a window we can hand to a builder; copying it keeps
    # the caller's writes from silently reaching (or missing) the scene. A square grid
    # transposes to another (N, 3) buffer, so the case stays the ownership rule.
    grid = np.arange(9, dtype=np.float32).reshape(3, 3)
    owned = gnp.array(grid, dtype=np.float32)
    assert not owned.T.flags["C_CONTIGUOUS"]
    tri = rt.Triangles(owned.T)
    assert not tri.vertices_adopted
    assert tri.vertices.flags["C_CONTIGUOUS"]
    assert np.array_equal(np.asarray(tri.vertices), grid.T)


def test_a_plain_numpy_strided_view_is_copied_contiguous():
    vertices, _indices = _square()
    tri = rt.Triangles(vertices[::2])
    assert tri.vertices.flags["C_CONTIGUOUS"]
    assert tri.vertex_count == vertices[::2].shape[0]


def test_wrong_shapes_and_empty_geometry_are_refused():
    vertices, indices = _triangle()
    with pytest.raises(ValueError, match=r"shape \(N, 3\)"):
        rt.Triangles(vertices[:, :2], indices)
    with pytest.raises(ValueError, match="is empty"):
        rt.Triangles(np.zeros((0, 3), np.float32), indices)
    with pytest.raises(ValueError, match="vertex"):
        rt.Triangles(np.zeros((3, 3), np.float32), np.array([[0, 1, 9]], np.uint32))


def test_reassigning_vertices_revalidates_and_switches_ownership():
    vertices, indices = _triangle()
    tri = rt.Triangles(vertices, indices)
    owned = gnp.zeros((3, 3), gnp.float32)
    owned[:] = vertices
    tri.vertices = owned
    assert tri.vertices_adopted and tri.vertices is owned
    with pytest.raises(ValueError, match=r"astype\(np\.float32\)"):
        tri.vertices = vertices.astype(np.float64)


def test_triangle_counts_follow_the_index_buffer():
    vertices, indices = _square()
    assert rt.Triangles(vertices, indices).triangle_count == indices.shape[0]
    soup = rt.Triangles(vertices)
    assert soup.triangle_count == vertices.shape[0] // 3


# ---------- Instance ----------

def test_the_transform_is_snapshotted():
    vertices, indices = _triangle()
    matrix = np.eye(4, dtype=np.float64)
    instance = rt.Instance(rt.Triangles(vertices, indices), matrix)
    matrix[0, 3] = 7.0
    assert float(instance.transform[0, 3]) == 0.0
    assert instance.transform.dtype == np.float32


def test_a_non_4x4_transform_and_out_of_range_ids_are_refused():
    vertices, indices = _triangle()
    geometry = rt.Triangles(vertices, indices)
    with pytest.raises(ValueError, match=r"4x4"):
        rt.Instance(geometry, np.eye(3))
    with pytest.raises(ValueError, match="uint32"):
        rt.Instance(geometry, id=-1)
    with pytest.raises(ValueError, match="0xFFFFFFFF"):
        rt.Instance(geometry, id=0xFFFFFFFF)
    with pytest.raises(ValueError, match="mask"):
        rt.Instance(geometry, mask=256)


def test_an_instance_id_defaults_to_its_position():
    vertices, indices = _triangle()
    geometry = rt.Triangles(vertices, indices)
    scene = rt.Scene([rt.Instance(geometry), rt.Instance(geometry, id=5)])
    assert scene.instance_ids() == [0, 5]


def test_assigning_a_transform_moves_only_the_transform_version():
    vertices, indices = _triangle()
    instance = rt.Instance(rt.Triangles(vertices, indices))
    before = instance.transform_version
    instance.transform = np.eye(4)
    assert instance.transform_version == before + 1


# ---------- Scene: the three reconciliation tiers ----------

def _reconciled_scene() -> "tuple[rt.Scene, np.ndarray, np.ndarray]":
    vertices, indices = _triangle()
    owned = gnp.array(vertices, dtype=np.float32)
    geometry = rt.Triangles(owned, indices)
    scene = rt.Scene([rt.Instance(geometry)])
    assert scene.reconcile("python", None) is rt.Action.REBUILD
    scene.reconciled("python", None)
    return scene, owned, vertices


def test_the_first_launch_is_the_build():
    scene, _, _ = _reconciled_scene()
    fresh = rt.Scene(scene.instances)
    assert fresh.reconcile("python", None) is rt.Action.REBUILD


def test_an_unchanged_scene_needs_nothing():
    scene, _, _ = _reconciled_scene()
    assert scene.reconcile("python", None) is rt.Action.NONE


def test_an_in_place_gnp_write_rebuilds():
    scene, owned, _ = _reconciled_scene()
    owned[0, 0] = 5.0
    assert scene.reconcile("python", None) is rt.Action.REBUILD
    scene.reconciled("python", None)
    assert scene.reconcile("python", None) is rt.Action.NONE


def test_a_reassigned_vertex_buffer_rebuilds():
    scene, _, vertices = _reconciled_scene()
    geometry = scene.instances[0].geometry
    geometry.vertices = np.array(vertices)
    assert scene.reconcile("python", None) is rt.Action.REBUILD


def test_a_transform_assignment_refits_rather_than_rebuilds():
    scene, _, _ = _reconciled_scene()
    scene.instances[0].transform = np.eye(4) * 2.0
    assert scene.reconcile("python", None) is rt.Action.REFIT
    scene.reconciled("python", None)
    assert scene.reconcile("python", None) is rt.Action.NONE


def test_a_moved_epoch_outranks_a_transform_change():
    # Geometry changed AND a transform moved: the rebuild covers both.
    scene, owned, _ = _reconciled_scene()
    owned[0, 0] = 1.0
    scene.instances[0].transform = np.eye(4)
    assert scene.reconcile("python", None) is rt.Action.REBUILD


def test_each_device_has_its_own_reconciliation_state():
    scene, _, _ = _reconciled_scene()
    assert scene.reconcile("python", None) is rt.Action.NONE
    assert scene.reconcile("cuda", object()) is rt.Action.REBUILD


def test_a_new_scene_around_the_same_instances_starts_over():
    scene, _, _ = _reconciled_scene()
    rebuilt = rt.Scene(scene.instances)
    assert rebuilt.reconcile("python", None) is rt.Action.REBUILD


def test_shared_geometry_is_listed_once_in_the_snapshot():
    vertices, indices = _triangle()
    geometry = rt.Triangles(vertices, indices)
    scene = rt.Scene([rt.Instance(geometry), rt.Instance(geometry, transform=np.eye(4))])
    state = rt.SceneState.snapshot(scene.instances)
    assert len(state.geometries) == 1
    assert len(state.structure) == 2


def test_scene_only_accepts_instances():
    with pytest.raises(TypeError, match="rt.Instance"):
        rt.Scene([object()])


def test_the_miss_record_carries_the_miss_values():
    hit = rt.miss()
    assert not hit
    assert hit.t == float("inf")
    assert int(hit.prim_id) == int(rt.MISS)
    assert int(hit.inst_id) == int(rt.MISS)
    assert np.count_nonzero(hit.normal) == 0


def test_the_hit_layout_is_a_structure_not_a_vector():
    dtype = rt.hit_dtype()
    assert dtype.names == ("hit", "t", "position", "normal", "prim_id", "uv", "inst_id")
    assert dtype.itemsize == 48
