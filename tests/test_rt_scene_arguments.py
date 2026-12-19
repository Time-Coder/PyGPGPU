"""A scene argument reaches a device kernel as its four flattened arrays.

The launch replaces an ``rt.Scene`` by the four arrays the traversal reads, in the scene's
own position, before anything indexes the argument list. This file pins that flattening and
its one device-visible consequence: a kernel that takes a Scene compiles and launches.
"""
from __future__ import annotations

import numpy as np

import pygpgpu.numpy as gnp
from pygpgpu import kernel, rt
from pygpgpu.kernel.decorator.rt_scene import (
    commit_scene_states, flatten_scene_arguments, flattened_arrays,
)


def _scene(*, count: int = 1) -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    instances = [rt.Instance(rt.Triangles(vertices, indices), id=index)
                 for index in range(count)]
    return rt.Scene(instances)


# ---------- the flattening itself ----------

def test_a_scene_becomes_four_values_in_place():
    values = [np.zeros(1, np.float32), _scene(), np.zeros(1, np.float32)]

    def kernel_body(out, scene, other):
        pass

    flattened, names = flatten_scene_arguments(kernel_body, "", list(values), "cuda", None)
    assert len(flattened) == 6                     # one scene -> four values
    assert len(names) == 6                         # ...and four names
    vertices, indices, instances, count = flattened[1:5]
    assert vertices.dtype == np.float32 and vertices.shape == (3, 3)
    assert indices.dtype == np.uint32 and indices.shape == (1, 3)
    assert instances.dtype == np.uint32 and instances.shape == (1,)
    assert count == 1
    assert flattened[5] is values[2]
    assert names[1:] == ["_rt_vertices_scene", "_rt_indices_scene",
                         "_rt_instances_scene", "_rt_count_scene", "other"]


def test_the_arrays_are_in_world_space():
    vertices, indices = rt.samples.unit_triangle()
    move = np.eye(4, dtype=np.float32)
    move[:3, 3] = (10.0, 0.0, -5.0)
    scene = rt.Scene([rt.Instance(rt.Triangles(vertices, indices), transform=move)])
    world, _indices, _instances, _count = flattened_arrays(scene)
    assert world.shape == (3, 3)                   # three vertices, three components
    assert np.allclose(world, [
        [10.0, 0.0, -5.0], [11.0, 0.0, -5.0], [10.0, 1.0, -5.0]])


def test_every_triangle_carries_its_instance_id():
    scene = _scene(count=3)
    _vertices, _indices, instances, count = flattened_arrays(scene)
    assert count == 3
    assert instances.tolist() == [0, 1, 2]


def test_an_empty_scene_flattens_to_empty_arrays():
    vertices, indices, instances, count = flattened_arrays(rt.Scene([]))
    assert count == 0
    assert vertices.shape == (0, 3)
    assert indices.shape == (0, 3)


def test_a_mirror_transform_keeps_the_face_normal():
    vertices, indices = rt.samples.unit_triangle()
    facing = rt.Triangles(vertices, indices)
    mirror = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)
    plain = flattened_arrays(rt.Scene([rt.Instance(facing)]))[0].reshape(1, 3, 3)
    flipped = rt.Scene([rt.Instance(facing, mirror)])
    mirrored_world = flattened_arrays(flipped)[0].reshape(1, 3, 3)

    # The mirrored geometry really is reflected...
    assert np.allclose(plain[0][:, 0], -mirrored_world[0][:, 0])
    # ...and its winding still reports the SOURCE triangle's normal direction, because a
    # reflection would otherwise reverse the face. The flattening swaps the trailing corners
    # for exactly that reason: the two normals point the same way.
    source = np.cross(plain[0][1] - plain[0][0], plain[0][2] - plain[0][0])
    kept = np.cross(mirrored_world[0][1] - mirrored_world[0][0],
                    mirrored_world[0][2] - mirrored_world[0][0])
    assert np.dot(source, kept) > 0.0


def test_an_adopted_gnp_buffer_flattens_through_its_current_bytes():
    vertices, indices = rt.samples.unit_triangle()
    owned = gnp.array(vertices, dtype=np.float32)
    scene = rt.Scene([rt.Instance(rt.Triangles(owned, indices))])
    before = flattened_arrays(scene)[0].copy()
    owned[0, 0] = 9.0
    after = flattened_arrays(scene)[0]
    assert not np.allclose(before, after)


def test_the_reconciliation_runs_once_per_launch():
    scene = _scene()

    def kernel_body(out, scene):
        pass

    pending = []
    flatten_scene_arguments(
        kernel_body, "", [np.zeros(1, np.float32), scene], "cuda", None,
        pending_sink=pending)
    assert len(pending) == 1
    # Flattening records the work but does not adopt the state before the launch succeeds.
    assert scene.reconcile("cuda", None) is rt.Action.REBUILD
    commit_scene_states(pending)
    assert pending == []
    assert scene.reconcile("cuda", None) is rt.Action.NONE
    later = []
    flatten_scene_arguments(
        kernel_body, "", [np.zeros(1, np.float32), scene], "cuda", None,
        pending_sink=later)
    assert later == []


# ---------- the device side ----------

@kernel
def count_triangles(out, scene):
    for i in range(out.shape[0]):
        out[i] = 1.0


def test_a_kernel_taking_a_scene_launches(gpu_backend):
    out = np.zeros(1, dtype=np.float32)
    count_triangles[gpu_backend](out, _scene())
    assert out.tolist() == [1.0]
