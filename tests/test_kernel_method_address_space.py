"""A device function's structure pointer names the address space it lives in (K-22).

`obj.method(x[i])` -- the README's `scene.hit(x[i])` shape -- did not compile on AMD's
OpenCL. The synthesized method took its receiver as a plain `const Structure*`, which OpenCL
C defaults to the `__private` address space, while the argument a caller passes is the
kernel's own `__global` pointer:

    error: passing 'const __global WithMethod *__private' to parameter of type
           'const __private WithMethod *'

OpenCL enforces the spaces, unlike CUDA, and NVIDIA's runtime accepted the mismatch, so
only one device refused. `self.method(...)` on a RECEIVER compiled because the kernel
signature spells the space, so only a method of an object ARGUMENT was affected.

The fix has two halves, and both are pinned here. A pointer that is a kernel argument's
`__global` buffer is now declared `__global`. But a structure VALUE the caller built in its
own body is a `__private` local, and declaring THAT `__global` refuses the call the other
way ("changes address space of pointer") -- so the call site names those parameters and the
signature stays unqualified for them. The two spaces travel in the monomorphization key,
because they are two different functions.
"""
from __future__ import annotations

import numpy as np
import pytest

from pygpgpu import float3, kernel


class WithMethod:
    def __init__(self, k):
        self.k = k

    def hit(self, v):
        return v * self.k


class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction

    def hit_sphere(self, center, radius):
        # A real answer rather than a constant, so a wrong binding shows up as a number.
        oc = self.origin - center
        b = oc.x * self.direction.x + oc.y * self.direction.y + oc.z * self.direction.z
        c = oc.x * oc.x + oc.y * oc.y + oc.z * oc.z - radius * radius
        return 1.0 if (b * b - c) >= 0.0 else 0.0


@kernel
def call_method(obj, x):
    out = np.zeros_like(x)
    for i in range(out.shape[0]):
        out[i] = obj.hit(x[i]) + 1.0
    return out


@kernel
def method_on_a_constructed_value(out):
    """The OTHER space: a receiver built in the body is a `__private` local."""
    for i in range(out.shape[0]):
        ray = Ray(float3(0.0, 0.0, 0.0), float3(0.0, 0.0, -1.0))
        out[i] = ray.hit_sphere(float3(0.0, 0.0, -2.0), 1.0)


@kernel
def method_on_a_parameter(ray, out):
    """A receiver that is a kernel ARGUMENT is `__global`, like an object argument."""
    for i in range(out.shape[0]):
        out[i] = ray.hit_sphere(float3(0.0, 0.0, -2.0), 1.0)


def test_a_method_on_an_object_argument_compiles(backend):
    """The defect itself: AMD's OpenCL refused the address-space mismatch."""
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    out = call_method[backend](WithMethod(2.0), x)
    np.testing.assert_allclose(np.asarray(out), np.array([3.0, 5.0, 7.0], dtype=np.float32))


def test_a_method_on_a_body_constructed_value_compiles(backend):
    """The other space: a local receiver is `__private`, and must NOT be declared `__global`.

    Declaring every structure pointer `__global` fixed the first shape and broke this one
    ("changes address space of pointer"), which is why the call site names the parameters.
    """
    out = np.zeros(1, dtype=np.float32)
    method_on_a_constructed_value[backend](out)
    assert out[0] == 1.0


def test_a_method_on_a_parameter_argument_compiles(backend):
    """A receiver that is a kernel argument is `__global` and answers the same value."""
    out = np.zeros(1, dtype=np.float32)
    method_on_a_parameter[backend](
        Ray(float3(0.0, 0.0, 0.0), float3(0.0, 0.0, -1.0)), out)
    assert out[0] == 1.0


def test_the_two_spaces_agree_on_the_oracle(gpu_backend):
    """Both spellings answer python's value, whichever space the receiver lives in."""
    out_parameter = np.zeros(1, dtype=np.float32)
    method_on_a_parameter[gpu_backend](
        Ray(float3(0.0, 0.0, 0.0), float3(0.0, 0.0, -1.0)), out_parameter)
    out_local = np.zeros(1, dtype=np.float32)
    method_on_a_constructed_value[gpu_backend](out_local)
    assert out_parameter[0] == out_local[0] == 1.0


def test_a_miss_still_misses(backend):
    """The address-space change is a binding fix, not a change to what the method answers."""
    out = np.zeros(1, dtype=np.float32)
    method_on_a_parameter[backend](
        Ray(float3(0.0, 0.0, 0.0), float3(1.0, 0.0, 0.0)), out)
    assert out[0] == 0.0
