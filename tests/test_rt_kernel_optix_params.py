"""OptiX kernel argument binding beyond pointers and 3-component vectors.

Covers by-value 2/3/4 component vector parameters with CUDA alignment, complex scalar
records (``c64``/``c128``), ``ctypes.Union`` / ``np.void`` pointer arguments and
``pygpgpu.numpy`` device-resident arrays. Each supported shape is compared against the
interpreter oracle; every refused shape pins the named ``optix_reason`` fallback.
"""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
from typing import List, Tuple

import numpy as np
import pytest

from pygpgpu import (
    Image, double2, double3, double4, float2, float3, float4, int2, int4,
    kernel, rt, trace, uint2, uint4,
)
from pygpgpu.kernel.decorator import _probe_backend
from pygpgpu.rt import optix_kernel_params, optix_tracer
from pygpgpu.vec_types import (
    char2, char4, short2, short4, uchar2, uchar4, ushort2, ushort4,
)

F3 = float3


def _scene(instance_id: int = 3) -> rt.Scene:
    vertices, indices = rt.samples.unit_triangle()
    return rt.Scene([rt.Instance(rt.Triangles(vertices, indices), id=instance_id)])


def _optix_ready() -> bool:
    usable, _reason = optix_tracer.available()
    return bool(usable and _probe_backend("cuda"))


def _meta(kernel_object: object) -> dict:
    entries = list(getattr(kernel_object, "_cache").values())
    assert entries
    return entries[0][8]


# A signature that mixes narrow scalars with every by-value vector family and width.
_LAYOUT_DECLARATIONS: List[str] = [
    "unsigned char lead",
    "char2 c2",
    "char4 c4",
    "uchar2 uc2",
    "uchar4 uc4",
    "short2 s2",
    "short4 s4",
    "ushort2 us2",
    "ushort4 us4",
    "int2 i2",
    "int4 i4",
    "uint2 u2",
    "uint4 u4",
    "float2 f2",
    "float4 f4",
    "double2 d2",
    "double4 d4",
    "float3 f3",
    "double3 d3",
    "float tail",
]


def _expected_layout() -> List[Tuple[str, int, int]]:
    """(name, offset, size) the CUDA compiler gives the Params fields."""
    # compute by the CUDA vector_types.h alignment table (the test independently asks
    # nvcc below when the toolkit is present)
    specs = {
        "unsigned char": (1, 1),
        "char2": (2, 2), "char4": (4, 4), "uchar2": (2, 2), "uchar4": (4, 4),
        "short2": (4, 4), "short4": (8, 8), "ushort2": (4, 4), "ushort4": (8, 8),
        "int2": (8, 8), "int4": (16, 16), "uint2": (8, 8), "uint4": (16, 16),
        "float2": (8, 8), "float4": (16, 16), "double2": (16, 16),
        "double4": (32, 16), "float3": (12, 4), "double3": (24, 8),
        "float": (4, 4),
    }
    entries = [("_pygpgpu_handle", 8, 8), ("_pygpgpu_triangles", 8, 8)]
    for declaration in _LAYOUT_DECLARATIONS:
        head, name = declaration.rsplit(" ", 1)
        size, align = specs[head]
        entries.append((name, size, align))
    offsets: List[Tuple[str, int, int]] = []
    cursor = 0
    widest = 1
    for name, size, align in entries:
        cursor = -(-cursor // align) * align
        offsets.append((name, cursor, size))
        cursor += size
        widest = max(widest, align)
    return offsets


def test_the_params_mirror_matches_cuda_vector_alignment():
    schema = optix_kernel_params.schema_for(_LAYOUT_DECLARATIONS)
    expected = {name: (offset, size) for name, offset, size in _expected_layout()}
    structure = schema.structure
    for name, (offset, size) in expected.items():
        field = getattr(structure, name)
        assert field.offset == offset, f"{name}: offset {field.offset} != {offset}"
        assert field.size == size, f"{name}: size {field.size} != {size}"
    widest = max(align for _name, _size, align in _expected_layout())
    end = max(offset + size for _name, offset, size in _expected_layout())
    assert ctypes.sizeof(structure) == -(-end // widest) * widest


def test_the_params_mirror_matches_nvcc_offsetof_output():
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc is not installed")
    schema = optix_kernel_params.schema_for(_LAYOUT_DECLARATIONS)
    members = "\n".join(f"    {declaration};" for declaration in _LAYOUT_DECLARATIONS)
    names = [optix_kernel_params.optix_codegen.HANDLE_FIELD,
             optix_kernel_params.optix_codegen.TRIANGLES_FIELD]
    names += [declaration.rsplit(" ", 1)[1] for declaration in _LAYOUT_DECLARATIONS]
    prints = "\n".join(
        f'    printf("%s %zu %zu\\n", "{name}", offsetof(Params, {name}), '
        f'sizeof(((Params*)0)->{name}));' for name in names)
    source = f"""\
#include <cstdio>
#include <cstddef>
#include <cuda_runtime.h>
struct Params
{{
    unsigned long long _pygpgpu_handle;
    const float* _pygpgpu_triangles;
{members}
}};
int main() {{
{prints}
    printf("TOTAL %zu\\n", sizeof(Params));
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="pygpgpu_optix_layout_") as scratch:
        cu_path = f"{scratch}/layout.cu"
        exe_path = f"{scratch}/layout.exe"
        with open(cu_path, "w", encoding="utf-8") as handle:
            handle.write(source)
        compiled = subprocess.run([nvcc, "-o", exe_path, cu_path],
                                  capture_output=True, text=True)
        if compiled.returncode != 0:
            pytest.skip(f"nvcc could not compile the layout probe: {compiled.stderr[:200]}")
        ran = subprocess.run([exe_path], capture_output=True, text=True, check=True)
    actual: dict = {}
    for line in ran.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3:
            actual[parts[0]] = (int(parts[1]), int(parts[2]))
        elif len(parts) == 2 and parts[0] == "TOTAL":
            actual["TOTAL"] = (int(parts[1]), 0)
    for name in names:
        descriptor = getattr(schema.structure, name)
        assert actual[name] == (descriptor.offset, descriptor.size)
    assert actual["TOTAL"][0] == schema.size


@kernel
def probe_vectors(out, scene, origin, direction,
                  v_char2, v_char4, v_uchar2, v_uchar4,
                  v_short2, v_short4, v_ushort2, v_ushort4,
                  v_int2, v_int4, v_uint2, v_uint4,
                  v_float2, v_float4, v_double2, v_double4,
                  v_float3, v_double3):
    h = trace(scene, origin, direction)
    base = h.t if h else -1.0
    out[0] = base + float(v_char2.x)
    out[1] = base + float(v_char4.x)
    out[2] = base + float(v_uchar2.x)
    out[3] = base + float(v_uchar4.x)
    out[4] = base + float(v_short2.x)
    out[5] = base + float(v_short4.x)
    out[6] = base + float(v_ushort2.x)
    out[7] = base + float(v_ushort4.x)
    out[8] = base + float(v_int2.x)
    out[9] = base + float(v_int4.x)
    out[10] = base + float(v_uint2.x)
    out[11] = base + float(v_uint4.x)
    out[12] = base + float(v_float2.x)
    out[13] = base + float(v_float4.x)
    out[14] = base + float(v_double2.x)
    out[15] = base + float(v_double4.x)
    out[16] = base + float(v_float3.x)
    out[17] = base + float(v_double3.x)


_VECTOR_VALUES = [
    char2(2, 3), char4(2, 3, 4, 5), uchar2(2, 3), uchar4(2, 3, 4, 5),
    short2(2, 3), short4(2, 3, 4, 5), ushort2(2, 3), ushort4(2, 3, 4, 5),
    int2(2, 3), int4(2, 3, 4, 5), uint2(2, 3), uint4(2, 3, 4, 5),
    float2(0.25, 0.5), float4(0.25, 0.5, 0.75, 1.0),
    double2(0.25, 0.5), double4(0.25, 0.5, 0.75, 1.0),
    F3(0.25, 0.5, 0.75), double3(0.25, 0.5, 0.75),
]


def _vector_expected() -> List[float]:
    base = 1.0
    return [base + (2 if int(value.x) == 2 else value.x) for value in _VECTOR_VALUES]


@pytest.mark.parametrize("backend", ["python", "cuda"])
def test_all_vector_parameter_types_reach_the_kernel(backend):
    if backend == "cuda" and not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    out = np.zeros(len(_VECTOR_VALUES), np.float32)
    probe_vectors[backend](out, _scene(), F3(0.25, 0.25, 1.0),
                           F3(0.0, 0.0, -1.0), *_VECTOR_VALUES)
    assert out.tolist() == pytest.approx(_vector_expected())
    if backend == "cuda" and _optix_ready():
        assert _meta(probe_vectors)["optix_enabled"] is True


@kernel
def probe_complex(out, scene, z64, z128, origin, direction):
    h = trace(scene, origin, direction)
    base = h.t if h else -1.0
    out[0] = base + z64.real
    out[1] = base + z128.real
    out[2] = base + z64.imag + z128.imag


def test_complex_scalar_arguments_are_packed_into_optix_params():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    out = np.zeros(3, np.float32)
    probe_complex["cuda"](out, _scene(), complex(1.5, -0.25),
                          np.complex128(2.25 + 0.75j),
                          F3(0.25, 0.25, 1.0), F3(0.0, 0.0, -1.0))
    assert out.tolist() == pytest.approx([2.5, 3.25, 1.5])
    if _optix_ready():
        assert _meta(probe_complex)["optix_enabled"] is True


class Pair(ctypes.Union):
    _fields_ = [("i", ctypes.c_int32), ("f", ctypes.c_float)]


@kernel
def probe_union(out, scene, u, origin, direction):
    for i in range(out.shape[0]):
        h = trace(scene, origin, direction)
        out[i] = (h.t if h else -1.0) + float(u.f)
        if i == 0:
            u.i = 7


@kernel
def probe_union_write(out, scene, u, origin, direction):
    for i in range(out.shape[0]):
        h = trace(scene, origin, direction)
        out[i] = (h.t if h else -1.0) + float(u.f)


def test_a_ctypes_union_pointer_is_read_and_written_back():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    value = Pair()
    value.f = 1.5
    out = np.zeros(1, np.float32)
    probe_union_write["cuda"](out, _scene(), value, F3(0.25, 0.25, 1.0),
                              F3(0.0, 0.0, -1.0))
    assert out[0] == pytest.approx(2.5)
    if _optix_ready():
        assert _meta(probe_union_write)["optix_enabled"] is True
        assert _meta(probe_union_write)["optix_reason"] == ""
    out2 = np.zeros(1, np.float32)
    probe_union["cuda"](out2, _scene(), value, F3(0.25, 0.25, 1.0),
                        F3(0.0, 0.0, -1.0))
    assert out2[0] == pytest.approx(2.5)
    assert value.i == 7
    if _optix_ready():
        assert _meta(probe_union)["optix_enabled"] is True


@kernel
def probe_npvoid_record(out, scene, record, origin, direction):
    h = trace(scene, origin, direction)
    out[0] = (h.t if h else -1.0) + float(record["x"])


def test_an_npvoid_pointer_keeps_the_named_linear_fallback():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    record = np.zeros(1, dtype=[("x", np.float32)])[0]
    record["x"] = 2.5
    out = np.zeros(1, np.float32)
    probe_npvoid_record["cuda"](out, _scene(), record, F3(0.25, 0.25, 1.0),
                                F3(0.0, 0.0, -1.0))
    assert out[0] == pytest.approx(3.5)
    if _optix_ready():
        meta = _meta(probe_npvoid_record)
        assert meta["optix_enabled"] is True
        assert meta["optix_reason"], "the runtime fallback reason must be recorded"
        assert "np.void" in meta["optix_reason"]


@kernel
def probe_gnp(out, scene, origins, directions):
    for i in range(out.shape[0]):
        h = trace(scene, origins[i], directions[i])
        out[i] = h.t if h else -1.0


def test_gnp_arrays_take_the_optix_path_and_keep_the_epoch_state():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    gnp = pytest.importorskip("pygpgpu.numpy")
    origins = gnp.zeros(2, dtype=F3)
    origins[0] = F3(0.25, 0.25, 1.0)
    origins[1] = F3(5.0, 5.0, 1.0)
    directions = gnp.zeros(2, dtype=F3)
    directions[0] = F3(0.0, 0.0, -1.0)
    directions[1] = F3(0.0, 0.0, -1.0)
    out = gnp.zeros(2, np.float32)
    probe_gnp["cuda"](out, _scene(), origins, directions)
    out._ensure_host_bytes()
    assert np.asarray(out).tolist() == pytest.approx([1.0, -1.0])
    if _optix_ready():
        assert _meta(probe_gnp)["optix_enabled"] is True
    # A second launch reads the first launch's output (the staged path stayed current).
    out2 = gnp.zeros(2, np.float32)
    probe_gnp["cuda"](out2, _scene(), origins, directions)
    out2._ensure_host_bytes()
    assert np.asarray(out2).tolist() == pytest.approx([1.0, -1.0])


@kernel
def probe_image_read(out, scene, img, origin, direction):
    h = trace(scene, origin, direction)
    out[0] = (h.t if h else -1.0) + img[0, 0]


@kernel
def probe_image_write(out, scene, img, origin, direction):
    for i in range(out.shape[0]):
        h = trace(scene, origin, direction)
        out[i] = h.t if h else -1.0
        if i == 0:
            img[0, 0] = 7.5


def test_image_texture_and_surface_handles_bind_in_optix():
    if not _probe_backend("cuda"):
        pytest.skip("no cuda device")
    pixels = np.zeros((2, 2), np.float32)
    pixels[0, 0] = 2.5
    image = Image(pixels)
    out = np.zeros(1, np.float32)
    probe_image_read["cuda"](out, _scene(), image, F3(0.25, 0.25, 1.0),
                             F3(0.0, 0.0, -1.0))
    assert out[0] == pytest.approx(3.5)
    if _optix_ready():
        assert _meta(probe_image_read)["optix_enabled"] is True

    target = Image(shape=(2, 2), dtype=np.float32)
    out2 = np.zeros(1, np.float32)
    probe_image_write["cuda"](out2, _scene(), target, F3(0.25, 0.25, 1.0),
                              F3(0.0, 0.0, -1.0))
    assert out2[0] == pytest.approx(1.0)
    assert float(target.read()[0, 0]) == pytest.approx(7.5)
    if _optix_ready():
        assert _meta(probe_image_write)["optix_enabled"] is True
