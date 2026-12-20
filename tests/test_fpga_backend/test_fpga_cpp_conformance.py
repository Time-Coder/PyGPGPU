"""Static C++14 conformance harness for the fpga backend's generated HLS source.

Every supported shape -- each scalar width and signedness, integer wrap stores, vectors
and swizzles, structures with scalar/vector/array members, complex and random bodies,
kernel returns, raise/assert, the D4 builtin families, multi-pass bodies and every
domain spelling -- is generated through the real translator and compiled with the host
C++ compiler (`clang++` or `g++`, `-std=c++14 -fsyntax-only -Werror
-Wno-unknown-pragmas`) against the Vitis dialect header. No Vitis, license or board is
needed; the module skips when no host compiler is installed.
"""
from __future__ import annotations

import ctypes
import math
import random
import shutil
import subprocess
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest

import pygpgpu
from pygpgpu import (
    abs_diff,
    all,
    any as gpu_any,
    clamp,
    cross,
    distance,
    dot,
    exp2,
    fmax,
    fmin,
    fract,
    hadd,
    isequal,
    isgreater,
    isless,
    isordered,
    isunordered,
    length,
    mad,
    mad24,
    mix,
    mul24,
    normalize,
    rhadd,
    rsqrt,
    saturate,
    select,
    sign,
    smoothstep,
)
from pygf import float2, float3, float4, int3

from ._helpers import _compiled_source

# The index-vector values a kernel body reads by module-global name.
blockIdx = pygpgpu.blockIdx
threadIdx = pygpgpu.threadIdx
gridDim = pygpgpu.gridDim


def _host_compiler() -> Optional[str]:
    return shutil.which("clang++") or shutil.which("g++")


class Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32)]


class Mixed(ctypes.Structure):
    _fields_ = [("v", float3), ("n", ctypes.c_int32), ("data", ctypes.c_float * 2)]


# ---------- kernel fixtures (one per supported shape) ----------


def scalar_widths(a, out):
    for i in range(a.shape[0]):
        out[i] = a[i]


def int_wrap(a, out):
    for i in range(a.shape[0]):
        out[i] = a[i] + 1


def float_wrap(a, out):
    for i in range(a.shape[0]):
        out[i] = a[i] * 300.0


def vec_swizzle(a, out):
    for i in range(a.shape[0]):
        v = a[i]
        v.xy = v.yx
        out[i] = float2(v.z, v.x)


def vec_ctor(a, out):
    for i in range(a.shape[0]):
        v = a[i]
        out[i] = float4(v.x, v.y, v.z, 1.0)


def vec_arith(a, out):
    for i in range(a.shape[0]):
        v = a[i]
        w = v * 2.0 + v - v / 2.0
        out[i] = w.x + (-v).y + (v < w).x


def struct_array(p, out):
    for i in range(out.shape[0]):
        out[i] = p[i].x + p[i].y


def struct_scalar(p, out):
    out[0] = p.x + p.y


def struct_mixed(rows, out):
    for i in range(out.shape[0]):
        out[i] = rows[i].v.x + rows[i].n + rows[i].data[0]


def complex_body(a, out):
    for i in range(a.shape[0]):
        out[i] = pygpgpu.sqrt(a[i]) + a[i] * 2.0


def random_body(out):
    for i in range(out.shape[0]):
        out[i] = random.random()


def return_body(a, out):
    for i in range(a.shape[0]):
        if a[i] > 0:
            return a[i]
        out[i] = a[i]


def raise_body(a, out):
    for i in range(a.shape[0]):
        if a[i] < 0:
            raise ValueError("negative")
        assert a[i] >= 0
        out[i] = a[i]


def builtin_scalar(a, out):
    for i in range(a.shape[0]):
        x = a[i]
        out[i] = (clamp(x, 0.0, 1.0) + mix(x, x, 0.5) + mad(x, x, x)
                  + saturate(x) + smoothstep(0.0, 1.0, x) + rsqrt(x) + exp2(x))


def builtin_int(a, out):
    for i in range(a.shape[0]):
        x = a[i]
        out[i] = (abs_diff(x, x) + hadd(x, x) + rhadd(x, x) + mul24(x, x)
                  + mad24(x, x, x))


def builtin_vec(a, out):
    for i in range(a.shape[0]):
        v = a[i]
        w = v * 2.0 + v
        d = (dot(v, w) + length(v) + distance(v, w) + normalize(v).x
             + cross(v, w).y)
        c = (clamp(v, 0.0, 1.0).x + mix(v, w, 0.5).x + mad(v, w, v).x
             + saturate(v).x)
        s = smoothstep(v, w, v).x + select(v, w, isless(v, w)).x
        r = rsqrt(v).x + exp2(v).x + fract(v).x + sign(v).x
        f = fmin(v, w).x + fmax(v, w).x
        out[i] = d + c + s + r + f


def builtin_vec_rel(a, out):
    for i in range(a.shape[0]):
        v = a[i]
        w = a[i]
        ok = isless(v, w)
        out[i] = (gpu_any(ok) + all(ok) + isordered(v, w).x + isunordered(v, w).x
                  + isequal(v, w).x + isgreater(v, w).x)


def builtin_vec_int(a, out):
    for i in range(a.shape[0]):
        v = a[i]
        w = a[i]
        out[i] = (abs_diff(v, w) + hadd(v, w) + rhadd(v, w) + mul24(v, w)
                  + mad24(v, w, v))


def numpy_body(a, out):
    for i in range(a.shape[0]):
        x = a[i]
        out[i] = (np.clip(x, 0.0, 1.0) + np.minimum(x, x) + np.maximum(x, x)
                  + np.degrees(x) + np.radians(x) + np.sqrt(x) + np.sin(x)
                  + np.floor(x) + np.ceil(x) + np.trunc(x) + np.round(x))


def numpy_vec_body(a, out):
    for i in range(a.shape[0]):
        v = a[i]
        r = np.sqrt(v)
        out[i] = r.x


def math_body(a, out):
    for i in range(a.shape[0]):
        x = a[i]
        out[i] = (math.sqrt(x) + math.sin(x) + math.cos(x) + math.exp(x)
                  + math.log(x) + math.pow(x, 2.0) + math.fabs(x) + math.floor(x)
                  + math.ceil(x) + math.trunc(x) + math.atan2(x, x) + math.erf(x)
                  + math.fmod(x, x))


def vec_math_body(a, out):
    for i in range(a.shape[0]):
        v = a[i]
        out[i] = pygpgpu.sqrt(v).x + pygpgpu.sin(v).x + pygpgpu.floor(v).x


def domain_range_n(a, out, n):
    for i in range(n):
        out[i] = a[i]


def domain_range_literal(a, out):
    for i in range(8):
        out[i] = a[i]


def domain_range_minus(a, out):
    for i in range(a.shape[0] - 1):
        out[i] = a[i] + 1.0


def domain_ndindex(a, out):
    for y, x in np.ndindex(2, 3):
        out[y, x] = a[y, x]


def domain_enumerate(a, out):
    for k, v in enumerate([1.0, 2.0, 3.0]):
        out[k] = v


def domain_element_loop(a, out):
    for i in range(a.shape[0]):
        out[i] = a[i]


def domain_gid(a, out):
    i = pygpgpu.get_global_id(0)
    if i < out.shape[0]:
        out[i] = a[i]


def multi_pass(a, out):
    for i in range(a.shape[0]):
        out[i] = a[i] + 1.0
    for i in range(a.shape[0]):
        out[i] = out[i] * 2.0


def index_vector_body(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + float(blockIdx.x) + float(threadIdx.x) + float(gridDim.x)


def index_vector_object_body(a, out):
    for i in range(out.shape[0]):
        out[i] = a[i] + float(blockIdx.y) + float(threadIdx.z)


def _scalar_cases() -> List[Tuple[str, Callable[..., Any], List[object], Dict[str, Any]]]:
    cases: List[Tuple[str, Callable[..., Any], List[object], Dict[str, Any]]] = []
    for dtype in (np.int8, np.int16, np.int32, np.int64,
                  np.uint8, np.uint16, np.uint32, np.uint64,
                  np.float32, np.float64, np.bool_):
        cases.append((f"scalar_{np.dtype(dtype).name}", scalar_widths,
                      [np.zeros(4, dtype), np.zeros(4, dtype)], {}))
    for dtype in (np.int8, np.int16, np.uint8, np.uint16):
        cases.append((f"wrap_{np.dtype(dtype).name}", int_wrap,
                      [np.zeros(4, dtype), np.zeros(4, dtype)], {}))
        cases.append((f"wrap_float_{np.dtype(dtype).name}", float_wrap,
                      [np.zeros(4, np.float32), np.zeros(4, dtype)], {}))
    cases.extend([
        ("vec_swizzle", vec_swizzle, [np.zeros(4, dtype=float4), np.zeros(4, dtype=float2)], {}),
        ("vec_ctor", vec_ctor, [np.zeros(4, dtype=float4), np.zeros(4, dtype=float4)], {}),
        ("vec_arith", vec_arith, [np.zeros(4, dtype=float3), np.zeros(4, np.float32)], {}),
        ("struct_array", struct_array, [np.zeros(4, dtype=Point), np.zeros(4, np.float32)], {}),
        ("struct_mixed", struct_mixed,
         [np.zeros(4, dtype=Mixed), np.zeros(4, np.float32)], {}),
        ("struct_scalar", struct_scalar,
         [Point(1, 2), np.zeros(1, np.float32)], {}),
        ("complex", complex_body, [np.zeros(4, np.complex64), np.zeros(4, np.complex64)], {}),
        ("complex128", complex_body,
         [np.zeros(4, np.complex128), np.zeros(4, np.complex128)], {}),
        ("random", random_body, [np.zeros(4, np.float32)], {}),
        ("return", return_body, [np.zeros(4, np.float32), np.zeros(4, np.float32)], {}),
        ("raise", raise_body, [np.zeros(4, np.float32), np.zeros(4, np.float32)], {}),
        ("builtin_scalar", builtin_scalar,
         [np.zeros(4, np.float32), np.zeros(4, np.float32)], {}),
        ("builtin_int", builtin_int,
         [np.zeros(4, np.int32), np.zeros(4, np.int32)], {}),
        ("builtin_vec", builtin_vec,
         [np.zeros(4, dtype=float3), np.zeros(4, np.float32)], {}),
        ("builtin_vec_rel", builtin_vec_rel,
         [np.zeros(4, dtype=float3), np.zeros(4, np.int32)], {}),
        ("builtin_vec_int", builtin_vec_int,
         [np.zeros(4, dtype=int3), np.zeros(4, dtype=int3)], {}),
        ("numpy_body", numpy_body,
         [np.zeros(4, np.float32), np.zeros(4, np.float32)], {}),
        ("numpy_vec", numpy_vec_body,
         [np.zeros(4, dtype=float3), np.zeros(4, np.float32)], {}),
        ("math", math_body, [np.zeros(4, np.float32), np.zeros(4, np.float32)], {}),
        ("vec_math", vec_math_body,
         [np.zeros(4, dtype=float3), np.zeros(4, np.float32)], {}),
        ("multi_pass", multi_pass,
         [np.zeros(4, np.float32), np.zeros(4, np.float32)], {}),
        ("domain_range_n", domain_range_n,
         [np.zeros(4, np.float32), np.zeros(4, np.float32), np.int32(4)], {}),
        ("domain_range_literal", domain_range_literal,
         [np.zeros(8, np.float32), np.zeros(8, np.float32)], {}),
        ("domain_range_minus", domain_range_minus,
         [np.zeros(4, np.float32), np.zeros(4, np.float32)], {}),
        ("domain_ndindex", domain_ndindex,
         [np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32)], {}),
        ("domain_enumerate", domain_enumerate,
         [np.zeros(3, np.float32), np.zeros(3, np.float32)], {}),
        ("domain_element_loop", domain_element_loop,
         [np.zeros(4, np.float32), np.zeros(4, np.float32)], {}),
        ("domain_gid", domain_gid,
         [np.zeros(4, np.float32), np.zeros(4, np.float32)], {"domain": "out"}),
        ("index_vector_axes", index_vector_body,
         [np.zeros(4, np.float32), np.zeros(4, np.float32)], {}),
        ("index_vector_object", index_vector_object_body,
         [np.zeros(4, np.float32), np.zeros(4, np.float32)], {}),
    ])
    return cases


_CASES = _scalar_cases()
_CASE_IDS = [name for name, _f, _a, _d in _CASES]


@pytest.mark.parametrize("name,function,args,decorator_args", _CASES, ids=_CASE_IDS)
def test_generated_hls_source_compiles_as_cpp14(
        name: str, function: Callable[..., Any], args: List[object],
        decorator_args: Dict[str, Any], tmp_path: Any, monkeypatch: Any) -> None:
    """Every supported kernel shape compiles cleanly with a host C++14 compiler."""
    compiler = _host_compiler()
    if compiler is None:
        pytest.skip("no host C++ compiler to syntax-check the generated source")
    case_dir = tmp_path / name
    case_dir.mkdir()
    source = _compiled_source(function, args, case_dir, monkeypatch, **decorator_args)
    source_path = case_dir / "fpga" / f"{name}.cpp"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(source, encoding="utf-8")
    check = subprocess.run(
        [compiler, "-std=c++14", "-fsyntax-only", "-Werror", "-Wno-unknown-pragmas",
         str(source_path)],
        capture_output=True, text=True)
    assert check.returncode == 0, check.stderr


def scalar_constant(z, out):
    out[0] = 1.0


def test_complex_scalar_parameter_is_refused_by_name(tmp_path, monkeypatch) -> None:
    """A by-value complex/quaternion scalar has no AXI-Lite register mapping on HLS and
    is refused at translation with the one-element-array spelling."""
    with pytest.raises(SyntaxError) as caught:
        _compiled_source(scalar_constant, [np.complex64(1 + 2j), np.zeros(1, np.float32)],
                         tmp_path, monkeypatch)
    assert "one-element array" in str(caught.value)


def test_fp16_parameter_is_refused_by_name(tmp_path, monkeypatch) -> None:
    with pytest.raises(SyntaxError) as caught:
        _compiled_source(scalar_widths, [np.zeros(4, np.float16), np.zeros(4, np.float32)],
                         tmp_path, monkeypatch)
    assert "float32" in str(caught.value)
