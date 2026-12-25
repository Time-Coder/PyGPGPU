"""Persistent OptiX IR cache: hit, cross-process reuse, invalidation and healing.

These tests exercise the shared cache used by ``optix_kernel._ir_for`` and
``OptixTracer`` without needing a GPU: ``compile_to_optix_ir`` is replaced by a
counting fake (or forbidden outright on an expected cache hit), and the native
library loader is stubbed when building an ``OptixTracer``.

The last test compiles with real ``nvcc --optix-ir`` into an isolated cache folder
and verifies that a fresh Python process reads the persisted ``.optixir`` without
invoking ``nvcc``. It needs only the CUDA toolkit and OptiX headers (no device) and
skips when either is absent.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import os
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple, cast

import numpy as np
import pytest

from pygpgpu.kernel.source_paths.writing import digest_sidecar
from pygpgpu.rt import (optix_codegen, optix_ir_cache, optix_ir_key, optix_kernel,
                        optix_native, optix_probe)
from pygpgpu.rt.optix_tracer import OptixTracer

_SOURCE = (
    "#include <optix.h>\n"
    "#include \"local_helper.h\"\n"
    "struct Params { OptixTraversableHandle handle; unsigned int* out; };\n"
    "__constant__ Params params;\n"
    "extern \"C\" __global__ void __raygen__main() { params.out[0] = LOCAL_VALUE; }\n"
)


class _FakeCompiler:
    """Stand-in for ``compile_to_optix_ir`` that records calls and writes bytes.

    Each invocation produces distinct bytes (keyed by a monotonically increasing
    ordinal) so a test can prove that different cache entries never alias.
    """

    def __init__(self, delay: float = 0.0) -> None:
        self.calls: List[Tuple[str, str, Optional[str], Optional[Sequence[str]]]] = []
        self.delay = delay
        self._lock = threading.Lock()

    def __call__(self, source: str, output_path: str,
                 include_dir: Optional[str] = None,
                 arch: str = optix_codegen.DEFAULT_ARCH,
                 include_dirs: Optional[Sequence[str]] = None) -> str:
        with self._lock:
            self.calls.append((source, output_path, arch, include_dirs))
            ordinal = len(self.calls)
        if self.delay:
            time.sleep(self.delay)
        material = repr(
            (ordinal, source, arch, include_dir, list(include_dirs or ()))).encode("utf-8")
        payload = b"OPTIXIR\0" + hashlib.sha256(material).digest() + b"\xff\x00end"
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "wb") as handle:
            handle.write(payload)
        return output_path


def _forbid_compile(*args: object, **kwargs: object) -> str:
    raise AssertionError("compile_to_optix_ir (nvcc --optix-ir) ran on a cache hit")


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    directory = tmp_path / "optixcache"
    monkeypatch.setenv(optix_ir_cache.CACHE_DIR_ENV, str(directory))
    optix_ir_cache.MEMORY_CACHE.clear()
    yield directory
    optix_ir_cache.MEMORY_CACHE.clear()


@pytest.fixture
def include_root(tmp_path: Path) -> Path:
    root = tmp_path / "includes"
    root.mkdir()
    (root / "local_helper.h").write_text("#define LOCAL_VALUE 1u\n", encoding="utf-8")
    return root


def _assert_valid_artifacts(directory: Path, source: str, data: bytes) -> List[Path]:
    ir_files = sorted(directory.glob("*.optixir"))
    assert len(ir_files) == 1
    ir_path = ir_files[0]
    sidecar = Path(digest_sidecar(str(ir_path)))
    cu_path = ir_path.with_suffix(".cu")
    assert ir_path.read_bytes() == data
    assert sidecar.is_file(), "missing digest sidecar"
    assert sidecar.read_text(encoding="utf-8").strip() == hashlib.sha256(data).hexdigest()
    assert cu_path.is_file() and cu_path.read_text(encoding="utf-8") == source
    assert Path(digest_sidecar(str(cu_path))).is_file()
    assert list(directory.glob("*.tmp")) == []
    assert list(directory.glob(".optixir-build-*")) == []
    return [ir_path, sidecar, cu_path]


def test_second_call_same_process_hits_cache_and_leaves_disk_artifacts(
        cache_dir, include_root, monkeypatch):
    compiler = _FakeCompiler()
    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", compiler)

    first = optix_kernel._ir_for(_SOURCE, str(include_root))
    second = optix_kernel._ir_for(_SOURCE, str(include_root))

    assert first == second and first
    assert len(compiler.calls) == 1
    assert len(optix_kernel._IR_CACHE) == 1
    _assert_valid_artifacts(cache_dir, _SOURCE, first)

    # A second call with the compiler forbidden still succeeds (memory/disk hit).
    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", _forbid_compile)
    assert optix_kernel._ir_for(_SOURCE, str(include_root)) == first


def test_cleared_memory_cache_hits_disk_without_calling_nvcc(cache_dir, include_root, monkeypatch):
    compiler = _FakeCompiler()
    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", compiler)
    first = optix_kernel._ir_for(_SOURCE, str(include_root))
    assert len(compiler.calls) == 1

    optix_kernel._IR_CACHE.clear()
    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", _forbid_compile)
    from_disk = optix_kernel._ir_for(_SOURCE, str(include_root))
    assert from_disk == first

    # OptixTracer._compile resolves the same shared disk entry too.
    optix_kernel._IR_CACHE.clear()
    via_tracer = OptixTracer._compile(object(), _SOURCE, [str(include_root)])
    assert via_tracer == first
    assert len(optix_kernel._IR_CACHE) == 1


def test_new_process_hits_disk_without_compiling(cache_dir, include_root, tmp_path):
    markers = tmp_path / "compile-markers"
    markers.mkdir()
    script = textwrap.dedent("""
        import os, subprocess, sys
        from pygpgpu.rt import optix_codegen, optix_kernel
        from pygpgpu.rt.optix_tracer import OptixTracer

        real_run = subprocess.run
        def guarded_run(cmd, *args, **kwargs):
            if isinstance(cmd, (list, tuple)) and "--optix-ir" in cmd:
                raise SystemExit("nvcc --optix-ir must never run in this test")
            return real_run(cmd, *args, **kwargs)
        subprocess.run = guarded_run

        mode, source, include_dir, marker_dir = sys.argv[1:5]
        if mode == "populate":
            def fake_compile(src, out, include_dir=None, arch="sm_89", include_dirs=None):
                with open(os.path.join(marker_dir, str(os.getpid()) + ".marker"), "w") as fh:
                    fh.write("compiled")
                payload = b"child-ir-" + src.encode("utf-8")[:32]
                with open(out, "wb") as fh:
                    fh.write(payload)
                return out
            optix_codegen.compile_to_optix_ir = fake_compile
        else:
            def forbidden(src, out, include_dir=None, arch="sm_89", include_dirs=None):
                raise RuntimeError("nvcc --optix-ir must not run in the second process")
            optix_codegen.compile_to_optix_ir = forbidden

        ir_a = optix_kernel._ir_for(source, include_dir)
        optix_kernel._IR_CACHE.clear()
        ir_b = OptixTracer._compile(object(), source, [include_dir])
        assert ir_a == ir_b
        print(ir_a.hex())
    """)
    env = dict(os.environ)
    runs = []
    for mode in ("populate", "read"):
        completed = subprocess.run(
            [sys.executable, "-c", script, mode, _SOURCE, str(include_root), str(markers)],
            capture_output=True, text=True, env=env, timeout=120)
        assert completed.returncode == 0, completed.stderr
        runs.append(completed.stdout.strip())

    assert runs[0] == runs[1] and runs[0]
    assert len(list(markers.glob("*.marker"))) == 1, "second process recompiled"
    assert len(list(cache_dir.glob("*.optixir"))) == 1


def test_optix_tracer_and_ir_for_share_the_same_cache(cache_dir, include_root, monkeypatch):
    compiler = _FakeCompiler()
    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", compiler)
    seen_ir: List[bytes] = []

    def create(*args: object) -> int:
        seen_ir.append(cast(bytes, args[1]))
        return 4242

    fake_library = types.SimpleNamespace(
        pygpgpu_optix_create_scenes=create,
        pygpgpu_optix_create_scenes_adopt=create,
        pygpgpu_optix_destroy=lambda handle: None,
        pygpgpu_optix_error=lambda: b"",
    )
    monkeypatch.setattr(optix_native, "load_library", lambda: fake_library)
    triangles = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)

    direct = optix_kernel._ir_for(_SOURCE, str(include_root))
    tracer = OptixTracer(_SOURCE, triangles, launch_params_size=16,
                         include_dirs=[str(include_root)])
    try:
        assert seen_ir == [direct]
        assert len(compiler.calls) == 1
    finally:
        tracer.release()

    # The reverse direction: OptixTracer compiles, then _ir_for reuses it from disk.
    other_source = _SOURCE + "// another program\n"
    tracer2 = OptixTracer(other_source, triangles, launch_params_size=16,
                          include_dirs=[str(include_root)])
    try:
        assert len(compiler.calls) == 2
    finally:
        tracer2.release()
    optix_kernel._IR_CACHE.clear()
    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", _forbid_compile)
    assert optix_kernel._ir_for(other_source, str(include_root)) == seen_ir[-1]


def test_source_arch_includes_sdk_headers_and_toolchain_invalidate(
        cache_dir, include_root, tmp_path, monkeypatch):
    compiler = _FakeCompiler()
    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", compiler)
    monkeypatch.setattr(optix_codegen, "_sdk_include_dir", lambda: None)

    base = optix_kernel._ir_for(_SOURCE, str(include_root), arch="sm_89")
    assert len(compiler.calls) == 1
    assert optix_kernel._ir_for(_SOURCE, str(include_root), arch="sm_89") == base
    assert len(compiler.calls) == 1

    # Source change.
    changed_source = _SOURCE.replace("params.out[0]", "params.out[1]")
    by_source = optix_kernel._ir_for(changed_source, str(include_root), arch="sm_89")
    assert by_source != base and len(compiler.calls) == 2

    # Arch change.
    by_arch = optix_kernel._ir_for(_SOURCE, str(include_root), arch="sm_90")
    assert by_arch != base and len(compiler.calls) == 3
    assert compiler.calls[-1][2] == "sm_90"

    # Include directory change (different path, same header name).
    other_inc = tmp_path / "other_includes"
    other_inc.mkdir()
    (other_inc / "local_helper.h").write_text("#define LOCAL_VALUE 2u\n", encoding="utf-8")
    by_inc_dir = optix_kernel._ir_for(_SOURCE, str(other_inc), arch="sm_89")
    assert by_inc_dir != base and len(compiler.calls) == 4

    # Local header content edit under an unchanged include path and source.
    (include_root / "local_helper.h").write_text("#define LOCAL_VALUE 99u\n", encoding="utf-8")
    by_header_edit = optix_kernel._ir_for(_SOURCE, str(include_root), arch="sm_89")
    assert by_header_edit != base and len(compiler.calls) == 5

    # SDK include directory path and SDK header content changes.
    sdk_a = tmp_path / "sdk_a" / "include"
    sdk_b = tmp_path / "sdk_b" / "include"
    sdk_a.mkdir(parents=True)
    sdk_b.mkdir(parents=True)
    (sdk_a / "optix.h").write_text("// sdk A v1\n", encoding="utf-8")
    (sdk_b / "optix.h").write_text("// sdk B v1\n", encoding="utf-8")
    by_sdk_a = optix_ir_cache.cached_optix_ir(
        _SOURCE, include_dirs=[str(include_root)], include_dir=str(sdk_a))
    assert len(compiler.calls) == 6
    by_sdk_b = optix_ir_cache.cached_optix_ir(
        _SOURCE, include_dirs=[str(include_root)], include_dir=str(sdk_b))
    assert by_sdk_b != by_sdk_a and len(compiler.calls) == 7

    (sdk_a / "optix.h").write_text("// sdk A v2 (edited in place)\n", encoding="utf-8")
    by_sdk_edit = optix_ir_cache.cached_optix_ir(
        _SOURCE, include_dirs=[str(include_root)], include_dir=str(sdk_a))
    assert by_sdk_edit != by_sdk_a and len(compiler.calls) == 8

    # Toolchain identity change.
    monkeypatch.setattr(optix_ir_key, "_toolchain_id", lambda: '{"nvcc_version":"other"}')
    by_toolchain = optix_ir_cache.cached_optix_ir(
        _SOURCE, include_dirs=[str(include_root)], include_dir=str(sdk_b))
    assert by_toolchain != by_sdk_b and len(compiler.calls) == 9


@pytest.mark.parametrize("damage", [
    "truncated", "garbage", "empty", "missing_ir", "missing_sidecar", "wrong_sidecar",
])
def test_damaged_or_missing_cache_files_miss_recompile_and_heal(damage, cache_dir, include_root, monkeypatch):
    compiler = _FakeCompiler()
    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", compiler)
    original = optix_kernel._ir_for(_SOURCE, str(include_root))
    ir_file = next(iter(cache_dir.glob("*.optixir")))
    sidecar = Path(digest_sidecar(str(ir_file)))

    if damage == "truncated":
        ir_file.write_bytes(original[:max(1, len(original) // 2)])
    elif damage == "garbage":
        ir_file.write_bytes(b"not valid optixir bytes at all")
    elif damage == "empty":
        ir_file.write_bytes(b"")
    elif damage == "missing_ir":
        ir_file.unlink()
    elif damage == "missing_sidecar":
        sidecar.unlink()
    elif damage == "wrong_sidecar":
        sidecar.write_text("0" * 64 + "\n", encoding="utf-8")

    # Simulate a fresh process consulting the damaged on-disk entry.
    optix_kernel._IR_CACHE.clear()
    calls_before = len(compiler.calls)
    healed_payload = b"freshly-recompiled-ir-" + damage.encode("ascii")

    def recompile(source: str, output_path: str,
                  include_dir: Optional[str] = None,
                  arch: str = optix_codegen.DEFAULT_ARCH,
                  include_dirs: Optional[Sequence[str]] = None) -> str:
        compiler.calls.append((source, output_path, arch, include_dirs))
        with open(output_path, "wb") as handle:
            handle.write(healed_payload)
        return output_path

    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", recompile)
    result = optix_kernel._ir_for(_SOURCE, str(include_root))
    assert result == healed_payload, "damaged IR bytes leaked to the caller"
    assert len(compiler.calls) == calls_before + 1
    assert ir_file.read_bytes() == healed_payload
    assert sidecar.read_text(encoding="utf-8").strip() == hashlib.sha256(healed_payload).hexdigest()

    # The healed entry is a clean hit for the next process.
    optix_kernel._IR_CACHE.clear()
    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", _forbid_compile)
    assert optix_kernel._ir_for(_SOURCE, str(include_root)) == healed_payload


def test_corrupted_disk_file_is_not_masked_by_warm_memory_cache(cache_dir, include_root, monkeypatch):
    compiler = _FakeCompiler()
    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", compiler)
    optix_kernel._ir_for(_SOURCE, str(include_root))
    ir_file = next(iter(cache_dir.glob("*.optixir")))

    corrupted = b"corrupted on disk while RAM cache is still warm"
    ir_file.write_bytes(corrupted)
    healed = optix_kernel._ir_for(_SOURCE, str(include_root))
    assert healed != corrupted and healed == ir_file.read_bytes()
    assert len(compiler.calls) == 2, "corrupted disk IR was not recompiled"


def test_compiler_error_propagates_and_publishes_nothing(cache_dir, include_root, monkeypatch):
    def failing(source: str, output_path: str, **kwargs: object) -> str:
        raise RuntimeError("nvcc --optix-ir failed: synthetic error")

    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", failing)
    with pytest.raises(RuntimeError, match="synthetic error"):
        optix_kernel._ir_for(_SOURCE, str(include_root))
    assert list(cache_dir.glob("*.optixir")) == []
    assert list(cache_dir.glob("*.cu")) == []
    assert list(cache_dir.glob("*.tmp")) == []
    assert optix_kernel._IR_CACHE == {}


def test_concurrent_threads_compile_once(cache_dir, include_root, monkeypatch):
    compiler = _FakeCompiler(delay=0.15)
    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", compiler)
    barrier = threading.Barrier(8)

    def worker() -> bytes:
        barrier.wait(timeout=10)
        return optix_kernel._ir_for(_SOURCE, str(include_root))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _unused: worker(), range(8)))

    assert len(set(results)) == 1 and results[0]
    assert len(compiler.calls) == 1
    _assert_valid_artifacts(cache_dir, _SOURCE, results[0])


def test_concurrent_processes_compile_once(cache_dir, tmp_path):
    markers = tmp_path / "process-markers"
    markers.mkdir()
    script = textwrap.dedent("""
        import os, sys, time
        from pygpgpu.rt import optix_codegen, optix_kernel

        marker_dir = sys.argv[1]
        def slow_compile(src, out, include_dir=None, arch="sm_89", include_dirs=None):
            pid = os.getpid()
            with open(os.path.join(marker_dir, str(pid) + ".marker"), "w") as fh:
                fh.write("started")
            time.sleep(0.25)
            payload = b"shared-process-ir-payload"
            with open(out, "wb") as fh:
                fh.write(payload)
            return out
        optix_codegen.compile_to_optix_ir = slow_compile
        data = optix_kernel._ir_for("// concurrent program", "")
        print(data.hex())
    """)
    env = dict(os.environ)
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(markers)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        for _ in range(4)
    ]
    outputs = []
    for proc in procs:
        out, err = proc.communicate(timeout=120)
        assert proc.returncode == 0, err
        outputs.append(out.strip())

    assert len(set(outputs)) == 1 and outputs[0]
    assert len(list(markers.glob("*.marker"))) == 1
    ir_files = list(cache_dir.glob("*.optixir"))
    assert len(ir_files) == 1
    assert ir_files[0].read_bytes().hex() == outputs[0]
    assert list(cache_dir.glob("*.tmp")) == []


def test_real_nvcc_ir_persists_and_hits_in_a_new_process(cache_dir, monkeypatch):
    """Real ``nvcc --optix-ir`` runs once; a new process reuses its ``.optixir``."""
    if not optix_probe.sdk_include_dirs():
        pytest.skip("no OptiX SDK headers")
    if not optix_ir_key._nvcc_path():
        pytest.skip("no CUDA toolkit nvcc")

    source = optix_codegen.program_source(
        optix_codegen.launch_params_struct(["unsigned int* out;"]),
        "{ params.out[0] = 7u; }")
    real_compile = optix_codegen.compile_to_optix_ir
    nvcc_calls: List[str] = []

    def counting_compile(src: str, output_path: str,
                         include_dir: Optional[str] = None,
                         arch: str = optix_codegen.DEFAULT_ARCH,
                         include_dirs: Optional[Sequence[str]] = None) -> str:
        nvcc_calls.append(arch)
        return real_compile(src, output_path, include_dir=include_dir, arch=arch,
                            include_dirs=include_dirs)

    monkeypatch.setattr(optix_codegen, "compile_to_optix_ir", counting_compile)
    first = optix_kernel._ir_for(source, "")
    assert len(first) > 0 and len(nvcc_calls) == 1
    _assert_valid_artifacts(cache_dir, source, first)

    optix_kernel._IR_CACHE.clear()
    assert optix_kernel._ir_for(source, "") == first
    assert len(nvcc_calls) == 1, "second in-process lookup invoked nvcc again"

    # Fresh interpreter: block every `nvcc --optix-ir` subprocess and verify the
    # IR still comes back, identical byte for byte, via both entry points.
    script = textwrap.dedent("""
        import hashlib, subprocess, sys
        from pygpgpu.rt import optix_codegen, optix_kernel
        from pygpgpu.rt.optix_tracer import OptixTracer

        real_run = subprocess.run
        def guarded_run(cmd, *args, **kwargs):
            if isinstance(cmd, (list, tuple)) and "--optix-ir" in cmd:
                raise SystemExit("nvcc --optix-ir was invoked in the new process")
            return real_run(cmd, *args, **kwargs)
        subprocess.run = guarded_run

        def forbidden(*args, **kwargs):
            raise SystemExit("compile_to_optix_ir was called in the new process")
        optix_codegen.compile_to_optix_ir = forbidden
        import pygpgpu.rt.optix_tracer as ot
        ot.compile_to_optix_ir = forbidden

        source = sys.argv[1]
        ir1 = optix_kernel._ir_for(source, "")
        optix_kernel._IR_CACHE.clear()
        ir2 = OptixTracer._compile(object(), source, None)
        assert ir1 == ir2
        print(hashlib.sha256(ir1).hexdigest())
    """)
    completed = subprocess.run(
        [sys.executable, "-c", script, source],
        capture_output=True, text=True, env=dict(os.environ), timeout=180)
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert completed.stdout.strip() == hashlib.sha256(first).hexdigest()
    assert len(nvcc_calls) == 1
