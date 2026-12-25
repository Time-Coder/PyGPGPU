"""Persistent disk cache for generated OptiX IR (``.optixir``).

Both ``optix_kernel._ir_for`` and ``OptixTracer`` compile through :func:`cached_optix_ir`,
so one program is compiled by ``nvcc --optix-ir`` once per cache key rather than once per
process or per temporary directory. Artifacts live in ``pygpgpu/rt/__optixcache__`` beside
the native host library:

* ``<key>.cu`` (+ ``.cu.source-digest``) -- the generated program source and its
  SHA-256 sidecar, kept for inspection, debugging and cache-identity verification;
* ``<key>.optixir`` (+ ``.optixir.source-digest``) -- the compiled IR bytes and the
  SHA-256 of those bytes, in the ``source_paths`` digest-sidecar convention.

A disk hit requires a non-empty ``.optixir`` whose SHA-256 equals its sidecar digest;
missing, truncated or mismatched files are misses and are atomically replaced after
recompiling. Lookup, compilation and publication run under ``source_paths.write_lock``
(thread lock plus cross-process OS lock) and files are published with ``_atomic_write``.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from typing import Dict, Optional, Sequence

from typing_extensions import Protocol

from ..kernel.source_paths.locks import _ensure_directory, write_lock
from ..kernel.source_paths.writing import _stored_digest, digest_sidecar
from ..utils.files import _atomic_write
from . import optix_codegen, optix_native
from .optix_codegen import DEFAULT_ARCH
from .optix_ir_key import CACHE_FORMAT_VERSION, ir_cache_key

#: Environment variable overriding the cache directory (used by isolated tests).
CACHE_DIR_ENV = "PYGPGPU_OPTIX_CACHE_DIR"

#: Shared in-process IR cache, keyed by the full cache key (never by bare source text).
MEMORY_CACHE: Dict[str, bytes] = {}

_MEMORY_LOCK = threading.RLock()


class _CompileFn(Protocol):
    """The shape of ``optix_codegen.compile_to_optix_ir``."""

    def __call__(self, source: str, output_path: str,
                 include_dir: Optional[str] = None,
                 arch: str = DEFAULT_ARCH,
                 include_dirs: Optional[Sequence[str]] = None) -> object: ...


def cache_directory() -> str:
    """Directory holding cached OptiX IR, ``.cu`` sources and digest sidecars."""
    override = os.environ.get(CACHE_DIR_ENV, "")
    if override:
        return override
    root = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(root, optix_native.CACHE_FOLDER)


def _read_verified(path: str, allow_empty: bool = False) -> Optional[bytes]:
    """Bytes of ``path`` only when present and matching their digest sidecar."""
    if not os.path.isfile(path):
        return None
    stored = _stored_digest(path)
    if not stored:
        return None
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    if not data and not allow_empty:
        return None
    return data if hashlib.sha256(data).hexdigest() == stored else None


def _publish_artifact(path: str, payload: bytes) -> None:
    """Atomically write ``path`` and then its digest sidecar, under the caller's lock."""
    _atomic_write(path, payload)
    digest = hashlib.sha256(payload).hexdigest()
    _atomic_write(digest_sidecar(path), (digest + "\n").encode("utf-8"))


def _ensure_cu_source(cu_path: str, source: str) -> None:
    """Keep the debugging ``.cu`` copy beside the IR in step with ``source``."""
    payload = source.encode("utf-8")
    if _read_verified(cu_path, allow_empty=True) != payload:
        _publish_artifact(cu_path, payload)


def _memory_get(memory: Dict[str, bytes], key: str) -> Optional[bytes]:
    with _MEMORY_LOCK:
        return memory.get(key)


def _memory_put(memory: Dict[str, bytes], key: str, data: bytes) -> None:
    with _MEMORY_LOCK:
        memory[key] = data


def _compile_ir(compiler: _CompileFn, source: str, directory: str,
                include_dir: Optional[str], arch: str,
                clean_includes: Optional[Sequence[str]]) -> bytes:
    """Run ``compiler`` into a private scratch dir under ``directory`` and read the IR."""
    with tempfile.TemporaryDirectory(prefix=".optixir-build-", dir=directory) as scratch:
        tmp_ir = os.path.join(scratch, "program.optixir")
        if include_dir is not None or arch != DEFAULT_ARCH:
            result = compiler(source, tmp_ir, include_dir=include_dir, arch=arch,
                              include_dirs=clean_includes)
        else:
            result = compiler(source, tmp_ir, include_dirs=clean_includes)
        if isinstance(result, bytes):
            return result
        with open(tmp_ir, "rb") as handle:
            return handle.read()


def cached_optix_ir(source: str,
                    include_dirs: Optional[Sequence[str]] = None,
                    *,
                    include_dir: Optional[str] = None,
                    arch: str = DEFAULT_ARCH,
                    cache_dir: Optional[str] = None,
                    memory_cache: Optional[Dict[str, bytes]] = None,
                    compile_fn: Optional[_CompileFn] = None) -> bytes:
    """Return verified OptiX IR for ``source``, compiling with nvcc only on a miss.

    A memory hit is served only while the on-disk ``.optixir`` is still present and
    matches its digest sidecar (so on-disk corruption is never masked by RAM). Disk
    reads and compilation run inside the per-artifact ``write_lock`` so concurrent
    threads and processes compile a key at most once. Compilation errors propagate
    unchanged and nothing is published until a non-empty IR has been produced.
    """
    key = ir_cache_key(source, include_dirs=include_dirs, include_dir=include_dir,
                       arch=arch)
    memory = MEMORY_CACHE if memory_cache is None else memory_cache
    directory = cache_dir or cache_directory()
    ir_path = os.path.join(directory, f"{key}.optixir")
    cu_path = os.path.join(directory, f"{key}.cu")

    # A memory hit still requires the on-disk artifact to be present and intact:
    # a truncated or overwritten .optixir must never be bypassed via RAM.
    cached = _memory_get(memory, key)
    if cached is not None and _read_verified(ir_path) is not None:
        return cached

    _ensure_directory(directory)
    with write_lock(ir_path):
        data = _read_verified(ir_path)
        if data is not None:
            _ensure_cu_source(cu_path, source)
            _memory_put(memory, key, data)
            return data

        compiler = compile_fn if compile_fn is not None else optix_codegen.compile_to_optix_ir
        clean_includes = [d for d in include_dirs if d] if include_dirs else None
        data = _compile_ir(compiler, source, directory, include_dir, arch, clean_includes)
        if not data:
            raise RuntimeError("the OptiX IR compiler produced an empty .optixir file")
        # Sidecar after the payload, all atomic and already serialized by write_lock.
        _publish_artifact(cu_path, source.encode("utf-8"))
        _publish_artifact(ir_path, data)
        _memory_put(memory, key, data)
        return data


__all__ = [
    "CACHE_DIR_ENV",
    "CACHE_FORMAT_VERSION",
    "MEMORY_CACHE",
    "cache_directory",
    "cached_optix_ir",
    "ir_cache_key",
]
