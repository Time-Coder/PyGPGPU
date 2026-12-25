"""Persistent Metal offline compilation artifacts under the ``__metalcache__`` root.

An MSL program's source is already a generated file under ``__metalcache__``.  This module
keeps the offline compiler's own artifacts beside it, keyed by the source text and compile
options:

* ``<root>/pykernels/__metalcache__/<key>.metal`` -- a kernel copy of the compiled source;
* ``<root>/pykernels/__metalcache__/<key>.air`` -- ``xcrun metal -c`` output;
* ``<root>/pykernels/__metalcache__/<key>.metallib`` -- ``xcrun metallib`` output;
* ``.source-digest`` sidecars for each payload.

The helper is backend-local and deliberately uses atomic writes plus ``write_lock`` so a
second process or thread either reuses a verified artifact or publishes a complete one.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
from typing import Optional, Sequence

from ...kernel.source_paths.locks import _ensure_directory, write_lock
from ...kernel.source_paths.writing import _stored_digest, digest_sidecar
from ...utils.files import _atomic_write
from .compile_options import CompileOptions

_MEMORY_LOCK = threading.RLock()
_MEMORY_CACHE: dict[str, bytes] = {}
_HEADER_DIGEST_MEMO: dict[tuple[str, int, int], str] = {}


def _tool_count(executable: str) -> Optional[str]:
    path = shutil.which(executable) or (shutil.which("xcrun") if executable.startswith("xcrun") else None)
    if not path:
        return None
    try:
        stat = os.stat(path)
        return f"{os.path.normcase(os.path.abspath(path))}:{stat.st_size}:{stat.st_mtime_ns}"
    except OSError:
        return None


def _header_digests(include_dirs: Sequence[str]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for directory in include_dirs:
        if not directory or not os.path.isdir(directory):
            continue
        for root, dirs, names in os.walk(directory):
            dirs.sort()
            for name in sorted(names):
                if not name.endswith((".h", ".hpp", ".metal")):
                    continue
                path = os.path.join(root, name)
                if not os.path.isfile(path):
                    continue
                normalized = os.path.normcase(os.path.abspath(path))
                if normalized in seen:
                    continue
                seen.add(normalized)
                # Compiler artifacts and digest sidecars are outputs, not MSL headers;
                # counting them would change the key after the first cache publication.
                if "/__metalcache__/" in normalized.replace("\\", "/"):
                    continue
                if name.endswith(".source-digest"):
                    continue
                try:
                    stat = os.stat(path)
                    memo_key = (normalized, int(stat.st_size), int(stat.st_mtime_ns))
                    with _MEMORY_LOCK:
                        memo = _HEADER_DIGEST_MEMO.get(memo_key)
                    if memo is None:
                        with open(path, "rb") as handle:
                            memo = hashlib.sha256(handle.read()).hexdigest()
                        with _MEMORY_LOCK:
                            _HEADER_DIGEST_MEMO[memo_key] = memo
                except OSError:
                    continue
                found.append((normalized, memo))
    return sorted(found)


def compile_key(source: str, file_name: str, options: Optional[CompileOptions],
                include_dirs: Sequence[str] = ()) -> str:
    """Content identity of one offline Metal compile."""
    source_dir = os.path.dirname(os.path.abspath(file_name))
    cache_root = os.path.dirname(source_dir)
    material = {
        "format": 1,
        "file_name": os.path.normcase(os.path.abspath(file_name)),
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "options": (
            None if options is None else {
                "language_version": options.language_version,
                "fast_math": options.fast_math,
                "math_mode": options.math_mode,
                "macros": options.macros,
            }),
        "include_dirs": [os.path.normcase(os.path.abspath(d)) for d in include_dirs],
        "headers": _header_digests(list(include_dirs)),
        "cache_root": os.path.normcase(os.path.abspath(cache_root)),
        "tools": [_tool_count("xcrun"), _tool_count("metal"), _tool_count("metallib")],
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def cache_base(source_dir: str) -> str:
    """The artifact directory beside a generated ``__metalcache__/pykernels`` source."""
    path = os.path.abspath(source_dir)
    if os.path.basename(path) == "pykernels":
        return os.path.join(path, "__metalcache__")
    if os.path.basename(path) == "__metalcache__":
        return os.path.join(path, "__metalcache__")
    return os.path.join(os.path.dirname(path), "__metalcache__")


def _verified(path: str, allow_empty: bool = False) -> Optional[bytes]:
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


def _publish(path: str, payload: bytes) -> None:
    _atomic_write(path, payload)
    _atomic_write(digest_sidecar(path), (hashlib.sha256(payload).hexdigest() + "\n").encode("utf-8"))


def _run_tools(source_path: str, source_dir: str, cache_root: str,
               options: Optional[CompileOptions], air_path: str, lib_path: str) -> None:
    """Compile one temporary source file with issue_diagnostics."""
    complete = subprocess.run(
        ["xcrun", "metal", "-c", source_path, "-o", air_path,
         "-fno-fast-math", "-I", cache_root, "-I", source_dir],
        capture_output=True, text=True, timeout=300,
        cwd=source_dir if os.path.isdir(source_dir) else None)
    if complete.returncode != 0 or not os.path.isfile(air_path):
        raise RuntimeError(
            f"compiling {source_path} failed (xcrun metal): "
            f"{(complete.stderr or complete.stdout).strip()}")
    bundle = subprocess.run(
        ["xcrun", "metallib", air_path, "-o", lib_path],
        capture_output=True, text=True, timeout=300)
    if bundle.returncode != 0 or not os.path.isfile(lib_path):
        raise RuntimeError(
            f"compiling {source_path} failed (xcrun metallib): "
            f"{(bundle.stderr or bundle.stdout).strip()}")


def cached_metallib(source: str, file_name: str, options: Optional[CompileOptions],
                    include_dirs: Sequence[str] = ()) -> bytes:
    """Compile or reuse one Metal library, keeping source/air/metallib on disk."""
    key = compile_key(source, file_name, options, include_dirs)
    source_dir = os.path.dirname(os.path.abspath(file_name))
    base = cache_base(source_dir)
    _ensure_directory(base)
    source_dir = os.path.abspath(source_dir)
    metal_path = os.path.join(base, key + ".metal")
    air_path = os.path.join(base, key + ".air")
    lib_path = os.path.join(base, key + ".metallib")
    source_payload = source.encode("utf-8")
    with _MEMORY_LOCK:
        cached = _MEMORY_CACHE.get(key)
    if cached is not None and _verified(lib_path) is not None:
        if _verified(metal_path, allow_empty=True) != source_payload:
            _publish(metal_path, source_payload)
        return cached
    with write_lock(lib_path):
        data = _verified(lib_path)
        if data is not None:
            if _verified(metal_path, allow_empty=True) != source_payload:
                _publish(metal_path, source_payload)
            with _MEMORY_LOCK:
                _MEMORY_CACHE[key] = data
            return data
        # Compile inside a scratch directory beside the source artifact, then publish
        # every intermediate and final payload atomically with its digest sidecar.
        cache_root = os.path.dirname(source_dir)
        with tempfile.TemporaryDirectory(prefix=".metal-build-", dir=base) as scratch:
            scratch_source = os.path.join(scratch, os.path.basename(file_name))
            source_name = os.path.basename(file_name)
            if not source_name:
                source_name = os.path.basename(os.path.abspath(file_name))
                scratch_source = os.path.join(scratch, source_name)
            scratch_air = os.path.join(scratch, "program.air")
            scratch_lib = os.path.join(scratch, "program.metallib")
            with open(scratch_source, "w", encoding="utf-8") as handle:
                handle.write(source)
            _run_tools(scratch_source, source_dir, cache_root, options, scratch_air,
                       scratch_lib)
            with open(scratch_air, "rb") as handle:
                air_bytes = handle.read()
            with open(scratch_lib, "rb") as handle:
                data = handle.read()
        if not data:
            raise RuntimeError("the Metal compiler produced an empty .metallib")
        _publish(metal_path, source_payload)
        _publish(air_path, air_bytes)
        _publish(lib_path, data)
        with _MEMORY_LOCK:
            _MEMORY_CACHE[key] = data
        return data
