"""Compilation identity for cached OptiX IR (``.optixir``).

The cache key digests the program source, ``arch``, the SDK and caller include
directories, the contents of the headers compilation reads (both SDK headers and local
``#include`` files resolved from ``include_dirs``), and the ``nvcc`` toolchain version.
Any change to one of these inputs produces a different key, so a stale ``.optixir``
can never be served after a source, arch, SDK/header or compiler change.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

from . import optix_codegen, optix_native, optix_probe
from .optix_codegen import DEFAULT_ARCH

#: Bump when the compilation flags or cache record format change incompatibly.
CACHE_FORMAT_VERSION = 1

_INCLUDE_RE = re.compile(r"^\s*#\s*include\s*[<\"]([^>\"]+)[>\"]", re.MULTILINE)


@functools.lru_cache(maxsize=8)
def _nvcc_version_text(nvcc: str, stamp: Tuple[int, int]) -> str:
    """``nvcc --version`` output for one executable version, memoized by file stamp."""
    del stamp  # part of the memo key only: a replaced nvcc re-queries its version
    try:
        completed = subprocess.run(
            [nvcc, "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable:{type(exc).__name__}"
    return f"{completed.returncode}:{completed.stdout.strip()}:{completed.stderr.strip()}"


def _nvcc_path() -> str:
    """Path to the ``nvcc`` ``compile_to_optix_ir`` runs (PATH first, toolkit second)."""
    on_path = shutil.which("nvcc")
    if on_path:
        return on_path
    toolkit_bin = optix_native._toolkit_bin()
    if toolkit_bin is not None:
        for name in ("nvcc.exe", "nvcc"):
            candidate = os.path.join(toolkit_bin, name)
            if os.path.isfile(candidate):
                return candidate
    return ""


def _file_stamp(path: str) -> Tuple[int, int]:
    try:
        stat = os.stat(path)
        return int(stat.st_size), int(stat.st_mtime_ns)
    except OSError:
        return (0, 0)


def _toolchain_id() -> str:
    """Serializable identity of the CUDA compiler toolchain."""
    nvcc = _nvcc_path()
    stamp = _file_stamp(nvcc) if nvcc else (0, 0)
    material = {
        "nvcc": os.path.normcase(os.path.abspath(nvcc)) if nvcc else "",
        "nvcc_stamp": list(stamp),
        "cuda_path": os.environ.get("CUDA_PATH", ""),
        "cuda_home": os.environ.get("CUDA_HOME", ""),
        "nvcc_version": _nvcc_version_text(nvcc, stamp) if nvcc else "not-found",
    }
    return json.dumps(material, sort_keys=True, separators=(",", ":"))


def _file_sha256(path: str) -> str:
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return "unreadable"


def _sdk_headers_digest(sdk_include: Optional[str]) -> str:
    """Content digest of the SDK headers, so an SDK update invalidates cached IR."""
    if not sdk_include or not os.path.isdir(sdk_include):
        return ""
    hasher = hashlib.sha256()
    for root, dirs, names in os.walk(sdk_include):
        dirs.sort()
        for name in sorted(names):
            if not name.endswith((".h", ".hpp")):
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, sdk_include).replace("\\", "/")
            hasher.update(rel.encode("utf-8"))
            hasher.update(_file_sha256(path).encode("ascii"))
    return hasher.hexdigest()


def _search_dirs(directory: str, search_roots: Sequence[str]) -> List[str]:
    """Folders searched for a quoted include written inside ``directory``."""
    candidates: List[str] = []
    if directory:
        candidates.append(directory)
    for root in search_roots:
        candidates.extend((
            root,
            os.path.join(root, "include"),
            os.path.join(os.path.dirname(root), "include"),
        ))
    return candidates


def _local_header_digests(source: str, include_dirs: Sequence[str]) -> List[Tuple[str, str]]:
    """Digests of local headers ``source`` includes (transitively) via ``include_dirs``."""
    roots = [os.path.normcase(os.path.abspath(d)) for d in include_dirs if d]
    found: Dict[str, str] = {}
    queue: List[Tuple[str, str]] = [("", source)]
    while queue:
        current_dir, text = queue.pop(0)
        for match in _INCLUDE_RE.finditer(text):
            rel = match.group(1)
            for base in _search_dirs(current_dir, roots):
                candidate = os.path.normcase(os.path.abspath(os.path.join(base, rel)))
                if candidate in found or not os.path.isfile(candidate):
                    continue
                found[candidate] = _file_sha256(candidate)
                try:
                    with open(candidate, "r", encoding="utf-8", errors="replace") as handle:
                        nested = handle.read()
                except OSError:
                    nested = ""
                queue.append((os.path.dirname(candidate), nested))
                break
    return sorted(found.items())


def _normalized_dirs(directories: Sequence[str]) -> List[str]:
    return [os.path.normcase(os.path.abspath(d)) for d in directories if d]


def ir_cache_key(source: str, include_dirs: Optional[Sequence[str]] = None,
                 include_dir: Optional[str] = None,
                 arch: str = DEFAULT_ARCH) -> str:
    """The SHA-256 cache key for one program source and compilation environment."""
    sdk_include = include_dir or optix_codegen._sdk_include_dir()
    directories = _normalized_dirs(list(include_dirs or ()))
    material = {
        "format": CACHE_FORMAT_VERSION,
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "arch": arch,
        "sdk_include": (os.path.normcase(os.path.abspath(sdk_include))
                        if sdk_include else ""),
        "sdk_includes": _normalized_dirs(optix_probe.sdk_include_dirs()),
        "include_dirs": directories,
        "sdk_headers_sha256": _sdk_headers_digest(sdk_include),
        "local_headers": _local_header_digests(source, list(include_dirs or ())),
        "toolchain": _toolchain_id(),
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = ["CACHE_FORMAT_VERSION", "ir_cache_key"]
