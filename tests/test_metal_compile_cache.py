"""Metal offline compilation cache: generated source, AIR, metallib and digest sidecars."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import pytest

from pygpgpu.metal.oop import compile_cache
from pygpgpu.metal.oop.compile_options import CompileOptions
from pygpgpu.metal.oop.program import _compile_offline


def _fake_xcrun(monkeypatch: pytest.MonkeyPatch, calls: List[str]) -> None:
    import subprocess

    class Completed:
        def __init__(self, code: int = 0) -> None:
            self.returncode = code
            self.stdout = ""
            self.stderr = "failure" if code else ""

    def run(command: Sequence[str], **kwargs: object) -> Completed:
        calls.append(command[1])
        if command[1] == "metal":
            air = command[command.index("-o") + 1]
            Path(air).write_bytes(b"AIR:" + Path(command[command.index("-c") + 1]).read_bytes())
            return Completed()
        if command[1] == "metallib":
            air = command[command.index("-o") - 1]
            lib = command[command.index("-o") + 1]
            Path(lib).write_bytes(b"LIB:" + Path(air).read_bytes())
            return Completed()
        return Completed(1)

    monkeypatch.setattr(subprocess, "run", run)


def _source(tmp_path: Path) -> Path:
    source_dir = tmp_path / "__metalcache__" / "pykernels"
    source_dir.mkdir(parents=True)
    return source_dir / "kernel.metal"


def test_second_call_uses_persisted_source_air_and_metallib(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_path = _source(tmp_path)
    calls: List[str] = []
    _fake_xcrun(monkeypatch, calls)
    source = "kernel void k(device float* out [[buffer(0)]]) {}\n"

    first = _compile_offline(source, str(source_path), None)
    second = _compile_offline(source, str(source_path), None)

    assert first == second
    assert calls == ["metal", "metallib"]
    artifact_dir = tmp_path / "__metalcache__" / "pykernels" / "__metalcache__"
    artifact_dir = tmp_path / "__metalcache__" / "pykernels" / "__metalcache__"
    assert len(list(artifact_dir.glob("*.metal"))) == 1
    assert len(list(artifact_dir.glob("*.air"))) == 1
    assert len(list(artifact_dir.glob("*.metallib"))) == 1
    for path in artifact_dir.iterdir():
        if path.name.endswith(".source-digest"):
            assert len(path.read_text(encoding="utf-8").strip()) == 64
    compile_cache._MEMORY_CACHE.clear()


def test_cache_key_changes_with_source_and_options(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_path = _source(tmp_path)
    calls: List[str] = []
    _fake_xcrun(monkeypatch, calls)
    base = compile_cache.compile_key("void a() {}", str(source_path), None)
    changed = compile_cache.compile_key("void b() {}", str(source_path), None)
    options = compile_cache.compile_key(
        "void a() {}", str(source_path), CompileOptions(language_version=30))
    assert len({base, changed, options}) == 3
    compile_cache._MEMORY_CACHE.clear()
