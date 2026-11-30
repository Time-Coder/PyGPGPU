# The examples wired into pytest, by subprocess.
#
# AGENTS.md names the numbered scripts in `examples/` the package's end-to-end smoke
# tests -- and until this module existed, nothing executed them automatically. Each test
# here runs one script in its own interpreter and checks the exit code (and, where a
# script prints a verdict line, that line). Subprocess, not import: every script is
# standalone by design (a docstring plus a main), several install an import hook
# (`kernel_import`), and one script's module globals must not leak into the next --
# the process boundary is what keeps a leftover `kimport.install()` from changing what
# another example's `from kernel_import import ...` resolves.
#
# The selection is "no GUI, no viewer, no minute-scale render", per the plan doc:
#
# - IN: the numbered tours (01-11, 13-16, 19-21), the GPU-Puzzles exercises, and the
#   digital-image-processing kernels -- every one asserts its own numbers and exits 0;
# - OUT: the viewers (`image_viewer.py`, `fractal_viewer.py`, `shadertoy_viewer.py`,
#   the Mandelbrot/ray-tracing viewers -- they open a window or need PySide6), the
#   render scripts that write image files at screen sizes (Mandelbrot.py draws an
#   8000-pixel image), the GPU-Puzzles-style scene scripts whose value is *looking*
#   at the output (shadertoy/), and 17/18, whose whole subject is Metal (refused
#   off Apple silicon, exit 2 by design).
#
# A script that names a backend explicitly (06/07 name opencl, 10 names opencl) still
# runs everywhere: it either finds the runtime (the dev machines, the Tier-1 hardware
# runners) or fails with the backend's own missing-runtime error, which IS the honest
# smoke answer for this machine. The interpreter-only scripts (11_python_backend,
# GPU-Puzzles) run on every machine, including Tier-0's GPU-less CI.
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"

#: Scripts run as `python examples/<name>.py`. One subprocess each: importing the
#: framework costs what it costs, and the isolation is the point (see the module
#: docstring). The timeout is generous because a device backend compiles on first
#: use (a cold HIP cache has taken minutes per kernel); the compile cache makes the
#: warm runs seconds.
SCRIPTS = [
    "01_basic_kernel.py",
    "02_backend_device_selection.py",
    "03_nd_loop_and_class_method.py",
    "04_vector_types.py",
    "05_gnp_zero_copy_and_atomics.py",
    "06_handwritten_kernels.py",
    "07_low_level_oop.py",
    "08_compare_backends.py",
    "09_reduction.py",
    "10_async_launch.py",
    "11_python_backend.py",
    "11_returns_and_scope.py",
    "13_image.py",
    "14_heterogeneous_data.py",
    "15_kernel_import.py",
    "16_scientific_math.py",
    "19_device_resident_arrays.py",
    "20_inline_kernel.py",
    "21_random_numbers.py",
]

#: The GPU-Puzzles exercises: ten standalone puzzles, each asserting its own answer
#: against a serial spec (`map_spec`) -- the interpreter backend carries them on any
#: machine, a device backend exercises them for real.
PUZZLES = [
    "GPU-Puzzles/Puzzle1_Map.py",
    "GPU-Puzzles/Puzzle2_Zip.py",
    "GPU-Puzzles/Puzzle3_Guards.py",
    "GPU-Puzzles/Puzzle4_Map2D.py",
    "GPU-Puzzles/Puzzle5_Broadcast.py",
    "GPU-Puzzles/Puzzle6_Blocks.py",
    "GPU-Puzzles/Puzzle7_Blocks2D.py",
    "GPU-Puzzles/Puzzle8_Shared.py",
    "GPU-Puzzles/Puzzle9_Pooling.py",
    "GPU-Puzzles/Puzzle10_DotProduct.py",
]

#: The digital-image-processing scripts are NOT run as subprocesses, and that is
#: deliberate: every one ends in `imshow(...)`, whose application-owned event loop
#: runs through `atexit` at interpreter exit and waits for the user to close the
#: window -- a subprocess run never returns, offscreen platform included (verified).
#: Their import surface and their kernel definitions are still pinned, by importing
#: the scripts' *computation* module (`image_processing`) and the viewer module in
#: a live process: the failure this catches is a broken import or a kernel the
#: translator refuses, which is what these files contribute that the viewer does not.
IMAGE_PROCESSING_MODULE = "digital_image_processing/image_processing.py"

#: Scripts that print a verdict line this suite checks, beyond the exit code. A
#: script whose whole point is a printed agreement ("all backends agree element for
#: element: True") gets that line pinned -- a wrong answer must not pass because the
#: process still exited 0.
VERDICTS = {
    "13_image.py": "all backends agree element for element: True",
    "20_inline_kernel.py": "ok",
}

TIMEOUT_SECONDS = 900


def _run(script: str) -> subprocess.CompletedProcess:
    """Run one example script, from the repo root, with a bounded wait."""
    return subprocess.run(
        [sys.executable, str(EXAMPLES_DIR / script)],
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        cwd=str(EXAMPLES_DIR.parent),
        # The examples print UTF-8 verdicts; force the child's encoding so the
        # capture never depends on a console codepage.
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
    )


@pytest.mark.parametrize("script", SCRIPTS)
def test_the_script_runs_and_prints_its_verdict(script: str) -> None:
    result = _run(script)
    assert result.returncode == 0, (
        f"{script} exited {result.returncode}\n--- stdout tail ---\n"
        f"{result.stdout[-2000:]}\n--- stderr tail ---\n{result.stderr[-2000:]}")
    expected = VERDICTS.get(script)
    if expected is not None:
        assert expected in result.stdout, (
            f"{script} printed no {expected!r} verdict; stdout tail:\n{result.stdout[-1500:]}")


@pytest.mark.parametrize("script", PUZZLES)
def test_the_puzzle_passes_its_own_asserts(script: str) -> None:
    result = _run(script)
    assert result.returncode == 0, (
        f"{script} exited {result.returncode}\n--- stdout tail ---\n"
        f"{result.stdout[-1500:]}\n--- stderr tail ---\n{result.stderr[-1500:]}")


def test_the_image_processing_module_imports_and_compiles_its_kernels() -> None:
    """The DIP folder's computation half, without its viewer half.

    `image_processing.py` imports PySide6 transitively (`image_viewer` sits beside it
    in the folder and the scripts import both), so the import is skipped on a machine
    without the dev extra -- the honest mark, the same one Tier-0's PySide6 test uses.
    A device backend is needed for the kernels to actually compile; on a GPU-less
    machine the import still pins the module resolves.
    """
    pytest.importorskip("PySide6.QtWidgets")
    module_dir = EXAMPLES_DIR / "digital_image_processing"
    sys.path.insert(0, str(module_dir))
    try:
        # Imported through a sys.path entry the static checker does not model
        # (the module lives beside the scripts it serves, not in a package), so
        # the import is spelled through importlib to keep `ty check` honest
        # rather than silenced: the unresolved-import error would otherwise be
        # a real diagnostic this suite has no business waving through.
        import importlib  # noqa: PLC0415

        image_processing_module: object = importlib.import_module("image_processing")
        kernels = [name for name in dir(image_processing_module) if not name.startswith("_")]
        assert "down_sampling" in kernels
        assert "gamma" in kernels
    finally:
        sys.path.remove(str(module_dir))
