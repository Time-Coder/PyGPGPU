"""The driver is initialized on a background thread, and a call waits for it.

Three things are pinned here:

* importing a backend package does NOT block on the runtime load (`cuInit` alone is ~600ms
  on a warm machine, and it is a GIL-releasing C call, so it belongs off the import path);
* a driver call made before that initialization finished waits for it and then works --
  the wait is the whole synchronization story, and it must never deadlock;
* a machine without the runtime still imports the backend package, and the failure
  surfaces at the call with the driver's own error.

The tests run in subprocesses: the driver state is per-process and the import hook is
installed once, so a fresh process is the only honest way to observe the import timing.
The first two need the runtime itself (the background thread only stays observable while
a real driver load is in flight, and `Devices[0]` is a real device), so they guard with
requires_backend; the third simulates the missing runtime itself and runs everywhere.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap

from conftest import requires_backend


def _run(script:str, timeout:int=300)->subprocess.CompletedProcess:
    completed = subprocess.run([sys.executable, "-c", textwrap.dedent(script)],
                               capture_output=True, text=True, timeout=timeout)
    assert completed.returncode == 0, (
        f"script failed:\n{completed.stdout}\n{completed.stderr[-3000:]}")
    return completed


def test_the_import_does_not_wait_for_the_driver():
    """`import pygpgpu.cuda` does not run the runtime load on the importing thread.

    The import is cheap because the load happens *elsewhere*: module loading runs on the
    importing thread and `cuInit` runs on a named background thread, so the two overlap.
    Timing alone cannot pin this -- a machine whose module loading is slower than its
    driver load shows a large import either way, and a synchronously initialized driver
    shows a large import too -- so the assertion is on the mechanism: the thread exists,
    it is not the caller, and it is the one that owns the initialization. The mechanism
    is only observable while a real driver load is in flight (a load that fails in
    milliseconds leaves the thread dead before the first enumerate), so this needs the
    runtime; the no-runtime contract is the next test's, which simulates it.
    """
    requires_backend("cuda")
    completed = _run("""
        import threading
        import pygpgpu.cuda
        mine = threading.current_thread()
        init_threads = [t for t in threading.enumerate()
                        if t.name == "pygpgpu-cuda-init"]
        assert init_threads, "the driver initialization was not started at import"
        thread = init_threads[0]
        assert thread is not mine, "the driver initialization ran on the importing thread"
        print("init thread:", thread.name)
    """)
    assert "init thread: pygpgpu-cuda-init" in completed.stdout


def test_a_call_waits_for_the_initialization_and_works():
    """A driver call issued right after the import waits, then succeeds.

    The deadlock this guards against is the obvious one: the background thread runs the
    initialization, and the initialization itself must not wait for the background thread.
    """
    requires_backend("cuda")
    completed = _run("""
        import pygpgpu.cuda
        from pygpgpu.cuda.oop.devices import Devices
        device = Devices[0]
        assert device.name, "the device has no name"
        print("device:", device.name)
    """)
    assert "device:" in completed.stdout


def test_a_missing_runtime_still_imports_and_fails_at_the_call():
    """The deferred-failure contract, at the driver level.

    The package imports without the runtime, and the first call raises the driver's own
    error -- not a wrapped one, and not at import time.
    """
    completed = _run("""
        import ctypes
        import platform
        real = ctypes.CDLL
        # The driver's own DLL name differs per platform (nvcuda.dll on Windows,
        # libcuda.so on Linux, libcuda.dylib on macOS), so the simulation matches
        # whichever stem this machine would really load -- 'libcuda' covers both
        # the .so and the .dylib spelling without matching anything else.
        target = 'nvcuda' if platform.system() == 'Windows' else 'libcuda'

        def fake(name, *args, **kwargs):
            if isinstance(name, str) and target in name.lower():
                raise OSError('simulated: ' + target + ' not found')
            return real(name, *args, **kwargs)

        ctypes.CDLL = fake

        import pygpgpu.cuda
        from pygpgpu.cuda.driver.cuda import MetaCUDA, _wait_ready

        # The initialization runs on a background thread started at import, so the
        # recorded failure appears a moment *after* the import returns. A test that
        # read it immediately raced the thread and saw None; waiting is what a
        # caller's first driver call does anyway, so the contract under test --
        # "the failure is recorded, not raised" -- is unchanged.
        _wait_ready()
        assert MetaCUDA.last_init_error is not None, "the failure was not recorded"

        from pygpgpu.cuda.oop.devices import Devices
        try:
            list(Devices)
        except OSError as error:
            assert target in str(error), error
            print("raised at use:", type(error).__name__)
        else:
            raise AssertionError('the missing runtime was not raised at use')
    """)
    assert "raised at use:" in completed.stdout


def test_the_mechanism_is_not_part_of_the_public_surface():
    """A user never starts the initialization or waits for it -- the library does both.

    The helpers exist, but as private names: they are not exported without the
    underscore, so an editor's completion does not offer them and `from ... import *`
    does not bring them in.
    """
    import pygpgpu.cuda
    import pygpgpu.hip
    import pygpgpu.metal
    import pygpgpu.opencl

    for package in (pygpgpu.cuda, pygpgpu.hip, pygpgpu.metal, pygpgpu.opencl):
        for name in dir(package):
            assert not (("init" in name.lower() or "ready" in name.lower()
                         or "wait" in name.lower()) and not name.startswith("_")), \
                f"{package.__name__}.{name} is public but is an internal helper"
        # `from package import *` must not hand the helpers out either.
        namespace:dict = {}
        exec(f"from {package.__name__} import *", namespace)  # noqa: S102 - the package itself
        for name in namespace:
            assert not name.startswith("_start_"), f"{name} was exported publicly"


def test_a_missing_runtime_probes_silently():
    """A backend the probe walks and fails to load is RECORDED, never printed.

    The device probe (`_probe_backend`) imports every backend package in the probe
    order to enumerate its devices, so a machine with only OpenCL initializes the
    CUDA, NVRTC and HIP drivers too -- and every one of them fails at its DLL load.
    Their `init()` used to print a `warning: could not pre-bind ...` line under
    `print_info` (the default), so every kernel decoration on an OpenCL-only machine
    announced three backends the script never asked for. The contract is now the one
    OpenCL and Metal always kept: the failure lands in `last_init_error` (which the
    probe's `_probe_failure_of` and the all-backends-absent diagnostic read) and
    nothing is printed -- a missing runtime is a fact about the machine, not a
    warning about the user's script.

    Runs in a subprocess with the CUDA/HIP/NVRTC loads simulated, so the shape is
    exercised on a machine that really has the runtimes too.
    """
    completed = _run("""
        import ctypes
        real = ctypes.CDLL

        def fake(name, *args, **kwargs):
            if isinstance(name, str) and any(t in name.lower() for t in
                    ("nvcuda", "libcuda.so", "amdhip64", "libamdhip64", "nvrtc")):
                raise OSError("simulated: " + name + " not found")
            return real(name, *args, **kwargs)

        ctypes.CDLL = fake

        import pygpgpu
        from pygpgpu.kernel.decorator.devices import _probe_backend

        # The probe is what a kernel decoration and every bracket-less launch run:
        # it walks the whole order, importing each backend package.
        assert _probe_backend("cuda") is None
        assert _probe_backend("hip") is None

        from pygpgpu.cuda.driver.cuda import MetaCUDA
        from pygpgpu.cuda.driver.nvrtc import MetaNVRTC
        from pygpgpu.hip.driver.hip import MetaHIP

        # Every failure was recorded for the diagnostic, not dropped.
        assert MetaCUDA.last_init_error is not None, "the CUDA failure was not recorded"
        assert MetaNVRTC.last_init_error is not None, "the NVRTC failure was not recorded"
        assert MetaHIP.last_init_error is not None, "the HIP failure was not recorded"
        print("RECORDED-AND-QUIET")
    """)
    assert "RECORDED-AND-QUIET" in completed.stdout
    assert "warning" not in completed.stdout.lower(), (
        f"the probe printed a load warning:\n{completed.stdout}")
