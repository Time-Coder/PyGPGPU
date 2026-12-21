"""The FPGA backend's compiled-kernel objects: Program and Kernel.

`Program` takes a generated HLS C++ source file, has it synthesized by the Vitis toolchain
(``v++ --compile --mode hls``, the offline compile, cached in the cache tree's
``__fpgacache__/vitis/`` folder), and hands out one `Kernel` per exported function. The
`Kernel` holds the argument layout (read from the generated source, which this package
owns) and the launch call, which delegates to the device's runtime (see `runtime.py`).

The split mirrors the OpenCL backend: a Program owns the build artifact, a Kernel is one
callable entry point. A launch here goes straight to the card-side runtime -- there is no
thread grid, so the work size a bracket states is not used.
"""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

from .runtime import Runtime

if TYPE_CHECKING:
    from .devices import Device


class Program:
    """One HLS C++ source compiled for a platform, with one `Kernel` per function.

    `written_names` is the translator's set of array parameters the kernel writes
    (`atomic_targets`). It is optional so existing callers keep working; when given, a
    pointer parameter not in the set is marked read-only in its `argument_layout`, so
    the Zynq transport skips copying it back after a launch.
    """

    def __init__(self, source_path:str, device:"Device",
                 written_names:Optional[Set[str]]=None,
                 written_by_kernel:Optional[Dict[str, Set[str]]]=None)->None:
        self._source_path:str = source_path
        self._device:"Device" = device
        self._artifacts:Dict[str, str] = {}
        self._written_names:Set[str] = set(written_names or ())
        # Per-top read-back flags for a multi-pass kernel: each pass writes a different
        # set of arrays, so the pass's own set decides which pointers are read-only.
        self._written_by_kernel:Dict[str, Set[str]] = {
            name: set(names) for name, names in (written_by_kernel or {}).items()}
        self._lock = threading.RLock()
        self._kernels:Dict[str, "Kernel"] = {}
        from .toolchain import HlsCompiler
        self._compiler:HlsCompiler = HlsCompiler(source_path, device)

    @property
    def source_path(self)->str:
        return self._source_path

    @property
    def device(self)->"Device":
        return self._device

    def artifact_for(self, name:str)->str:
        """The synthesized `.xo` for one top function (synthesized on first need).

        Synthesis is per top function: `syn.top` names the one the invocation builds,
        so a source holding several specializations yields one artifact per top.
        """
        with self._lock:
            artifact:Optional[str] = self._artifacts.get(name)
            if artifact is None:
                artifact = self._compiler.compile(name)
                self._artifacts[name] = artifact
            return artifact

    @property
    def artifact_path(self)->str:
        """The synthesized `.xo` of the source's first top function."""
        return self.artifact_for(self._compiler.top_name())

    @property
    def written_names(self)->Set[str]:
        """The array parameters the kernel writes (the translator's `atomic_targets`)."""
        return set(self._written_names)

    def set_written_names(self, written_names:Set[str],
                          by_kernel:Optional[Dict[str, Set[str]]]=None)->None:
        """Record the array parameters the kernel writes, after construction.

        The decorator calls this once it knows the translator's `atomic_targets` set; a
        separate setter keeps the two-argument constructor contract unchanged for
        existing callers and test doubles. `by_kernel` carries the per-top sets a
        multi-pass body needs.
        """
        self._written_names = set(written_names)
        if by_kernel is not None:
            self._written_by_kernel = {name: set(names) for name, names in by_kernel.items()}
        for kernel in self._kernels.values():
            kernel._args = {}

    @property
    def kernels(self)->Dict[str, "Kernel"]:
        names:List[str] = self._compiler.exported_names()
        if not names:
            names = [self._compiler.top_name()] if self._compiler.top_name() else []
        for name in names:
            if name and name not in self._kernels:
                self._kernels[name] = Kernel(self, name)
        return self._kernels

    def _known_name(self, name:str)->bool:
        return name in self._kernels or self._compiler.declares(name)

    def __getitem__(self, name:str)->"Kernel":
        if name not in self._kernels:
            self._kernels[name] = Kernel(self, name)
        return self._kernels[name]

    def __getattr__(self, name:str)->object:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._kernels or self._compiler.declares(name):
            return self[name]
        raise AttributeError(f"the HLS program declares no kernel {name!r}")


class Kernel:
    """One HLS entry point of a `Program`, launchable with an argument tuple."""

    def __init__(self, program:Program, name:str)->None:
        self._program:Program = program
        self._name:str = name
        self._args:Dict[str, object] = {}
        self.type_checked:bool = False

    @property
    def args(self)->Dict[str, object]:
        """The bindable parameters, keyed by name (the shared launch surface)."""
        if not self._args:
            written:Set[str] = self._program._written_by_kernel.get(
                self._name, self._program.written_names)
            self._args = self._program._compiler.argument_layout(
                self._name, written_names=written)
        return self._args

    @args.setter
    def args(self, args:Dict[str, object])->None:
        self._args = args

    @property
    def name(self)->str:
        return self._name

    @property
    def program(self)->Program:
        return self._program

    def __getitem__(self, item:object)->"Kernel":
        """A work-size bracket is accepted and ignored: an HLS kernel loops itself."""
        return self

    def __call__(self, *args:object, **kwargs:object)->object:
        return self._launch(args)

    def launch(self, *args:object, **kwargs:object)->object:
        """Non-blocking spelling: returns a settled future carrying the launch's answer."""
        from ...futures import Future
        future:Future = Future()
        try:
            result:object = self._launch(args)
        except BaseException as error:
            future.set_exception(error)
            return future
        future.set_result(result)
        return future

    def _launch(self, args:Tuple[object, ...])->object:
        device:"Device" = self._program.device
        runtime:Runtime = device.runtime
        # Synthesize THIS top function's artifact if it is not cached yet, then hand it
        # to the runtime. The artifact belongs to the top, not to the source file: a
        # source with several tops has one `.xo` per top.
        artifact:str = self._program.artifact_for(self._name)
        runtime.program(artifact)
        runtime.launch(artifact, self._name, list(args), layout=self.args)
        return None


__all__ = ["Program", "Kernel"]
