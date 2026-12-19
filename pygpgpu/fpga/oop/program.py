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
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from .runtime import Runtime

if TYPE_CHECKING:
    from .devices import Device


class Program:
    """One HLS C++ source compiled for a platform, with one `Kernel` per function."""

    def __init__(self, source_path:str, device:"Device")->None:
        self._source_path:str = source_path
        self._device:"Device" = device
        self._artifact:Optional[str] = None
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

    @property
    def artifact_path(self)->str:
        """The synthesized `.xo` (or whatever the compiler reports it wrote)."""
        if self._artifact is None:
            with self._lock:
                if self._artifact is None:
                    self._artifact = self._compiler.compile()
        return self._artifact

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
            self._args = self._program._compiler.argument_layout(self._name)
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
        # Compile (if the cache has no artifact yet) first: `artifact_path` drives the
        # Vitis synthesis, and the "no device connected" refusal belongs to programming,
        # which is the step after the compile.
        artifact:str = self._program.artifact_path
        runtime.program(artifact)
        runtime.launch(artifact, self._name, list(args), layout=self.args)
        return None


__all__ = ["Program", "Kernel"]
