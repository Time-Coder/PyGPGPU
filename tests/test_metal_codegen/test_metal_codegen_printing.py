"""The printing tests, split out of `test_metal_codegen.py`.

The subject is printing.
"""
from __future__ import annotations

from typing import Any

from _helpers.test_metal_codegen_helpers import (
    generate,
    printer,
)

import numpy as np
import pytest


def test_print_writes_output_records_on_metal() -> None:
    """A Metal print site writes a record, not a printf.

    Metal's printf goes to a log only a completion-handler block can read,
    which this bridge cannot receive -- so the generated call sites write into
    the launch's own output buffer instead: one atomic allocation from the head
    counter, then the leaf id and the value's words. The host renders the text
    after the launch (`metal/oop/printout.py`), which is what the OpenCL/CUDA
    paths get from their runtimes' own printf buffers for free.
    """
    source = generate(printer, 2)
    # No printf anywhere: the log channel is not reachable from the host.
    assert "printf" not in source
    # The allocator, the capacity guard, and the leaf id in the record.
    assert "atomic_fetch_add_explicit(&_print_head[0], 1u," in source
    assert "if (_pr < 4096u)" in source
    assert "_r[0] = 0u;" in source
    # The float value travels as its double bits (two words per real).
    assert "as_type<uint2>((double" in source
    # The buffer parameters and the stride scalar are in the signature.
    assert "device atomic_uint* _print_head" in source
    assert "device uint* _print_buf" in source
    assert "uint _print_stride" in source

    # The backends whose runtimes drain printf keep generating it.
    for backend in ("opencl", "cuda"):
        source = generate(printer, 2, backend)
        assert "printf" in source


def test_two_print_sites_share_one_stride() -> None:
    """The record stride is the kernel's widest site, not the first site's.

    One output buffer serves every print() call, so a second site with more
    value words raises the stride the first site's offset multiply uses -- the
    stride is a launch scalar for exactly this reason, and the host renderer
    walks every record with it.
    """
    from pygpgpu.kernel.decorator import infer_ctype
    from pygpgpu.kernel.translator import FunctionTranslator

    def two_sites(x, n, out):
        for i in range(out.shape[0]):
            print("x", x[i])
            print(x[i], n[i])
            out[i] = x[i]

    x = np.zeros(8, np.float32)
    types = [infer_ctype(x), infer_ctype(np.zeros(8, np.int32)),
             infer_ctype(x)]
    translator = FunctionTranslator(two_sites, types, "metal", lambda name: None,
                                    {}, is_kernel=True, launch_backend="metal")
    translator.translate()
    source = "\n".join(piece for _, piece in translator.render_kernels("k"))
    # The second site (a real's two words + an int's one) is the widest, so
    # both sites' records use its stride.
    assert translator.print_stride == 4
    assert source.count("atomic_fetch_add_explicit(&_print_head[0], 1u,") == 2
    assert "_print_buf + _pr * 4u" in source
    # The leaf ids are global across sites: the first site's leaves number
    # from 0 and the second site's carry on from where they ended.
    assert "_r[0] = 0u;" in source
    first_count:int = len(translator.print_leaf_formats) - 24
    assert f"_r[0] = {first_count}u;" in source


def _helper_that_prints(v):
    print(v)
    return v * 2.0


def test_a_helper_that_prints_is_refused_on_metal(tmp_path: Any, monkeypatch) -> None:
    """A device helper has no output buffer of its own.

    print() on Metal writes into the *kernel's* record buffer, which reaches a
    helper only as another kernel parameter -- and the helper machinery does
    not thread one through. The OpenCL/CUDA paths print through their runtimes'
    own channel, which a helper reaches for free, so this is a Metal-only
    refusal with the move-it-into-the-body fix in the message.
    """
    import pygpgpu.metal.oop.program as program_module
    from pygpgpu.kernel.decorator import PyKernel, infer_ctype
    from pygpgpu.kernel import source_paths

    monkeypatch.setattr(PyKernel, "_cache_dir",
                        lambda self, backend: str(tmp_path / backend))
    monkeypatch.setattr(source_paths, "cache_root",
                        lambda source_file, backend: str(tmp_path / backend))

    class StubProgram:
        def __init__(self, file_name, **_options):
            pass

        @property
        def kernel_infos(self):
            return {}

        @property
        def kernels(self):
            return {}

    kernel_object = __import__("pygpgpu").kernel(caller)
    original = program_module.Program
    program_module.Program = StubProgram
    try:
        args = [np.zeros(8, np.float32) for _ in range(2)]
        with pytest.raises(SyntaxError) as refused:
            kernel_object._compile(args, [infer_ctype(a) for a in args], [], [],
                                   None, "sig", "metal", object())
    finally:
        program_module.Program = original
    message = str(refused.value)
    assert "print()" in message
    assert "kernel body" in message


def caller(x, out):
    for i in range(out.shape[0]):
        out[i] = _helper_that_prints(x[i])
