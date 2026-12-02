"""The texture path: what the parser reads back, and what a launch binds.

An Image argument on Metal is a `texture2d<T, access::...>` parameter, and a
sampled image carries a `sampler` parameter beside it. The generated source is
what the device compiles, and the parser's read-back of it is what a launch
binds against -- so this file pins the round trip on both ends: the parser
sees the template's access qualifier and the sampler parameter, and the bind
path answers one slot per argument table (buffer / texture / sampler).
"""
from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np
from pygpgpu.kernel.decorator import infer_ctype
from pygpgpu.metal.oop.program_parser import ProgramParser


class _FakeObjC:
    """The message sends texture and sampler creation make, without a runtime.

    `Texture` and `SamplerState` build descriptors and create handles through
    `ObjC.send`/`send_ptr`; the fake answers each with a distinct handle and
    records the selector + argument list, so the test can assert the creation
    shapes the way the queue-pool tests assert the completion shapes.
    """

    def __init__(self) -> None:
        self.sent:List[Tuple[str, tuple]] = []
        self.next_id:int = 100

    def _next(self) -> int:
        self.next_id += 1
        return self.next_id

    def send(self, obj:int, sel_name:str, argtypes:tuple, *args:object) -> int:
        self.sent.append((sel_name, args))
        return 0

    def send_ptr(self, obj:int, sel_name:str, argtypes:tuple = (), *args:object) -> int:
        self.sent.append((sel_name, args))
        # `init` answers its receiver; everything else answers a fresh handle.
        return int(obj) if sel_name == "init" else self._next()

    def send_int(self, obj:int, sel_name:str) -> int:
        return 0

    def class_(self, name:str) -> int:
        return 50

    def retain(self, obj:int) -> int:
        return int(obj)

    def release(self, obj:int) -> None:
        pass

    def describe(self, obj:int) -> str:
        return ""

    def selectors(self, name:str) -> Tuple[str, tuple]:
        recorded:List[Tuple[str, tuple]] = [(s, a) for s, a in self.sent
                                            if s.startswith(name)]
        return recorded[0] if recorded else ("", ())


def _read_kernel(src, out):
    for i in range(out.shape[0]):
        out[i] = src[i, 0]


def _write_kernel(dst, out):
    for i in range(out.shape[0]):
        dst[i, 0] = out[i]


def _parsed(tmp_path: Any, func, image, monkeypatch) -> "ProgramParser":
    """Compile `func` for metal with a stubbed Program, then parse the source.

    The stub captures the generated file's path; the parse is what a real
    `Program` does with it, and what a launch's argument table comes from.
    """
    import pygpgpu.metal.oop.program as program_module
    from pygpgpu.kernel.decorator import PyKernel
    from pygpgpu.kernel import source_paths

    monkeypatch.setattr(PyKernel, "_cache_dir",
                        lambda self, backend: str(tmp_path / backend))
    monkeypatch.setattr(source_paths, "cache_root",
                        lambda source_file, backend: str(tmp_path / backend))

    captured: dict = {}

    class StubProgram:
        def __init__(self, file_name, **_options):
            captured["path"] = file_name

        @property
        def kernel_infos(self):
            return {}

        @property
        def kernels(self):
            return {}

    kernel_object = __import__("pygpgpu").kernel(func)
    original = program_module.Program
    program_module.Program = StubProgram
    try:
        image_arg = image
        array = np.zeros(8, np.float32)
        args = [image_arg, array]
        try:
            kernel_object._compile(args, [infer_ctype(a) for a in args], [], [],
                                   None, "sig", "metal", object())
        except KeyError:
            pass
    finally:
        program_module.Program = original

    parser = ProgramParser()
    parser.parse(captured["path"], options=None)
    return parser


def test_a_sampled_image_reads_back_as_sample_access(tmp_path: Any, monkeypatch) -> None:
    """The read path's texture is `access::sample`, with a sampler param beside it."""
    from pygpgpu.image import Image, ImageAddress, ImageFilter

    image = Image(np.zeros((8, 8), np.float32), address=ImageAddress.CLAMP,
                  filter=ImageFilter.POINT)
    parser = _parsed(tmp_path, _read_kernel, image, monkeypatch)
    info = parser.kernel_infos[list(parser.kernel_infos)[0]]

    src = info.args["src"]
    assert src.is_texture
    assert src.texture_access == "sample"
    assert not src.is_ptr
    # The sampler parameter sits in the signature after the extent parameters,
    # which is where the launch appends its value.
    names = list(info.args)
    assert "__sampler_for_src" in names
    assert names.index("__sampler_for_src") > names.index("_out_shape0")
    sampler = info.args["__sampler_for_src"]
    assert sampler.is_sampler
    assert not sampler.is_texture
    # A sampled image reads: uploaded, never read back at completion (the
    # texture holds the truth; `Image.read()` pulls).
    assert src.kernel_flags.name == "Readed" or int(src.kernel_flags) == 1


def test_a_written_image_reads_back_as_write_access(tmp_path: Any, monkeypatch) -> None:
    """The write path's texture is `access::write`, and the copy policy follows it.

    The access qualifier is authoritative -- the same way `const` is on a
    buffer pointer: a written texture is uploaded before every launch (its
    whole contents come home through `Image.read()`), and the qualifier is what
    says so, not a body walk that cannot see through `write()` calls.
    """
    from pygpgpu.image import Image, ImageAddress, ImageFilter
    from pygpgpu.constants import KernelFlags

    image = Image(np.zeros((8, 8), np.float32), address=ImageAddress.CLAMP,
                  filter=ImageFilter.POINT)
    parser = _parsed(tmp_path, _write_kernel, image, monkeypatch)
    info = parser.kernel_infos[list(parser.kernel_infos)[0]]

    dst = info.args["dst"]
    assert dst.is_texture
    assert dst.texture_access == "write"
    # A written image carries no sampler parameter at all.
    assert "__sampler_for_dst" not in info.args
    assert int(dst.kernel_flags & KernelFlags.Writed)


def test_a_launch_binds_one_slot_per_argument_table(monkeypatch) -> None:
    """Texture and sampler slots do not shift the buffer indices.

    Metal's argument tables are per resource type: a texture argument occupies
    a texture slot, a sampler a sampler slot, and the buffer-space indices of
    the arguments after them continue from where they were. Binding by plain
    position would hand the pipeline a buffer where the signature declares a
    texture, or bind the output array into the wrong slot.

    The creation calls the fake runtime records are the shapes too: one
    descriptor carrying R32Float for a 1-channel float image, Shared storage,
    and the sampler's `normalizedCoordinates` set to NO -- the pixel-coordinate
    convention the generated float2 coordinates rely on.
    """
    from pygpgpu.image import Image, ImageAddress, ImageFilter
    from pygpgpu.metal.oop import texture as texture_module
    from pygpgpu.metal.oop.kernel import MetalKernel
    from pygpgpu.metal.oop.kernel.scalars import BOUND_BUFFER, BOUND_BYTES, \
        BOUND_SAMPLER, BOUND_TEXTURE

    fake = _FakeObjC()
    monkeypatch.setattr(texture_module, "ObjC", fake)
    # `MTLObject` retains the handle it wraps through the driver module's own
    # import of the bridge, so the fake covers that module as well.
    from pygpgpu.metal.oop import metalobject as metalobject_module
    monkeypatch.setattr(metalobject_module, "ObjC", fake)

    class _TextureDevice:
        id = 9

    class _TextureBuffer:
        def __init__(self, size:int) -> None:
            self.id = 0
            self.size:int = size

        def set_data(self, cmd_queue:object, data:object) -> None:
            pass

        @property
        def claim_serial(self) -> int:
            return 0

        def unuse(self, claim_serial:object) -> None:
            pass

    class _TextureContext:
        device = _TextureDevice()

        def __init__(self) -> None:
            self.states:dict = {}

        def get_buffer(self, size:int) -> "_TextureBuffer":
            return _TextureBuffer(size)

        def get_sampler(self, filter_name:str, address_name:str) -> object:
            key:Tuple[str, str] = (str(filter_name), str(address_name))
            if key not in self.states:
                self.states[key] = texture_module.SamplerState(
                    _TextureDevice.id, filter_name, address_name)
            return self.states[key]

    class _TextureQueue:
        context = _TextureContext()

    class _TextureProgram:
        # `structs` answers the structure registry a pointer argument's
        # const-ness is decided from; a texture-only signature names none.
        structs:dict = {}

    kernel = MetalKernel.__new__(MetalKernel)
    kernel._name = "k"
    kernel.type_checked = False
    kernel._pipeline = None
    kernel.dispatch_parameters = []
    kernel._program = _TextureProgram()

    # One texture first, then two buffer-space args: the texture takes the
    # texture table's slot 0 and the buffers take buffer slots 0 and 1.
    from pygpgpu.metal.oop.program_info import ArgInfo
    kernel._args = {
        "src": ArgInfo("src", "texture2d<float, access::sample>", ()),
        "out": ArgInfo("out", "float*", ()),
        "n": ArgInfo("n", "int", ()),
        "__sampler_for_src": ArgInfo("__sampler_for_src", "sampler", ()),
    }
    kernel.args = kernel._args

    image2 = Image(np.zeros((8, 8), np.float32), address=ImageAddress.CLAMP,
                   filter=ImageFilter.POINT)
    array = np.zeros(8, np.float32)

    bound, entries = MetalKernel._bind_args(
        kernel, (image2, array, 3, (image2.filter, image2.address)), {},
        _TextureQueue())
    kinds = [(index, kind) for index, _value, kind in bound]
    assert kinds[0] == (0, BOUND_TEXTURE)
    assert kinds[1] == (0, BOUND_BUFFER)
    # The scalar after the texture is buffer-space slot 1 -- the texture did
    # not shift it, which a plain position count would have done.
    assert kinds[2] == (1, BOUND_BYTES)
    assert (0, BOUND_SAMPLER) in kinds
    # The texture carries no completion entry -- no claim, no copy-back; the
    # only entry is the buffer argument's.
    assert len(entries) == 1

    # The creation shapes: the descriptor carries R32Float and Shared storage;
    # the sampler is pixel-coordinate (normalizedCoordinates = 0).
    recorded:List[Tuple[str, tuple]] = fake.sent
    factory:List[Tuple[str, tuple]] = [(s, a) for s, a in recorded
                                       if s.startswith("texture2DDescriptor")]
    assert factory[0][1][0] == 55  # MTLPixelFormatR32Float
    assert factory[0][1][1] == 8 and factory[0][1][2] == 8  # width, height
    assert ("setStorageMode:", (0,)) in recorded  # Shared
    assert "newTextureWithDescriptor:" in [s for s, _ in recorded]
    assert ("setNormalizedCoordinates:", (0,)) in recorded

    # A second launch reuses the texture already cached on the Image.
    before:int = fake.next_id
    MetalKernel._bind_args(kernel, (image2, array, 3, (image2.filter, image2.address)),
                           {}, _TextureQueue())
    assert fake.next_id == before
