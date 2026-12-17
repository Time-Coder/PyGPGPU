"""Per-argument metadata for a compiled Metal kernel.

This mirrors the CUDA `program_info` shape -- a `VarInfo` per parameter plus the
copy policy -- because Metal, like CUDA, has no OpenCL-style address qualifiers:
a pointer is just a pointer into a buffer, and the read/write analysis is what
says whether it travels to the device and comes back.

Two things differ from CUDA and are load-bearing:

* The type spellings here are **Metal Shading Language's** (`uint`, `uchar`,
  `ushort`, `ulong`, `half`, `uint3`...), not CUDA C's. MSL follows the C++
  standard spellings rather than CUDA's fixed-width conveniences, so the
  normalisation table maps both onto the one internal spelling the driver tables
  are keyed by (see `_device_type` in the translator).
* Image arguments are **textures** (`texture2d<T, access::...>`, created from
  an `Image` and cached on it, see `texture.py`), plus the `sampler` parameter
  a sampled image binds -- three argument tables in one signature (buffer /
  texture / sampler), which is why `_bind_args` walks the declaration order
  with one counter per table instead of counting positions.
"""
from __future__ import annotations

import ctypes

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
from ..driver.metal import MetaMetal

from ... import numpy as gnp
from ...constants import KernelFlags

from .buffer import Buffer
from .event import Event

if TYPE_CHECKING:
    from .context import CommandQueue
    from .texture import Texture


# The two complex widths the kernel package declares as fixed C structures (`c64` is a
# `float` pair, `c128` a `double` pair -- see `kernel/complex.py`). A complex value is not a
# scalar, but MSL binds it exactly as one is bound: the generated signature declares
# `c64 value`, a value in the thread address space, so the host hands over the record's bytes
# with `setBytes:`. `check_type` therefore has to accept a complex number here, where the
# integer fallback below would refuse it with "must be an integer".
COMPLEX_TYPE_NAMES:Tuple[str, ...] = ("c64", "c128")


class VarInfo:

    # The driver tables are keyed by the OpenCL-style short names, while MSL writes
    # the full C++ spelling. Normalising here keeps every downstream lookup on one
    # spelling -- the same reason the CUDA path normalises `unsigned int` to `uint`.
    _TYPE_ALIASES:Dict[str, str] = {
        "unsigned char": "uchar",
        "unsigned short": "ushort",
        "unsigned int": "uint",
        "unsigned long": "ulong",
        "unsigned long long": "ulong",
        "long long": "long",
    }

    def __init__(self, name:str, type_str:str, array_shape:Tuple[int, ...],
                 type_qualifiers:Optional[list]=None,
                 kernel_flags:Optional[KernelFlags]=None)->None:
        self.name = name
        stripped:str = type_str.strip()
        pointer:str = ""
        if stripped.endswith("*"):
            stripped = stripped[:-1].rstrip()
            pointer = "*"
        self.type_str = VarInfo._TYPE_ALIASES.get(stripped, stripped) + pointer
        self.array_shape = array_shape
        self.type_qualifiers = list(type_qualifiers or [])
        self.kernel_flags = (KernelFlags.Readed | KernelFlags.Writed) if kernel_flags is None else kernel_flags
        self.value: object = None
        self.mem_obj: Optional[Buffer] = None

    @property
    def is_ptr(self)->bool:
        return self.type_str.endswith("*")

    @property
    def is_texture(self)->bool:
        """True for a `texture1d/2d/3d<...>` parameter: an Image argument's device half.

        The generated source spells the full template (`texture2d<float,
        access::sample>`), so the prefix decides and the template's own text
        carries the access qualifier the copy policy reads.
        """
        return self.type_str.startswith("texture")

    @property
    def texture_access(self)->str:
        """The access qualifier a texture parameter's template names (`sample`/`write`)."""
        if "access::write" in self.type_str:
            return "write"
        return "sample"

    @property
    def is_acceleration_structure(self)->bool:
        """True for a Metal ``primitive_acceleration_structure`` kernel parameter.

        The host binds it with ``setAccelerationStructure:atBufferIndex:`` and the
        launch argument is the acceleration structure's Objective-C handle, not a
        scalar or a buffer.
        """
        base:str = self.type_str.split("<", 1)[0].strip()
        return base.endswith("acceleration_structure")

    @property
    def is_sampler(self)->bool:
        """True for a `sampler` parameter (the sampling state an image read binds)."""
        return self.type_str == "sampler"

    @property
    def base_type_str(self)->str:
        return self.type_str[:-1] if self.is_ptr else self.type_str

    @property
    def writeonly(self)->bool:
        return False

    @property
    def readonly(self)->bool:
        return ("const" in self.type_qualifiers)

    @property
    def need_upload(self)->bool:
        """Whether this argument's host data has to travel to the device at all.

        A buffer the kernel neither reads nor writes contributes nothing and
        receives nothing, so both copies are pointless -- `KernelFlags(0)` says
        exactly that. Every other argument is uploaded, including a written one:
        the read-back is whole-buffer, so a buffer that was never uploaded would
        come back with zeros in every element the kernel left alone. A texture
        follows the same rule -- a written texture's read-back is its full
        contents, and unwritten texels must keep the caller's values.
        """
        if not (self.is_ptr or self.is_texture):
            return True
        return bool(self.kernel_flags & (KernelFlags.Readed | KernelFlags.Writed))

    @property
    def need_read_back(self)->bool:
        """Whether the argument's device bytes must reach the host after a launch.

        A texture's read-back is **lazy**: the texture is shared memory, so the
        bytes stay in it and `Image.read()` pulls them -- which is why a
        written texture does not copy at launch completion the way a buffer
        does. The flag still says what the analysis found, and the launch-side
        code uses it to decide what an image argument's binding owes.
        """
        return ((self.is_ptr or self.is_texture)
                and bool(self.kernel_flags & KernelFlags.Writed))

    def use_buffer(self, cmd_queue:"CommandQueue",
                   data:np.ndarray)->Tuple[Buffer, Optional[Event]]:
        if isinstance(data, gnp.ndarray):
            used_buffer, event = data._to_device(cmd_queue, self.name,
                                                 kernel_flags=self.kernel_flags)
        else:
            size:int = (ctypes.sizeof(data) if isinstance(data, (ctypes.Structure,
                        ctypes.Union)) else int(data.nbytes))
            used_buffer:Buffer = cmd_queue.context.get_buffer(size)
            used_buffer.kernel_flags = self.kernel_flags
            # An argument the kernel never touches skips the copy entirely (see
            # need_upload); bind_data still records the read-back destination.
            if self.need_upload:
                event = used_buffer.set_data(cmd_queue, data)
                if MetaMetal.print_info:
                    print(f"copy data to device for argument '{self.name}'", flush=True)
            else:
                used_buffer.bind_data(data)
                event = None
        return used_buffer, event

    def use_texture(self, cmd_queue:"CommandQueue",
                    image:object)->Tuple["Texture", Optional[Event]]:
        """The texture an Image argument binds, created once and reused.

        The texture is cached on the Image itself (`_bindings["metal"]`, the
        same place `bind_cuda` caches the CUDA pair), so one image's texels
        live in exactly one device allocation: a kernel that stores into it
        writes the same bytes a later sampling kernel reads, with no host round
        trip between them. The launch uploads the caller's data on first use
        (and whenever the analysis says the kernel reads the image -- a rebind
        after a host-side edit must not show stale texels), and records the
        Image as the last backend so `Image.read()` pulls from this texture.
        """
        from .texture import Texture
        texture:"Texture"
        binding:object = image._bindings.get("metal")
        texture:Texture
        if isinstance(binding, Texture):
            texture = binding
        else:
            scalar:str = _image_scalar_of(image)
            texture = Texture(cmd_queue.context.device.id, scalar,
                              int(image.channels),
                              (image.width, image.height, image.depth))
            image._bindings["metal"] = texture
        mirror:object = image.data
        if mirror is None:
            # A shape-only image becomes writable on demand: allocate the host
            # mirror so the read-back has somewhere to land, exactly as the
            # OpenCL bind path does.
            mirror = np.zeros(image.shape, dtype=image.dtype)
            image._data = mirror
        if self.need_upload:
            event:Optional[Event] = texture.set_data(cmd_queue, mirror)
            if MetaMetal.print_info:
                print(f"copy data to device for argument '{self.name}'", flush=True)
        else:
            event = None
        image._last_backend = "metal"
        return texture, event


def _image_scalar_of(image:object)->str:
    """The channel scalar an Image's dtype carries (`float`, `uint`, ...).

    The same mapping `infer_ctype` uses to build the image's type marker, so
    the declared texture template and the bound Image always speak one
    spelling -- a mismatch is what `check_type` refuses.
    """
    from ...kernel.translator.type_map import DTYPE_MAP
    scalar:Optional[str] = DTYPE_MAP.get(image.dtype.name)
    if scalar is None:
        raise TypeError(
            f"an image of dtype {image.dtype.name} has no device channel type")
    return scalar


class ArgInfo(VarInfo):

    def __init__(self, name:str, type_str:str, array_shape:Tuple[int, ...],
                 type_qualifiers:Optional[list]=None,
                 kernel_flags:Optional[KernelFlags]=None,
                 address:Optional[str]=None)->None:
        VarInfo.__init__(self, name, type_str, array_shape, type_qualifiers, kernel_flags)
        # True for a parameter carrying a dispatch attribute (thread_position_in_grid
        # and friends): the threadgroup dispatch fills that slot in, so the launch
        # must not bind a buffer there. The parser sets it; it stays False for every
        # parameter a handler .metal file declares without an attribute.
        self.dispatch_supplied:bool = False
        # The address space the declaration names ("global"/"constant"/"local"/"private"
        # -- the parser's normalized words). `None` is the C default (private). A `local`
        # pointer is a threadgroup allocation the dispatch hands out, not a buffer the
        # host binds, so the launch skips it by this field.
        self.address:Optional[str] = address
        self.member_infos:Dict[str, "VarInfo"] = {}

    def check_type(self, value:object)->None:
        """Validate one launch argument against its declared device type."""
        base = self.base_type_str
        if self.is_texture:
            from ...image import Image
            if not isinstance(value, Image):
                raise TypeError(
                    f"argument '{self.name}' must be an Image (it binds a "
                    f"{self.type_str} texture), got {type(value).__name__}")
            declared:str = _image_scalar_of(value)
            expected:str = self.type_str[self.type_str.find("<") + 1:
                                         self.type_str.find(",")].strip()
            if declared != expected:
                raise TypeError(
                    f"argument '{self.name}' declares a {self.type_str} texture "
                    f"but the Image's dtype ({value.dtype.name}) reads as "
                    f"'{declared}': the two must be the same width and "
                    f"signedness")
            return
        if self.is_sampler:
            # The value the launch passes is the Image's (filter, address)
            # pair, which the context resolves into an MTLSamplerState.
            if not (isinstance(value, tuple) and len(value) == 2):
                raise TypeError(
                    f"argument '{self.name}' is a sampler parameter; the "
                    f"launch supplies its state from the sampled Image")
            return
        if self.is_acceleration_structure:
            if not isinstance(value, (int, np.integer)):
                raise TypeError(
                    f"argument '{self.name}' must be an acceleration-structure "
                    f"handle (an int), got {type(value).__name__}")
            return
        if self.is_ptr:
            # A structure pointer accepts the ctypes record the stub published for
            # it (`Model_4ed5977ab6`, what a `self` receiver travels as) as well as
            # a plain ndarray of the structure's dtype.
            if isinstance(value, np.ndarray):
                return
            import ctypes as _ctypes
            if isinstance(value, (_ctypes.Structure, _ctypes.Union)):
                return
            raise TypeError(
                f"argument '{self.name}' must be np.ndarray, got {type(value).__name__}")
        if base in ("float", "double", "half"):
            if not isinstance(value, (int, float, np.floating)):
                raise TypeError(
                    f"argument '{self.name}' must be a number, got {type(value).__name__}")
            return
        if base in COMPLEX_TYPE_NAMES:
            # A python `complex` and a numpy complex scalar are both the value a complex
            # parameter holds; anything else is a wrong argument, not a value MSL can read.
            if not isinstance(value, (complex, np.complexfloating)):
                raise TypeError(
                    f"argument '{self.name}' must be a complex number, got"
                    f" {type(value).__name__}")
            return
        if base in ("bool", "uchar", "char"):
            if not isinstance(value, (bool, int, np.bool_, np.integer)):
                raise TypeError(
                    f"argument '{self.name}' must be an integer, got {type(value).__name__}")
            return
        if not isinstance(value, (int, np.integer)):
            raise TypeError(
                f"argument '{self.name}' must be an integer, got {type(value).__name__}")


class StructInfo:
    """One `struct` an MSL source declares, and the members its layout is built from.

    The Metal backend used to leave this empty: a handwritten `.metal` file's
    structures had no host counterpart, so `kernel_import` published no ctypes type
    for them and a structure parameter's dtype went unchecked. The grammar reads the
    declaration now, so the layout is built the way every other backend builds it --
    which is what makes a `.metal` module type-checked like the rest.
    """

    def __init__(self, name:str, is_union:bool=False)->None:
        self.name: str = name
        # MSL has no `union`, but the flag is part of the shared shape the layout
        # builder and the stub generator both read.
        self.is_union: bool = is_union
        self.members: Dict[str, VarInfo] = {}

    def declare(self)->str:
        """The `.pyi` declaration of this structure's ctypes class."""
        parameters: str = ", ".join(
            f"{member.name}: {member.type_annotation}"
            for member in self.members.values())
        result = f"""
class {self.name}(ctypes.Structure):

    def __init__(self, {parameters})->None: ...

"""
        for member in self.members.values():
            result += f"    {member.name}: {member.type_annotation}\n"
        return result + "\n"


class KernelInfo:
    """One entry point's parameters, name-matched to the device signature.

    `args` holds the parameters the **host binds**, in declaration order. The
    dispatch-supplied ones (the `[[thread_position_in_grid]]` family) live in
    `dispatch_parameters` instead: the device signature declares them, but the
    threadgroup dispatch fills them in, so listing them among `args` would put a
    parameter on the host's call signature that the caller cannot supply -- which is
    what `kernel_import` and the stub generator read `args` for.
    """

    def __init__(self, name:str)->None:
        self.name = name
        self.args: Dict[str, ArgInfo] = {}
        # Names of the trailing attribute parameters, in declaration order. Present in
        # the device signature, absent from the arguments a launch binds.
        self.dispatch_parameters: List[str] = []

    def args_declare(self, with_annotation:bool=False)->str:
        if with_annotation:
            return ", ".join(arg.name for arg in self.args.values())
        return ", ".join(list(self.args.keys()))

    def signature(self, with_annotation:bool=False)->str:
        return self.name + "(" + self.args_declare(with_annotation) + ")"
