"""MTLTexture and MTLSamplerState: the device half of an Image argument.

An `Image` argument is a texture on Metal: the kernel declares
`texture2d<float, access::sample>` (reads, sampled through a sampler argument)
or `texture2d<float, access::write>` (stores), and the host creates one
`MTLTexture` per Image, cached on the Image itself (`_bindings["metal"]`) the
way `bind_cuda` caches the CUDA texture/surface pair. One texture serves every
kernel that names the image -- a writer kernel's stores land in it and a later
reader kernel's samples see them, which is why the texture is created once and
neither re-uploaded after a write nor pooled.

The storage mode is **Shared**, so an upload is a `replaceRegion` copy from the
host array's bytes and a read-back a `getBytes` copy out -- the same
host-memmove shape every Metal copy here has (`StorageModeShared` makes the
device's bytes the host's). Coordinates are texel space: the numpy array is
(height, width[, channels]) row-major, so bytes-per-row is
`width * channels * itemsize` and the texture's x is the array's column.

The pixel format is decided by the channel scalar the type marker carries
(`("image", channels, scalar)`, see `translator.predicates.infer_ctype`) and
the channel count. Every format here is a plain integer or float one -- Metal
has no 64-bit or boolean pixel format, so a `double`/`bool` image is refused
with the supported list.

A **sampler** is created per (filter, address) pair and cached on the context:
the kernel's `sampler` parameter is bound with `setSamplerState:atIndex:` at
launch, exactly as the OpenCL path binds its `sampler_t` argument.
`normalizedCoordinates` is set to false, which is what makes the generated
`float2(x + 0.5f, y + 0.5f)` coordinate a pixel coordinate -- the same
convention OpenCL's `normalized_coords=False` sampler uses, and the reason the
two backends sample the same texel for the same subscript.
"""
from __future__ import annotations

import ctypes
from typing import Dict, Tuple

import numpy as np

from ..driver.objc import ObjC
from .event import Event
from .metalobject import MTLObject

# `NSUInteger` is pointer-sized: `c_size_t` on every host, the spelling the
# buffer calls already use.
_NS = ctypes.c_size_t

# MTLPixelFormat, by (channel scalar, channel count). The 8/16/32-bit integer
# and float families -- exactly the dtypes `infer_ctype`'s DTYPE_MAP can name
# for an image. A format is chosen per (scalar, channels) because the *texture
# type* is scalar-valued (`texture2d<float>`), while the storage layout needs
# the channel count (R32Float is one float, RGBA32Float is four).
MTLPixelFormat:Dict[Tuple[str, int], int] = {
    ("float", 1): 55, ("float", 4): 125,      # R32Float / RGBA32Float
    ("half", 1): 25, ("half", 4): 115,        # R16Float / RGBA16Float
    ("int", 1): 54, ("int", 4): 124,          # R32Sint / RGBA32Sint
    ("uint", 1): 53, ("uint", 4): 123,        # R32Uint / RGBA32Uint
    ("short", 1): 24, ("short", 4): 114,      # R16Sint / RGBA16Sint
    ("ushort", 1): 23, ("ushort", 4): 113,    # R16Uint / RGBA16Uint
    ("char", 1): 14, ("char", 4): 74,         # R8Sint / RGBA8Sint
    ("uchar", 1): 13, ("uchar", 4): 73,       # R8Uint / RGBA8Uint
}

# The numpy dtype one channel of each supported scalar reads back as.
_NUMPY_DTYPES:Dict[str, object] = {
    "float": np.float32, "half": np.float16,
    "int": np.int32, "uint": np.uint32,
    "short": np.int16, "ushort": np.uint16,
    "char": np.int8, "uchar": np.uint8,
}

_ITEM_SIZES:Dict[str, int] = {name: np.dtype(dtype).itemsize
                              for name, dtype in _NUMPY_DTYPES.items()}

# MTLTextureType: 1D / 2D / 3D, by the image's rank.
MTLTextureType:Dict[int, int] = {1: 0, 2: 2, 3: 6}

# MTLTextureUsage: a texture serves both directions (one Image may be sampled
# by one kernel and stored by another), so both flags are always set.
MTL_TEXTURE_USAGE_SHADER_READ:int = 0x0001
MTL_TEXTURE_USAGE_SHADER_WRITE:int = 0x0002

# MTLStorageMode: Shared is 0 -- the mode the buffers already use, whose bytes
# the CPU can address directly.
MTL_STORAGE_MODE_SHARED:int = 0

# MTLSamplerMinMagFilter / MTLSamplerAddressMode, keyed by the neutral enums'
# *values* (`ImageFilter.LINEAR == "linear"`, `ImageAddress.CLAMP == "clamp"`
# -- a StrEnum, so the member reads as its value).
MTLSamplerMinMagFilter:Dict[str, int] = {"point": 0, "linear": 1}
MTLSamplerAddressMode:Dict[str, int] = {"clamp": 0}


class MTLOrigin(ctypes.Structure):
    _fields_ = [("x", ctypes.c_size_t), ("y", ctypes.c_size_t),
                ("z", ctypes.c_size_t)]


class MTLSize(ctypes.Structure):
    _fields_ = [("width", ctypes.c_size_t), ("height", ctypes.c_size_t),
                ("depth", ctypes.c_size_t)]


class MTLRegion(ctypes.Structure):
    _fields_ = [("origin", MTLOrigin), ("size", MTLSize)]


def _region(extents:Tuple[int, int, int])->MTLRegion:
    """`MTLRegionMake(1|2|3)D(0, 0, w, h[, d])`, built as the struct it is.

    The factory functions are MTL_INLINE in the framework header -- not
    exported symbols -- so the struct is assembled here: origin {0,0,0}, size
    {w, h, d}. `replaceRegion` and `getBytes` both take it by value, which
    ctypes' libffi call carries per the platform ABI.
    """
    width, height, depth = extents
    return MTLRegion(MTLOrigin(0, 0, 0), MTLSize(width, height, max(depth, 1)))


class Texture(MTLObject):
    """One `MTLTexture` holding an Image's texels, in Shared storage."""

    def __init__(self, device_id:int, scalar:str, channels:int,
                 extents:Tuple[int, int, int])->None:
        self._scalar:str = scalar
        self._channels:int = channels
        self._extents:Tuple[int, int, int] = extents
        width, height, depth = extents
        pixel_format:int = MTLPixelFormat.get((scalar, channels), -1)
        if pixel_format < 0:
            raise TypeError(
                "an image of %s x %d channel(s) has no Metal pixel format: the "
                "supported combinations are float/half/int/uint/short/ushort/"
                "char/uchar with 1 or 4 channels" % (scalar, channels))
        self._pixel_format:int = pixel_format
        rank:int = (3 if depth > 1 else 2 if height > 1 else 1)
        self._rank:int = rank
        descriptor_id:int = self._new_descriptor(rank, pixel_format,
                                                 width, height, depth)
        try:
            ObjC.send(descriptor_id, "setStorageMode:", (_NS,),
                      MTL_STORAGE_MODE_SHARED)
            ObjC.send(descriptor_id, "setUsage:", (_NS,),
                      MTL_TEXTURE_USAGE_SHADER_READ | MTL_TEXTURE_USAGE_SHADER_WRITE)
            texture_id:int = ObjC.send_ptr(device_id, "newTextureWithDescriptor:",
                                           (_NS,), descriptor_id)
        finally:
            # The descriptor is this call's own object (+1 from the class
            # factory). The texture copies the description, so the descriptor
            # is released here either way -- a failed allocation must not leak
            # it, and a created texture does not need it.
            ObjC.release(descriptor_id)
        if not texture_id:
            raise RuntimeError(
                "Metal could not create a %dx%dx%d texture of pixel format %d"
                % (width, height, depth, pixel_format))
        MTLObject.__init__(self, texture_id)

    @staticmethod
    def _new_descriptor(rank:int, pixel_format:int,
                        width:int, height:int, depth:int)->int:
        """The `MTLTextureDescriptor` one texture is described by.

        The per-rank class factory takes a `BOOL` last (`mipmapped`, always NO
        here): an integer 0 in that slot is 0 in every byte of the register the
        ABI reads it from, so a `c_size_t` carries it honestly.
        """
        factory:Dict[int, Tuple[str, Tuple[int, ...]]] = {
            1: ("texture1DDescriptorWithPixelFormat:height:sampleCount:mipmapped:",
                (pixel_format, 1, 1, 0)),
            2: ("texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
                (pixel_format, width, height, 0)),
            3: ("texture3DDescriptorWithPixelFormat:width:height:depth:mipmapped:",
                (pixel_format, width, height, depth, 0)),
        }
        selector, arguments = factory[rank]
        descriptor_id:int = ObjC.send_ptr(
            ObjC.class_("MTLTextureDescriptor"), selector,
            (_NS,) * len(arguments), *arguments)
        if not descriptor_id:
            raise RuntimeError("Metal could not create a texture descriptor")
        return descriptor_id

    @property
    def bytes_per_row(self)->int:
        """The host row stride of the mirror: width x channels x item size."""
        width, _height, _depth = self._extents
        return width * self._channels * _ITEM_SIZES[self._scalar]

    @property
    def bytes_per_image(self)->int:
        _width, height, _depth = self._extents
        return self.bytes_per_row * height

    def set_data(self, cmd_queue:object, data:np.ndarray)->Event:
        """Upload one image's texels: `replaceRegion` from the host bytes."""
        array:np.ndarray = np.ascontiguousarray(data)
        ObjC.send(self.id, "replaceRegion:mipmapLevel:withBytes:bytesPerRow:"
                  "bytesPerImage:",
                  (MTLRegion, _NS, ctypes.c_void_p, _NS, _NS),
                  _region(self._extents), 0, ctypes.c_void_p(array.ctypes.data),
                  self.bytes_per_row, self.bytes_per_image)
        return Event()

    def read(self, cmd_queue:object)->np.ndarray:
        """The texture's current texels, as a numpy array in host shape.

        The mirror's shape is the Image's own (height[, width][, channels]),
        which is what the texture's layout spells row-major.
        """
        channels:int = self._channels if self._channels > 1 else 1
        if self._rank == 1:
            shape:Tuple[int, ...] = (self._extents[0],)
        elif self._rank == 2:
            shape = (self._extents[1], self._extents[0])
        else:
            shape = (self._extents[2], self._extents[1], self._extents[0])
        if channels > 1:
            shape = shape + (channels,)
        result:np.ndarray = np.empty(shape, dtype=_NUMPY_DTYPES[self._scalar])
        ObjC.send(self.id, "getBytes:bytesPerRow:bytesPerImage:fromRegion:"
                  "mipmapLevel:",
                  (ctypes.c_void_p, _NS, _NS, MTLRegion, _NS),
                  ctypes.c_void_p(result.ctypes.data), self.bytes_per_row,
                  self.bytes_per_image if self._rank > 1 else 0,
                  _region(self._extents), 0)
        return result


class SamplerState(MTLObject):
    """One `MTLSamplerState`: the filter and address mode a sampler argument carries.

    Created per (filter, address) pair and cached on the context -- the kernel's
    `sampler __sampler_for_X` parameter is bound with this at launch, exactly as
    the OpenCL path binds its `sampler_t`. `normalizedCoordinates` is NO, which
    is what makes `sample()`'s coordinates pixel coordinates (texel centres at
    `i + 0.5`), the convention OpenCL's `normalized_coords=False` uses.
    """

    def __init__(self, device_id:int, filter_name:str, address_name:str)->None:
        mag_filter:int = MTLSamplerMinMagFilter.get(str(filter_name), -1)
        address_mode:int = MTLSamplerAddressMode.get(str(address_name), -1)
        if mag_filter < 0 or address_mode < 0:
            raise ValueError(
                "a sampler of filter=%r address=%r has no Metal spelling; the "
                "supported filters are POINT/LINEAR and the only portable "
                "address mode is CLAMP" % (filter_name, address_name))
        descriptor_id:int = ObjC.send_ptr(ObjC.class_("MTLSamplerDescriptor"),
                                          "alloc")
        try:
            descriptor_id = ObjC.send_ptr(descriptor_id, "init") or descriptor_id
            ObjC.send(descriptor_id, "setMagFilter:", (_NS,), mag_filter)
            ObjC.send(descriptor_id, "setMinFilter:", (_NS,), mag_filter)
            ObjC.send(descriptor_id, "setSAddressMode:", (_NS,), address_mode)
            ObjC.send(descriptor_id, "setTAddressMode:", (_NS,), address_mode)
            ObjC.send(descriptor_id, "setRAddressMode:", (_NS,), address_mode)
            ObjC.send(descriptor_id, "setNormalizedCoordinates:", (_NS,), 0)
            state_id:int = ObjC.send_ptr(device_id,
                                         "newSamplerStateWithDescriptor:",
                                         (_NS,), descriptor_id)
        finally:
            ObjC.release(descriptor_id)
        if not state_id:
            raise RuntimeError("Metal could not create a sampler state")
        MTLObject.__init__(self, state_id)
