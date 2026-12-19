from __future__ import annotations
import ast
from typing import (List)
from .notation import (
    Translated,
)
from .predicates import (
    image_channels,
    image_scalar,
    is_int,
)
from .type_map import DTYPE_MAP

# The channel scalars MSL's texture templates can spell. `texture2d<T>` takes a
# scalar-valued template (`texture2d<float>`), and Metal's pixel formats cover
# the 8/16/32-bit integer and float families -- exactly what DTYPE_MAP maps an
# Image's dtype onto. A `double`/`bool` image has no pixel format and is refused
# with that list (see `_metal_texture_type`).
TEXTURE_TEMPLATE_SCALARS:frozenset = frozenset(
    name for name in DTYPE_MAP.values()
    if name in ("float", "half", "int", "uint", "short", "ushort",
                "char", "uchar"))


class _ImagesMixin:

    def _require_float_image(self, scalar:str, node:ast.AST)->None:
        """Refuse a non-float image by name, on every backend that cannot carry one (K-38).

        OpenCL's `image2d_t` has no format this package's binding can build for an int or a
        double image, and the two ways that surfaced were both unhelpful: an int32 image was
        handed to the device compiler and came back as a `CompileError` quoting the generated
        source, and a float64 image raised a bare `KeyError: 'double'` from the
        `read_image*`/`write_image*` suffix table. CUDA already refused a non-float image by
        name ("sampling a int image is not supported on cuda: only float images can be
        sampled"), which is the shape this adds to opencl.

        The limits are real -- the message says which dtype arrived and what would work --
        so this is a named refusal rather than a widened format table.
        """
        if scalar == "float":
            return
        self._error(
            f"a {scalar} image is not supported on opencl: this package's image binding "
            f"carries float images only, so sampling or storing a {scalar} one cannot be "
            f"emitted. Build the Image from float32 data (np.float32) and convert in the "
            f"kernel, or use the python backend", node)

    def _metal_texture_type(self, name:str, image_t:object)->str:
        """The `texture2d<...>` declaration one image parameter carries on Metal.

        The access qualifier follows the same rule the OpenCL branch uses: a
        written image declares `access::write` and a sampled one `access::sample`
        (which allows `sample()` with filtering -- the one access that carries a
        sampler, and therefore the one an image read can use). A kernel that both
        reads and writes one image therefore compiles like it does on OpenCL: the
        store's qualifier wins and the sampling call fails, because one
        declaration cannot carry both directions.
        """
        written:bool = name in self.required_image_surfaces
        access:str = "write" if written else "sample"
        scalar:str = image_scalar(image_t)
        if scalar not in TEXTURE_TEMPLATE_SCALARS:
            self._error(
                "an image of %s channel values has no Metal texture type: MSL "
                "texture templates spell float/half/int/uint/short/ushort/char/"
                "uchar, and Metal has no pixel format for a 64-bit or boolean "
                "one. Use the cuda, opencl or python backend for this image"
                % scalar)
        return "texture2d<%s, access::%s>" % (scalar, access)

    def _metal_coordinate_code(self, indices:List[Translated], node:ast.expr,
                               writing:bool)->str:
        """The pixel-coordinate expression one Metal texture call takes.

        Reads go through `sample()`, whose coordinates are the pixel-space
        positions the sampler's `normalizedCoordinates=NO` convention reads --
        texel centres at `i + 0.5`, the same numbers the OpenCL path's
        `+0.5f` floats spell and the same texels the host sampler visits.
        Writes take exact texel indices (`uint2`), so an integer coordinate is
        carried as written and a fractional one is refused -- there is no
        filtering rule for a store, the same refusal the OpenCL path makes.
        """
        if len(indices) != 2:
            self._error(
                "the metal image path implements 2D textures (texture2d): this "
                "subscript carries %d coordinates. OpenCL's generated image "
                "kernels are 2D for the same reason; use the cuda backend for "
                "1D/3D image kernels" % len(indices), node)
        parts:List[str] = []
        for code, t in indices:
            if is_int(t):
                parts.append("((float)(%s) + 0.5f)" % code if not writing
                             else "(uint)(%s)" % code)
            elif writing:
                self._error(
                    "an image store needs integer coordinates: a fractional "
                    "coordinate has no texel to write", node)
            else:
                parts.append("((float)(%s))" % code)
        if writing:
            return "uint2(%s)" % ", ".join(parts)
        return "float2(%s)" % ", ".join(parts)

    def _reject_hip_image(self, node:ast.expr, writing:bool)->None:
        """Refuse an image on the HIP backend with the reason, not a compile error.

        HIP reuses CUDA code generation, so an image parameter is emitted as a
        texture/surface pair and the device would fail to compile. Beyond that, the
        device may have no texture hardware at all: on the tested ROCm 7.2 Windows
        build with an integrated Radeon, hipTexObjectCreate reports "Texture not
        supported on the device". Either way a clear message here is better than a
        compiler diagnostic about an undeclared type.
        """
        if self.launch_backend != "hip":
            return
        action = "write" if writing else "read"
        self._error(
            "the hip backend does not support images (%s): HIP reuses CUDA code "
            "generation, which has no texture object type, and hipTexObjectCreate is "
            "rejected with \"operation not supported\" on hardware without texture "
            "support. Use the cuda, opencl or python backend for image kernels."
            % action, node)


    def _emit_image_read(self, image_code:str, image_t:object, node:ast.Subscript)->Translated:
        """Translate ``img[x, y]`` into the sampling call of the current backend.

        Coordinates are texel space, as :mod:`pygpgpu.image` documents: an integer
        coordinate names a texel and samples its centre, while a fractional one
        addresses a position between texels. CUDA expresses both with a float
        coordinate, OpenCL needs int2 for the former and float2 for the latter, so
        the coordinate type decides which form is emitted.
        """
        self._reject_hip_image(node, writing=False)
        channels:int = image_channels(image_t)
        scalar:str = image_scalar(image_t)

        indices = self._image_indices(node)
        if channels not in (1, 4):
            self._error(
                "sampling an image of %d channels is not supported: use 1 or 4"
                % channels, node)

        if self._metal_syntax:
            # Metal samples through the texture object with a sampler argument --
            # the same per-launch sampler OpenCL's `sampler_t` argument carries,
            # whose filter and address mode are the Image's own. Pixel-space
            # coordinates (`normalizedCoordinates=NO`), texel centres at `i +
            # 0.5`: the same numbers the OpenCL path spells, so both sample the
            # same texel for the same subscript.
            sampler = self._image_sampler(image_code)
            coord_code = self._metal_coordinate_code(indices, node, writing=False)
            call = "%s.sample(%s, %s)" % (image_code, sampler, coord_code)
            if channels == 1:
                # `sample()` always answers a 4-component vector; a single-channel
                # texture carries the value in `.x`, exactly like read_imagef does.
                return "(%s).x" % call, scalar
            return call, self._image_vec_type(scalar, 4)

        if self._opencl_syntax:
            # OpenCL takes a float coordinate for interpolation, and an integer
            # coordinate means the texel boundary rather than its centre -- which a
            # linear sampler blends across, unlike CUDA where an integer subscript
            # lands on the centre. Both integer and fractional subscripts are
            # therefore emitted as float coordinates, with integers moved to +0.5 so
            # every backend samples the same position.
            parts = []
            for code, t in indices:
                if is_int(t):
                    parts.append("((float)(%s) + 0.5f)" % code)
                else:
                    parts.append("((float)(%s))" % code)
            coord_code = "((float%d)(%s))" % (len(parts), ", ".join(parts))
            sampler = self._image_sampler(image_code)
            self._require_float_image(scalar, node)
            call = "read_image%s(%s, %s, %s)" % (
                {"float": "f"}[scalar],
                image_code, sampler, coord_code)
        else:
            # CUDA: a float coordinate; integer subscripts land on the texel centre.
            parts = []
            for code, t in indices:
                if is_int(t):
                    parts.append("((float)(%s) + 0.5f)" % code)
                else:
                    parts.append("((float)(%s))" % code)
            if scalar == "float":
                call = "tex%dD<float>(%s, %s)" % (
                    len(parts), image_code, ", ".join(parts))
            else:
                self._error(
                    "sampling a %s image is not supported on cuda: only float images "
                    "can be sampled" % scalar, node)

        if channels == 4:
            if self._opencl_syntax:
                return "(%s).xyzw" % call, self._image_vec_type(scalar, 4)
            return call, self._image_vec_type(scalar, 4)
        if self._opencl_syntax:
            # read_imagef returns a vector; single-channel takes .x
            return "(%s).x" % call, scalar
        return call, scalar


    def _image_indices(self, node:ast.Subscript)->List[Translated]:
        """Compile an image subscript into (x, y, z) order.

        A kernel writes ``img[y, x]`` because that mirrors the host array's row-major
        shape, while every sampling call takes (x, y) -- so the compiled coordinates
        are reversed here, exactly like an array subscript's flattening reverses them.
        """
        index:ast.expr = node.slice
        items = list(index.elts) if isinstance(index, ast.Tuple) else [index]
        compiled = [self._visit_expression(item) for item in items]
        return list(reversed(compiled))


    def _image_vec_type(self, scalar:str, channels:int)->str:
        return "%s%d" % (scalar, channels)


    def _image_param_type(self, name:str, image_t:object)->str:
        """The declaration type of an image parameter on the current backend.

        CUDA reads through a texture object and writes through a surface object, so
        the parameter's type follows how the kernel uses it. OpenCL uses one image
        type for both directions, with a qualifier saying which. Metal is a
        `texture2d` template whose second parameter carries the access: `sample`
        for a sampled image (the access that allows `sample()` with a filter),
        `write` for a stored one.
        """
        if getattr(self, "_hls_syntax", False):
            self._error(
                "an Image parameter is not supported on the fpga backend: HLS C++ has "
                "no image type to declare and no sampler call to emit. Read the image's "
                "array on the host (img.data) and pass that array instead", None)
        if self.backend == "metal":
            return self._metal_texture_type(name, image_t)
        if self._opencl_syntax:
            written:bool = name in self.required_image_surfaces
            qualifier:str = "__write_only" if written else "__read_only"
            return f"{qualifier} image2d_t"

        if name in self.required_image_surfaces:
            return "cudaSurfaceObject_t"
        return "cudaTextureObject_t"


    def _emit_image_write(self, image_code:str, image_t:object,
                          target:ast.Subscript, value_code:str)->None:
        """Translate ``img[x, y] = v`` into the store call of the current backend.

        A write names one texel, so the coordinate is always integral here: a
        fractional subscript is rejected rather than silently rounded, because there
        is no filtering rule for a store.
        """
        self._reject_hip_image(target, writing=True)
        channels:int = image_channels(image_t)
        scalar:str = image_scalar(image_t)

        # Record the parameter as a write target: the parameter's declared type
        # depends on it, and the host side needs a surface rather than a texture.
        self.required_image_surfaces.add(image_code)

        indices = self._image_indices(target)

        if self._metal_syntax:
            # Metal stores through `write()`: exact texel indices (uint2) and the
            # value packed into the texture's own 4-component type -- a texture's
            # write always takes vec<T, 4>, and a 1-channel format stores the
            # first component, which is what the broadcast spells.
            coord_code = self._metal_coordinate_code(indices, target, writing=True)
            packed:str = "%s(%s)" % (self._image_vec_type(scalar, 4), value_code)
            self._emit("%s.write(%s, %s);" % (image_code, packed, coord_code))
            return

        for _, t in indices:
            if not is_int(t):
                self._error(
                    "an image store needs integer coordinates: a fractional "
                    "coordinate has no texel to write", target)

        if self._opencl_syntax:
            coord_code = "((int%d)(%s))" % (len(indices),
                                            ", ".join(c for c, _ in indices))
            if channels == 1:
                packed = "((float4)(%s))" % value_code
            else:
                packed = "((float4)(%s))" % value_code
            self._require_float_image(scalar, target)
            self._emit("write_image%s(%s, %s, %s);" % (
                {"float": "f"}[scalar],
                image_code, coord_code, packed))
            return

        # CUDA: a surface store. Its first axis is addressed in bytes, so the x
        # coordinate is scaled by the element size.
        coords = [c for c, _ in indices]
        element_bytes = 4
        x_code = "((%s) * %d)" % (coords[0], element_bytes)
        rest = coords[1:]
        if channels == 1:
            self._emit("surf%dDwrite<%s>(%s, %s, %s);" % (
                len(coords), scalar, value_code, image_code,
                ", ".join([x_code] + rest)))
        else:
            self._emit("surf%dDwrite<vec%d>(%s, %s, %s);" % (
                len(coords), channels, value_code, image_code,
                ", ".join([x_code] + rest)))


    def _surface_name(self, image_code:str)->str:
        return "__surface_for_%s" % image_code


    def _image_sampler(self, image_code:str)->str:
        """The sampler argument an OpenCL image read needs.

        The sampler is fixed per image, so it is emitted as a constant at translation
        time rather than passed as another kernel parameter -- that keeps the kernel
        signature identical to the CUDA one.
        """
        self.required_image_samplers.add(image_code)
        return self._sampler_name(image_code)


    def _sampler_name(self, image_code:str)->str:
        return "__sampler_for_%s" % image_code
