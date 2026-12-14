"""The ctypes mirror of the OptiX 9.1 host types this package calls.

OptiX is a runtime library, not a DLL export table: ``optixInit`` fills a
``OptixFunctionTable`` with the entry points, and every call goes through it. That is why
this module declares the *structures* while ``optix.py`` holds the function table.

The layouts are transcribed from the installed headers (``optix_types.h``,
``optix_function_table.h``), field by field and in declaration order -- a ctypes struct that
lists the fields in another order, or omits one, produces an ABI mismatch that OptiX reports
as a validation failure far from the real cause. ``tests/test_rt_optix_bindings.py`` checks
each struct's ``sizeof`` against the value the header implies.

Only the types a triangle-traversal backend needs are declared; motion blur, curves,
micromaps and cooperative vectors are not part of it.
"""
from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    Structure,
    c_char,
    c_char_p,
    c_float,
    c_int,
    c_size_t,
    c_uint,
    c_ushort,
    c_uint32,
    c_uint64,
    c_void_p,
)

# --- scalar aliases the headers give their own names ------------------------------------

OptixResult = c_int
OptixDeviceContext = c_void_p
OptixModule = c_void_p
OptixProgramGroup = c_void_p
OptixPipeline = c_void_p
OptixTraversableHandle = c_uint64
CUdeviceptr = c_uint64
CUstream = c_void_p
CUcontext = c_void_p

#: ``OPTIX_SBT_RECORD_ALIGNMENT``: every SBT record is aligned to this.
SBT_RECORD_ALIGNMENT = 16
#: ``OPTIX_SBT_RECORD_HEADER_SIZE``.
SBT_RECORD_HEADER_SIZE = 32

#: The ABI this module's function-table indices were transcribed against.
ABI_VERSION = 118


# --- result codes -----------------------------------------------------------------------

OPTIX_SUCCESS = 0
OPTIX_ERROR_INVALID_VALUE = 7001
OPTIX_ERROR_INVALID_OPERATION = 7003
OPTIX_ERROR_CUDA_NOT_INITIALIZED = 7052
OPTIX_ERROR_INVALID_INPUT = 7200
OPTIX_ERROR_INVALID_FUNCTION_USE = 7204
OPTIX_ERROR_NOT_COMPATIBLE = 7400
OPTIX_ERROR_UNSUPPORTED_ABI_VERSION = 7801
OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH = 7802
OPTIX_ERROR_LIBRARY_NOT_FOUND = 7804
OPTIX_ERROR_CUDA_ERROR = 7900


class OptixError(RuntimeError):
    """A non-zero ``OptixResult``, with the code and the call that produced it."""

    def __init__(self, code: int, call: str, detail: str = "") -> None:
        self.code = code
        self.call = call
        message = f"{call} failed with OptixResult {code}"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


def check(result: int, call: str, log: str = "") -> None:
    """Raise on a non-zero result, folding OptiX's own log text into the message."""
    if result != OPTIX_SUCCESS:
        raise OptixError(result, call, log.strip())


# --- enums, as the plain integers the headers assign --------------------------------

# OptixDeviceProperty
OPTIX_DEVICE_PROPERTY_RTCORE_VERSION = 0x2005

# OptixBuildInputType
OPTIX_BUILD_INPUT_TYPE_TRIANGLES = 0x2101

# OptixVertexFormat / OptixIndicesFormat
OPTIX_VERTEX_FORMAT_FLOAT3 = 0x2141
OPTIX_INDICES_FORMAT_UNSIGNED_INT3 = 0x2151

# OptixBuildFlags
OPTIX_BUILD_FLAG_ALLOW_COMPACTION = 0x00000002
# OptixGeometryFlags
OPTIX_GEOMETRY_FLAG_NONE = 0

# OptixBuildOperation
OPTIX_BUILD_OPERATION_BUILD = 0x0001

# OptixAccelPropertyType
OPTIX_PROPERTY_TYPE_COMPACTED_SIZE = 0x2181

# OptixTraversableGraphFlags
OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS = 0x01

# OptixExceptionFlags
OPTIX_EXCEPTION_FLAG_NONE = 0

# OptixPrimitiveTypeFlags
OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE = 0x02

# OptixRayFlags
OPTIX_RAY_FLAG_NONE = 0

# OptixProgramGroupKind
OPTIX_PROGRAM_GROUP_KIND_RAYGEN = 0x2421
OPTIX_PROGRAM_GROUP_KIND_MISS = 0x2422
OPTIX_PROGRAM_GROUP_KIND_HITGROUP = 0x2424

# OptixModuleCompileOptLevel / OptixModuleCompileDebugLevel
OPTIX_COMPILE_OPTIMIZATION_DEFAULT = 0x0
OPTIX_COMPILE_DEBUG_LEVEL_NONE = 0x2350


# --- structures ---------------------------------------------------------------------

class OptixDeviceContextOptions(Structure):
    _fields_ = [
        ("logCallbackFunction", c_void_p),
        ("logCallbackData", c_void_p),
        ("logCallbackLevel", c_int),
        ("validationMode", c_int),
    ]


class OptixModuleCompileOptions(Structure):
    _fields_ = [
        ("maxRegisterCount", c_int),
        ("optLevel", c_int),
        ("debugLevel", c_int),
        ("boundValues", c_void_p),
        ("numBoundValues", c_uint),
        ("numPayloadTypes", c_uint),
        ("payloadTypes", c_void_p),
        ("baseModule", OptixModule),
    ]


class OptixPipelineCompileOptions(Structure):
    _fields_ = [
        ("usesMotionBlur", c_int),
        ("traversableGraphFlags", c_uint),
        ("numPayloadValues", c_int),
        ("numAttributeValues", c_int),
        ("exceptionFlags", c_uint),
        ("pipelineLaunchParamsVariableName", c_char_p),
        ("pipelineLaunchParamsSizeInBytes", c_size_t),
        ("usesPrimitiveTypeFlags", c_uint),
        ("allowOpacityMicromaps", c_int),
        ("allowClusteredGeometry", c_int),
    ]


class OptixPipelineLinkOptions(Structure):
    _fields_ = [
        ("maxTraceDepth", c_uint),
        ("maxContinuationCallableDepth", c_uint),
        ("maxDirectCallableDepthFromState", c_uint),
        ("maxDirectCallableDepthFromTraversal", c_uint),
        ("maxTraversableGraphDepth", c_uint),
    ]


class OptixProgramGroupSingleModule(Structure):
    _fields_ = [
        ("module", OptixModule),
        ("entryFunctionName", c_char_p),
    ]


class OptixProgramGroupHitgroup(Structure):
    _fields_ = [
        ("moduleCH", OptixModule),
        ("entryFunctionNameCH", c_char_p),
        ("moduleAH", OptixModule),
        ("entryFunctionNameAH", c_char_p),
        ("moduleIS", OptixModule),
        ("entryFunctionNameIS", c_char_p),
    ]


class _ProgramGroupModuleUnion(ctypes.Union):
    _fields_ = [
        ("single", OptixProgramGroupSingleModule),
        ("hitgroup", OptixProgramGroupHitgroup),
    ]


class OptixProgramGroupDesc(Structure):
    _fields_ = [
        ("kind", c_uint),
        ("flags", c_uint),
        ("_module", _ProgramGroupModuleUnion),
    ]

    # The headers spell the union members by name; these properties let the emitters read
    # and write them the way the C code does (`desc.raygen.module`).
    @property
    def raygen(self) -> OptixProgramGroupSingleModule:
        return self._module.single

    @property
    def miss(self) -> OptixProgramGroupSingleModule:
        return self._module.single

    @property
    def hitgroup(self) -> OptixProgramGroupHitgroup:
        return self._module.hitgroup


class OptixProgramGroupOptions(Structure):
    _fields_ = [("payloadType", c_void_p)]


class OptixAccelBufferSizes(Structure):
    _fields_ = [
        ("outputSizeInBytes", c_size_t),
        ("tempSizeInBytes", c_size_t),
        ("tempUpdateSizeInBytes", c_size_t),
    ]


class OptixMotionOptions(Structure):
    _fields_ = [
        ("numKeys", c_ushort),
        ("flags", c_ushort),
        ("timeBegin", c_float),
        ("timeEnd", c_float),
    ]


class OptixAccelBuildOptions(Structure):
    _fields_ = [
        ("buildFlags", c_uint),
        ("operation", c_uint),
        ("motionOptions", OptixMotionOptions),
    ]


class OptixAccelEmitDesc(Structure):
    _fields_ = [
        ("result", CUdeviceptr),
        ("type", c_uint),
    ]


class OptixShaderBindingTable(Structure):
    _fields_ = [
        ("raygenRecord", CUdeviceptr),
        ("exceptionRecord", CUdeviceptr),
        ("missRecordBase", CUdeviceptr),
        ("missRecordStrideInBytes", c_uint),
        ("missRecordCount", c_uint),
        ("hitgroupRecordBase", CUdeviceptr),
        ("hitgroupRecordStrideInBytes", c_uint),
        ("hitgroupRecordCount", c_uint),
        ("callablesRecordBase", CUdeviceptr),
        ("callablesRecordStrideInBytes", c_uint),
        ("callablesRecordCount", c_uint),
    ]


class OptixBuildInputOpacityMicromap(Structure):
    """The opacity-micromap block a triangle array carries (unused by this backend).

    ``indexingMode`` is a 4-byte enum followed by a 8-byte pointer, so the 4 bytes of
    padding between them are part of the layout -- C inserts them, and its absence here made
    this structure 40 bytes where the header's is 48, which shifted every later offset.
    """

    _fields_ = [
        ("indexingMode", c_uint),
        ("_pad", c_uint32),
        ("opacityMicromapArray", CUdeviceptr),
        ("indexBuffer", CUdeviceptr),
        ("indexSizeInBytes", c_uint),
        ("indexStrideInBytes", c_uint),
        ("indexOffset", c_uint),
        ("numMicromapUsageCounts", c_uint),
        ("micromapUsageCounts", c_void_p),
    ]


class OptixBuildInputTriangleArray(Structure):
    """The triangle-array member of ``OptixBuildInput``, which the union below shares."""

    _fields_ = [
        ("vertexBuffers", POINTER(CUdeviceptr)),
        ("numVertices", c_uint),
        ("vertexFormat", c_uint),
        ("vertexStrideInBytes", c_uint),
        ("indexBuffer", CUdeviceptr),
        ("numIndexTriplets", c_uint),
        ("indexFormat", c_uint),
        ("indexStrideInBytes", c_uint),
        ("preTransform", CUdeviceptr),
        ("flags", POINTER(c_uint)),
        ("numSbtRecords", c_uint),
        ("sbtIndexOffsetBuffer", CUdeviceptr),
        ("sbtIndexOffsetSizeInBytes", c_uint),
        ("sbtIndexOffsetStrideInBytes", c_uint),
        ("primitiveIndexOffset", c_uint),
        ("transformFormat", c_uint),
        ("opacityMicromap", OptixBuildInputOpacityMicromap),
    ]


#: The union's largest member is the triangle array for this backend's purposes; a build
#: input of another kind is refused before it is built, so the size only has to cover what
#: is used. The header's real union is wider -- the padding below keeps the struct's size
#: correct when the caller passes it to OptiX.
class OptixBuildInput(Structure):
    class _Union(ctypes.Union):
        # The header's union is `char pad[1024]` beside the typed members; the size is what
        # matters, because OptiX reads the union by offset.
        _fields_ = [
            ("triangles", OptixBuildInputTriangleArray),
            ("_reserved", c_char * 1024),
        ]

    _fields_ = [
        ("type", c_uint),
        ("_input", _Union),
    ]

    def triangle_view(self) -> OptixBuildInputTriangleArray:
        """A writable VIEW of the triangle-array member.

        Two alternatives were tried and both are wrong. The ``triangleArray`` property of a
        union answers a copy, so a field assigned through it never reaches the bytes OptiX
        is given (``numSbtRecords`` stayed zero and the build was refused as invalid input).
        ``from_buffer(self)`` binds the triangle array at offset ZERO, which overwrites
        ``type`` and shifts every field. The union member itself -- ``self._input.triangles``
        -- is a view at the member's real offset, which is what this returns.
        """
        return self._input.triangles

    @property
    def triangleArray(self) -> OptixBuildInputTriangleArray:
        return self._input.triangles


#: ``(index, name)`` for the ``OptixFunctionTable`` entries this SDK's ABI puts at each
#: position. The table is an array of function pointers with no runtime metadata, so a wrong
#: index calls one entry point with another's arguments -- a crash, not an error. These are
#: what ``optix_probe`` and the tests read to know the layout.
ENTRY_INDICES = {
    "optixGetErrorName": 0,
    "optixGetErrorString": 1,
    "optixDeviceContextCreate": 2,
    "optixDeviceContextDestroy": 3,
    "optixDeviceContextGetProperty": 4,
    "optixDeviceContextSetLogCallback": 5,
    "optixModuleCreate": 12,
    "optixModuleDestroy": 18,
    "optixProgramGroupCreate": 24,
    "optixProgramGroupDestroy": 25,
    "optixPipelineCreate": 27,
    "optixPipelineDestroy": 28,
    "optixPipelineSetStackSize": 30,
    "optixAccelComputeMemoryUsage": 32,
    "optixAccelBuild": 33,
    "optixAccelCompact": 37,
    "optixSbtRecordPackHeader": 48,
    "optixLaunch": 49,
}


__all__ = [
    "ABI_VERSION",
    "CUcontext",
    "CUdeviceptr",
    "CUstream",
    "OPTIX_BUILD_FLAG_ALLOW_COMPACTION",
    "OPTIX_BUILD_INPUT_TYPE_TRIANGLES",
    "OPTIX_BUILD_OPERATION_BUILD",
    "OPTIX_COMPILE_DEBUG_LEVEL_NONE",
    "OPTIX_COMPILE_OPTIMIZATION_DEFAULT",
    "OPTIX_DEVICE_PROPERTY_RTCORE_VERSION",
    "OPTIX_EXCEPTION_FLAG_NONE",
    "OPTIX_GEOMETRY_FLAG_NONE",
    "OPTIX_INDICES_FORMAT_UNSIGNED_INT3",
    "OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE",
    "OPTIX_PROGRAM_GROUP_KIND_HITGROUP",
    "OPTIX_PROGRAM_GROUP_KIND_MISS",
    "OPTIX_PROGRAM_GROUP_KIND_RAYGEN",
    "OPTIX_PROPERTY_TYPE_COMPACTED_SIZE",
    "OPTIX_RAY_FLAG_NONE",
    "OPTIX_SUCCESS",
    "OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS",
    "OPTIX_VERTEX_FORMAT_FLOAT3",
    "OptixAccelBuildOptions",
    "OptixAccelBufferSizes",
    "OptixAccelEmitDesc",
    "OptixBuildInput",
    "OptixBuildInputTriangleArray",
    "OptixDeviceContext",
    "OptixDeviceContextOptions",
    "OptixError",
    "OptixModule",
    "OptixModuleCompileOptions",
    "OptixPipeline",
    "OptixPipelineCompileOptions",
    "OptixPipelineLinkOptions",
    "OptixProgramGroup",
    "OptixProgramGroupDesc",
    "OptixProgramGroupHitgroup",
    "OptixProgramGroupOptions",
    "OptixProgramGroupSingleModule",
    "OptixResult",
    "OptixShaderBindingTable",
    "OptixTraversableHandle",
    "SBT_RECORD_ALIGNMENT",
    "SBT_RECORD_HEADER_SIZE",
    "check",
]
