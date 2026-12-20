/* Vitis HLS dialect macros for PyGPGPU's generated HLS C++ sources.
 *
 * The translator emits one shared source for every HLS toolchain. The places where the
 * toolchains differ -- how a top-level kernel function is declared, how an interface or
 * a pipeline directive is spelled -- are written as the macros below; this header is the
 * Vitis spelling of them. The generated source includes it from the cache's
 * `include/vitis/` folder.
 *
 * `_Pragma` with a stringified macro argument is the standard C++11 way to build a
 * pragma directive from macro arguments without compiler-specific pragma syntax.
 *
 * HLS C++ is plain C++14: the dialect header supplies what OpenCL C / CUDA C would have
 * supplied for free -- the standard math names in scope (complex.h, quat.h and random.h
 * call sqrt/log/cos/exp unqualified), min/max, and the small vector structs with their
 * make_<type>() constructors.
 */
#ifndef PYGPGPU_HLS_DIALECT_VITIS_H
#define PYGPGPU_HLS_DIALECT_VITIS_H

#include <cmath>
#include <cstdlib>
#include <algorithm>

using std::min;
using std::max;

/* The top-level function of one kernel: a plain C++ function with C linkage, so the
 * linker sees the name that `syn.top` names. */
#define HLS_KERNEL_TOP(name) extern "C" void name

/* Turn a pragma body into a `#pragma` directive. The argument is stringified without
 * macro expansion, which keeps the parameter and bundle names exactly as written. */
#define HLS_PRAGMA(text) _Pragma(#text)

/* A buffer parameter: an AXI4 master port, one bundle per buffer. */
#define HLS_IF_M_AXI(pname, bname) \
    HLS_PRAGMA(HLS INTERFACE m_axi port=pname offset=slave bundle=bname)

/* A scalar parameter: an AXI4-Lite control register. */
#define HLS_IF_AXILITE(pname) \
    HLS_PRAGMA(HLS INTERFACE s_axilite port=pname bundle=control)

/* The block-level control handshake, in the same AXI4-Lite control bundle. */
#define HLS_IF_AXILITE_RETURN() \
    HLS_PRAGMA(HLS INTERFACE s_axilite port=return bundle=control)

/* Pipeline the work loop with the given initiation interval. */
#define HLS_PIPELINE(ii) HLS_PRAGMA(HLS PIPELINE II=ii)

/* Pack a structure parameter's members to the AXI word width instead of padding each
 * member to 32 bits; the host layout is the packed dtype. */
#define HLS_DATA_PACK(pname) \
    HLS_PRAGMA(HLS data_pack variable=pname)

/* The reciprocal square root and the unsigned absolute difference: C++ has no
 * rsqrtf/rsqrt or unsigned abs overload, so the dialect supplies what the generated
 * scalar and vector helper bodies call. */
static inline float rsqrtf(float x)
{
    return 1.0f / sqrtf(x);
}

static inline double rsqrt(double x)
{
    return 1.0 / sqrt(x);
}

static inline unsigned int abs(unsigned int x)
{
    return x;
}

static inline unsigned long long abs(unsigned long long x)
{
    return x;
}

/* The vector types the translator spells in HLS C++ (`float4*` parameters, `make_float4`
 * constructors, the `pygpgpu_*` helper functions). Plain structs keep the `.x/.y/.z/.w`
 * field names the swizzle emitter reads; the host ctypes layout matches the natural C++
 * layout (a 3-component vector is three scalars, not four padded slots). */
typedef struct { float x; float y; } float2;
typedef struct { float x; float y; float z; } float3;
typedef struct { float x; float y; float z; float w; } float4;
typedef struct { int x; int y; } int2;
typedef struct { int x; int y; int z; } int3;
typedef struct { int x; int y; int z; int w; } int4;
typedef struct { unsigned int x; unsigned int y; } uint2;
typedef struct { unsigned int x; unsigned int y; unsigned int z; } uint3;
typedef struct { unsigned int x; unsigned int y; unsigned int z; unsigned int w; } uint4;
typedef struct { double x; double y; } double2;
typedef struct { double x; double y; double z; } double3;
typedef struct { double x; double y; double z; double w; } double4;

static inline float2 make_float2(float x, float y)
{
    float2 r;
    r.x = x;
    r.y = y;
    return r;
}

static inline float3 make_float3(float x, float y, float z)
{
    float3 r;
    r.x = x;
    r.y = y;
    r.z = z;
    return r;
}

static inline float4 make_float4(float x, float y, float z, float w)
{
    float4 r;
    r.x = x;
    r.y = y;
    r.z = z;
    r.w = w;
    return r;
}

static inline int2 make_int2(int x, int y)
{
    int2 r;
    r.x = x;
    r.y = y;
    return r;
}

static inline int3 make_int3(int x, int y, int z)
{
    int3 r;
    r.x = x;
    r.y = y;
    r.z = z;
    return r;
}

static inline int4 make_int4(int x, int y, int z, int w)
{
    int4 r;
    r.x = x;
    r.y = y;
    r.z = z;
    r.w = w;
    return r;
}

static inline uint2 make_uint2(unsigned int x, unsigned int y)
{
    uint2 r;
    r.x = x;
    r.y = y;
    return r;
}

static inline uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z)
{
    uint3 r;
    r.x = x;
    r.y = y;
    r.z = z;
    return r;
}

static inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z,
                               unsigned int w)
{
    uint4 r;
    r.x = x;
    r.y = y;
    r.z = z;
    r.w = w;
    return r;
}

static inline double2 make_double2(double x, double y)
{
    double2 r;
    r.x = x;
    r.y = y;
    return r;
}

static inline double3 make_double3(double x, double y, double z)
{
    double3 r;
    r.x = x;
    r.y = y;
    r.z = z;
    return r;
}

static inline double4 make_double4(double x, double y, double z, double w)
{
    double4 r;
    r.x = x;
    r.y = y;
    r.z = z;
    r.w = w;
    return r;
}

#endif /* PYGPGPU_HLS_DIALECT_VITIS_H */
