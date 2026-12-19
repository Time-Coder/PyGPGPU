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
 */
#ifndef PYGPGPU_HLS_DIALECT_VITIS_H
#define PYGPGPU_HLS_DIALECT_VITIS_H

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

#endif /* PYGPGPU_HLS_DIALECT_VITIS_H */
