"""HIP function signatures: the graph family.

Built from ROCm's own headers (`hip_runtime_api.h`), NOT derived from the
CUDA table -- the API shape is CUDA 11's, but the ABI details differ exactly
where it hurts: `hipKernelNodeParams` spells its fields in ALPHABETICAL order
(`blockDim, extra, func, gridDim, kernelParams, sharedMemBytes`) and carries
`dim3` STRUCTS for the grid and block dimensions, where CUDA's
`CUDA_KERNEL_NODE_PARAMS` spells flat `gridDimX/Y/Z` fields. Copying the CUDA
struct would hand the driver a scrambled layout, and the graph would launch
silently wrong shapes -- the same class of bug the hipBLAS enum values guard
against, at the ABI level.
"""
from typing import Any, Dict
from ctypes import (
    c_uint, c_int, c_size_t, c_uint64, c_void_p, POINTER, Structure
)

from .hiptypes import (
    CUgraph, CUgraphNode, CUgraphExec, CUstream
)


class hipDim3(Structure):
    """`dim3`: three uint32 fields, exactly the header's spelling."""
    _fields_ = [
        ("x", c_uint),
        ("y", c_uint),
        ("z", c_uint),
    ]


class hipKernelNodeParams(Structure):
    """`hipKernelNodeParams`, field order per the ROCm header (alphabetical)."""
    _fields_ = [
        ("blockDim", hipDim3),
        ("extra", POINTER(c_void_p)),
        ("func", c_void_p),
        ("gridDim", hipDim3),
        ("kernelParams", POINTER(c_void_p)),
        ("sharedMemBytes", c_uint),
    ]


ptr_hipGraph = POINTER(CUgraph)
ptr_hipGraphNode = POINTER(CUgraphNode)


SIGNATURES:Dict[str, Any] = {
    # hipError_t hipGraphCreate(hipGraph_t* pGraph, unsigned int flags);
    "hipGraphCreate": {
        "args": {"pGraph": ptr_hipGraph, "flags": c_uint},
        "restype": c_int
    },

    # hipError_t hipGraphDestroy(hipGraph_t graph);
    "hipGraphDestroy": {
        "args": {"graph": CUgraph},
        "restype": c_int
    },

    # hipError_t hipGraphAddKernelNode(hipGraphNode_t* pGraphNode,
    #        hipGraph_t graph, const hipGraphNode_t* pDependencies,
    #        size_t numDependencies, const hipKernelNodeParams* pNodeParams);
    "hipGraphAddKernelNode": {
        "args": {
            "pGraphNode": ptr_hipGraphNode,
            "graph": CUgraph,
            "pDependencies": ptr_hipGraphNode,
            "numDependencies": c_size_t,
            "pNodeParams": POINTER(hipKernelNodeParams)
        },
        "restype": c_int
    },

    # hipError_t hipGraphAddDependencies(hipGraph_t graph,
    #        const hipGraphNode_t* pFrom, const hipGraphNode_t* pTo,
    #        size_t numDependencies);
    "hipGraphAddDependencies": {
        "args": {
            "graph": CUgraph,
            "pFrom": ptr_hipGraphNode,
            "pTo": ptr_hipGraphNode,
            "numDependencies": c_size_t
        },
        "restype": c_int
    },

    # hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t* pGraphExec,
    #        hipGraph_t graph, unsigned long long flags);
    "hipGraphInstantiateWithFlags": {
        "args": {
            "pGraphExec": POINTER(CUgraphExec),
            "graph": CUgraph,
            "flags": c_uint64
        },
        "restype": c_int
    },

    # hipError_t hipGraphExecKernelNodeSetParams(hipGraphExec_t hGraphExec,
    #        hipGraphNode_t hNode, const hipKernelNodeParams* pNodeParams);
    "hipGraphExecKernelNodeSetParams": {
        "args": {
            "hGraphExec": CUgraphExec,
            "hNode": CUgraphNode,
            "pNodeParams": POINTER(hipKernelNodeParams)
        },
        "restype": c_int
    },

    # hipError_t hipGraphLaunch(hipGraphExec_t graphExec, hipStream_t stream);
    "hipGraphLaunch": {
        "args": {"graphExec": CUgraphExec, "stream": CUstream},
        "restype": c_int
    },

    # hipError_t hipGraphExecDestroy(hipGraphExec_t graphExec);
    "hipGraphExecDestroy": {
        "args": {"graphExec": CUgraphExec},
        "restype": c_int
    },
}
