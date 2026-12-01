"""CUDA function signatures: the graph family.

The API used is the explicit-construction path: `cuGraphCreate`, one
`cuGraphAddKernelNode` per node (dependencies passed at creation), then
`cuGraphInstantiateWithFlags` and one `cuGraphLaunch` per call. Parameter
updates per call go through `cuGraphExecKernelNodeSetParams`, which is why the
node handles (`CUgraphNode`) are kept: an exec update names the NODE handle,
not the exec handle, and re-instantiating on every call would rebuild the
whole graph. Stream capture is deliberately not used -- the launch paths this
package runs synchronize and read back, which would invalidate a capture.
"""
from typing import Any, Dict
from ctypes import (
    c_uint, c_int, c_size_t, c_void_p, POINTER, Structure
)

from .cutypes import (
    CUfunction, CUgraph, CUgraphNode, CUgraphExec, CUstream
)


class CUDA_KERNEL_NODE_PARAMS(Structure):
    """`CUDA_KERNEL_NODE_PARAMS_v1`: the struct CUDA 12.x spells `cuGraphAddKernelNode_v2`.

    The `_v2` entry point takes this ten-field version (through CUDA 12.x it is
    still the ABI `cuGraphAddKernelNode` resolves to); the twelve-field
    12.3-and-later version only matters for `cuGraphAddNode`/`cuGraphNodeSetParams`,
    which this layer does not use.
    """
    _fields_ = [
        ("func", CUfunction),
        ("gridDimX", c_uint),
        ("gridDimY", c_uint),
        ("gridDimZ", c_uint),
        ("blockDimX", c_uint),
        ("blockDimY", c_uint),
        ("blockDimZ", c_uint),
        ("sharedMemBytes", c_uint),
        ("kernelParams", POINTER(c_void_p)),
        ("extra", c_void_p),
    ]


ptr_CUgraph = POINTER(CUgraph)
ptr_CUgraphNode = POINTER(CUgraphNode)


SIGNATURES:Dict[str, Any] = {
    "cuGraphCreate": {
        "args": {"phGraph": ptr_CUgraph, "flags": c_uint},
        "restype": c_int
    },

    "cuGraphAddKernelNode_v2": {
        "args": {
            "phGraphNode": ptr_CUgraphNode,
            "hGraph": CUgraph,
            "dependencies": ptr_CUgraphNode,
            "numDependencies": c_size_t,
            "nodeParams": POINTER(CUDA_KERNEL_NODE_PARAMS)
        },
        "restype": c_int
    },

    "cuGraphAddDependencies_v2": {
        "args": {
            "hGraph": CUgraph,
            "from": ptr_CUgraphNode,
            "to": ptr_CUgraphNode,
            "edgeData": c_void_p,
            "numDependencies": c_size_t
        },
        "restype": c_int
    },

    "cuGraphInstantiateWithFlags": {
        "args": {
            "phGraphExec": POINTER(CUgraphExec),
            "hGraph": CUgraph,
            "flags": c_uint
        },
        "restype": c_int
    },

    "cuGraphExecKernelNodeSetParams_v2": {
        "args": {
            "hGraphExec": CUgraphExec,
            "hNode": CUgraphNode,
            "nodeParams": POINTER(CUDA_KERNEL_NODE_PARAMS)
        },
        "restype": c_int
    },

    "cuGraphLaunch": {
        "args": {"hGraphExec": CUgraphExec, "hStream": CUstream},
        "restype": c_int
    },

    "cuGraphExecDestroy": {
        "args": {"hGraphExec": CUgraphExec},
        "restype": c_int
    },

    "cuGraphDestroy": {
        "args": {"hGraph": CUgraph},
        "restype": c_int
    },
}
