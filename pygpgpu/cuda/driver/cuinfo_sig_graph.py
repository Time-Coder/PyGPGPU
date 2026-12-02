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
    c_uint, c_int, c_size_t, c_void_p, c_uint8, c_longlong, POINTER, Structure,
    sizeof as ctypes_sizeof
)

from .cutypes import (
    CUfunction, CUgraph, CUgraphNode, CUgraphExec, CUstream, CUcontext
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


class CUDA_CONDITIONAL_NODE_PARAMS(Structure):
    """The conditional member of `CUgraphNodeParams`'s union (CUDA 12.4+).

    `handle` is created ahead of the node (`cuGraphConditionalHandleCreate`);
    `phGraph_out` is a CUDA-OWNED array the node creation populates with the
    body graphs -- one per `size` entry, so `size=2` spells an if/else pair.
    The body graphs are populated AFTER the node exists: the node is added
    first, the bodies are read back out of `phGraph_out`, and the body's
    kernel nodes are created inside them.
    """
    _fields_ = [
        ("handle", c_void_p),
        ("type", c_int),
        ("size", c_uint),
        ("phGraph_out", POINTER(CUgraph)),
        ("ctx", CUcontext),
    ]


class CUgraphNodeParams(Structure):
    """`CUgraphNodeParams`: the one-struct node spelling `cuGraphAddNode` takes.

    The union is 29 `long long` (232 bytes) in the header; only its FIRST
    member's bytes are spelled here -- the conditional struct -- and the rest
    must stay zero, which ctypes' zero-initialized memory gives. The kernel
    member is NOT spelled: kernel nodes go through `cuGraphAddKernelNode_v2`,
    whose v1 struct this module already carries; this struct is the
    conditional node's alone. Layout: 4 + 12 bytes of type/reserved, the
    232-byte union at offset 16, and `reserved2` at 248 -- 256 bytes total.
    """
    _fields_ = [
        ("type", c_int),
        ("reserved0", c_int * 3),
        ("conditional", CUDA_CONDITIONAL_NODE_PARAMS),
        ("_union_pad", c_uint8 * (232 - 32)),
        ("reserved2", c_longlong),
    ]


assert CUgraphNodeParams.conditional.offset == 16
assert ctypes_sizeof(CUgraphNodeParams) == 256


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

    # The conditional-node family (CUDA 12.4+): `cuGraphAddNode` is the one
    # entry point that carries `CUgraphNodeParams`, whose union spells the
    # conditional member; `cuGraphConditionalHandleCreate` makes the handle
    # the node reads, with `CU_GRAPH_COND_ASSIGN_DEFAULT` applying the
    # default at each launch. The condition VALUE itself is set from device
    # code (`cudaGraphSetConditional`) -- a kernel the executor generates
    # and places upstream of the node, fed the per-call condition.
    "cuGraphAddNode": {
        "args": {
            "phGraphNode": ptr_CUgraphNode,
            "hGraph": CUgraph,
            "dependencies": ptr_CUgraphNode,
            "numDependencies": c_size_t,
            "nodeParams": POINTER(CUgraphNodeParams)
        },
        "restype": c_int
    },

    "cuGraphConditionalHandleCreate": {
        "args": {
            "pHandle_out": POINTER(c_void_p),
            "hGraph": CUgraph,
            "ctx": CUcontext,
            "defaultLaunchValue": c_uint,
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
