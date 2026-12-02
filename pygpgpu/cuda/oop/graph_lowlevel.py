# The CUDA graph low level: the raw driver wrappers the executor calls.
#
# Everything backend-neutral (the scalar/extent helpers, the layout match, the
# worker pool) lives in `pygpgpu/graph/bindings.py`, which both backends'
# executors import; this module keeps only the ctypes spelling of one CUDA
# driver call -- `cuGraph*`, the `_v2` entry points CUDA 12.x resolves the
# plain names to.
from __future__ import annotations

from ctypes import pointer
from typing import List, Tuple

from ..driver import CUDA
from ..driver.cutypes import CUgraph, CUgraphExec, CUgraphNode
from ..driver.cuinfo_sig_graph import CUDA_KERNEL_NODE_PARAMS


def _new_graph() -> int:
    graph_id: CUgraph = CUgraph()
    CUDA.cuGraphCreate(pointer(graph_id), 0)
    return graph_id.value or 0


def _add_kernel_node(graph_id: int, params: CUDA_KERNEL_NODE_PARAMS,
                     parent_ids: List[int]) -> int:
    node_id: CUgraphNode = CUgraphNode()
    graph: CUgraph = CUgraph(graph_id)
    if parent_ids:
        parents: Tuple[CUgraphNode, ...] = tuple(CUgraphNode(pid) for pid in parent_ids)
        parents_array = (CUgraphNode * len(parents))(*parents)
        CUDA.cuGraphAddKernelNode_v2(pointer(node_id), graph, parents_array,
                                     len(parents), pointer(params))
    else:
        CUDA.cuGraphAddKernelNode_v2(pointer(node_id), graph, None, 0, pointer(params))
    return node_id.value or 0


def _add_conditional_node(graph_id: int, parent_ids: List[int],
                          params: object) -> int:
    """One conditional node through `cuGraphAddNode` (CUDA 12.4+).

    `params` is the `CUgraphNodeParams` whose conditional member spells the
    handle, the node type, the body count and the `phGraph_out` array CUDA
    populates with the body graphs DURING the call -- the caller reads them
    back out of that array afterwards and creates the bodies' nodes inside.
    """
    node_id: CUgraphNode = CUgraphNode()
    graph: CUgraph = CUgraph(graph_id)
    if parent_ids:
        parents: Tuple[CUgraphNode, ...] = tuple(CUgraphNode(pid) for pid in parent_ids)
        parents_array = (CUgraphNode * len(parents))(*parents)
        CUDA.cuGraphAddNode(pointer(node_id), graph, parents_array,
                            len(parents), params)
    else:
        CUDA.cuGraphAddNode(pointer(node_id), graph, None, 0, params)
    return node_id.value or 0


def _instantiate(graph_id: int) -> int:
    exec_id: CUgraphExec = CUgraphExec()
    CUDA.cuGraphInstantiateWithFlags(pointer(exec_id), CUgraph(graph_id), 0)
    return exec_id.value or 0
