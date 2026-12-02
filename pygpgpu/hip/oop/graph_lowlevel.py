# The raw HIP graph driver wrappers: one error-checked call each.
#
# The executor (`graph_exec.py`) reads only these three spellings; keeping
# them in their own module is what keeps the ctypes shape of ROCm's graph
# API (pointers, no `_v2` suffixes, `unsigned long long` flags) in one
# place -- the same shape `hipinfo_sig_graph.py` was built from.
from __future__ import annotations

from ctypes import pointer
from typing import List, Tuple

from ..driver import HIP
from ..driver.hipinfo_sig_graph import hipKernelNodeParams


def _new_graph() -> int:
    from ..driver.hiptypes import CUgraph
    graph_id: CUgraph = CUgraph()
    HIP.hipGraphCreate(pointer(graph_id), 0)
    return graph_id.value or 0


def _add_kernel_node(graph_id: int, params: hipKernelNodeParams,
                     parent_ids: List[int]) -> int:
    from ..driver.hiptypes import CUgraph, CUgraphNode
    node_id: CUgraphNode = CUgraphNode()
    graph: CUgraph = CUgraph(graph_id)
    if parent_ids:
        parents: Tuple[CUgraphNode, ...] = tuple(CUgraphNode(pid) for pid in parent_ids)
        parents_array = (CUgraphNode * len(parents))(*parents)
        HIP.hipGraphAddKernelNode(pointer(node_id), graph, parents_array,
                                  len(parents), pointer(params))
    else:
        HIP.hipGraphAddKernelNode(pointer(node_id), graph, None, 0, pointer(params))
    return node_id.value or 0


def _instantiate(graph_id: int) -> int:
    from ..driver.hiptypes import CUgraph, CUgraphExec
    exec_id: CUgraphExec = CUgraphExec()
    HIP.hipGraphInstantiateWithFlags(pointer(exec_id), CUgraph(graph_id), 0)
    return exec_id.value or 0
