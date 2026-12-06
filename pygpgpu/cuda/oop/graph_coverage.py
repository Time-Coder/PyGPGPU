# The per-call coverage re-run a graph executor's invoke applies.
#
# The executor cache keys scalars by TYPE, so a same-signature call can
# carry a bigger n than its bracket covers: a counted domain (`range(n)`
# over a parameter) reads the call's own n, and only the VALUE decides the
# comparison. The facts (the compiled entry's launch dimensions, the
# parameter-name table and the receiver-member extent names) live on the
# node -- the warm-up resolved them when the entry first matched -- and the
# invoke re-runs the check with them before every launch, the same rule the
# instantiation itself applied. The CUDA and HIP executors are structurally
# identical here, which is what makes one helper serve both.
from __future__ import annotations

from typing import List, Tuple

from ...graph.plan import GraphConditional, GraphPlan
from ...graph.coverage import _node_coverage


def check_call_coverage(plan: GraphPlan, values: Tuple[object, ...],
                        instance: object) -> None:
    """Re-run every node's bracket-vs-domain coverage with THIS call's values.

    A conditional's body nodes participate: the branch may run on any call,
    so its counted domains count too (the same reach the warm-up's
    `_all_kernel_nodes` gives its check).
    """
    nodes: List[object] = []
    for node in plan.nodes:
        if isinstance(node, GraphConditional):
            for body in node.bodies:
                nodes.extend(body)
        else:
            nodes.append(node)
    for node in nodes:
        dims: object = node._coverage_dims
        if dims is None or node.work_sizes is None:
            # A bracket-less node compares nothing: its geometry was derived
            # FROM its own domain at the warm-up (section 8.3), so any
            # "supplied < needed" answer would be a number against itself.
            # The shape a later call carries cannot under-cover it either --
            # the derivation read THIS call's signature, and the executor
            # cache keys on exactly that signature.
            continue
        _node_coverage(node, dims, node._coverage_param_names,
                       node._coverage_member_names, values, instance)
