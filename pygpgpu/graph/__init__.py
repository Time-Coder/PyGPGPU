"""The ``@graph`` decorator: a body of kernel launches, built into a fixed DAG.

A graph body is ordinary python whose statements are kernel launches. Bare
calls chain in python's own order; ``fa = kernel.launch(...)`` starts a
parallel limb and binds a token; ``fa.wait()`` / ``fa.result()`` declare a
persistent dependence (everything after the statement waits for ``fa``);
``with fa, fb:`` scopes that dependence to the block; a literal ``for`` loop
unrolls into one node per iteration. The plan is walked once -- refusing
anything else with its reason -- and audited: every array a node writes must
be ordered against every node that touches it by a declared edge, or the build
refuses naming both nodes and the array.

The python backend runs the body as written, with the tokens as real futures
(:class:`pygpgpu.futures.Future`), so the serial run and the device graph are
two executions of the same declared DAG. Device launching (cuda/hip, via the
cuGraph*/hipGraph* driver layer) lands as the next step; the other backends
have no graph API and refuse by name.
"""
from .call_forms import _BoundGraphMethod, _GraphCall
from .decorator import GraphKernel, graph

__all__ = [
    "graph",
    "GraphKernel",
]
