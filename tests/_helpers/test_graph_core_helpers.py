"""Shared helpers for the @graph core tests.

A pytest fixture has to live in a conftest to be found, but a plain helper
the test modules import lives here: the plan a graph builds for one call's
values is what every no-device assertion reads.
"""
from pygpgpu.graph.plan import GraphPlan


def _plan(graph_obj, *values) -> GraphPlan:
    """The plan a graph builds for one call's values (built on the first call)."""
    return graph_obj._plan_for(tuple(values))
