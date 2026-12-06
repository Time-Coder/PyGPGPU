# The argument sources of a subgraph call site, and the vetting they share.
#
# A subgraph call binds every parameter its signature declares, and each
# binding answers ONE question -- which parent source feeds it. The four
# answers are the same a kernel call site binds (a parent graph parameter,
# a parent body creation, a method graph's receiver member, a build-time
# scalar), so the binding helpers here read the builder's own folder,
# parameter table, creation index and binder. This module owns the TABLE
# shape and the per-call-site binding; `subgraph.py` owns the splice that
# remaps the callee's plan through it.
from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np

from .plan import GraphPlan
from .vet import _positional_params

if TYPE_CHECKING:
    # Annotation-only: a top-level import would close a cycle
    # (decorator -> build -> subgraph -> decorator).
    from .decorator import GraphKernel


# The four sources a subgraph argument may bind to, as (kind, payload) pairs.
# "param"   -> the index of the parent graph parameter feeding it
# "created" -> the NAME of the parent's body creation feeding it
# "member"  -> the receiver member attribute name feeding it (a method graph)
# "const"   -> a (value, expression) pair: the build-time scalar the call site
#              passed, snapshotted like a kernel call's constant argument; the
#              expression (None for a bare literal) is what the per-call
#              re-read folds (G-10), in the PARENT'S scope -- the AST is the
#              call site's own text.
SubgraphSources = Dict[str, Tuple[str, object]]


def refuse_callee(builder: object, node: ast.AST, name: str,
                  subgraph: "GraphKernel", message: str) -> None:
    """The refusal positioner for a subgraph boundary mistake.

    `builder._refuse` lands the error on the statement's own file line; the
    message carries both names the reader needs -- the body's spelling of the
    callee and the callee graph's own.
    """
    builder._refuse(  # ty: ignore[unresolved-attribute]
        node,
        f"the subgraph call '{name}' (of "
        f"{getattr(subgraph, '_name', name)!r}) cannot be recorded: {message}")


def source_value(sources: SubgraphSources, name: str,
                 bound: Tuple[object, ...], instance: object) -> object:
    """The VALUE one subgraph argument carries at the expanding call site."""
    kind: str
    payload: object
    kind, payload = sources[name]
    if kind == "param":
        return bound[int(payload)]  # ty: ignore[invalid-argument-type]
    if kind == "created":
        # A parent creation's plan buffer: its shape is the plan's frozen
        # fact, and the value only decides ARRAY-NESS here -- any ndarray
        # answers that; the launch binds the executor's own buffer.
        return np.zeros((1,), dtype=np.float32)
    if kind == "member":
        return getattr(instance, str(payload), None)
    return payload[0] if isinstance(payload, tuple) else payload


def array_flags_of(sources: SubgraphSources, subgraph: "GraphKernel",
                   bound: Tuple[object, ...], instance: object) -> List[bool]:
    """Whether each subgraph parameter's value is an ARRAY, from its source.

    The callee plan's own audit reads `array_flags` per parameter index, the
    same first-call fact a top-level graph's `_plan_for` derives from the
    caller's values: an array graph parameter is one a launch uploads and
    reads back, and the audit's reachability rules apply to it. A creation
    source is an array by construction (the plan's own buffer); a scalar
    member or a build-time scalar is not.
    """
    values: List[object] = []
    for name in _positional_params(subgraph.raw_func):
        if getattr(subgraph, "_is_method", False) \
                and name == getattr(subgraph, "_receiver_name"):
            continue
        values.append(source_value(sources, name, bound, instance))
    return [isinstance(value, np.ndarray) for value in values]


def _audit_subplan(plan: GraphPlan, flags: List[bool],
                   param_names: List[str]) -> None:
    """The callee plan's own audit, before its nodes are spliced.

    The same dataflow rules the parent's plan is audited with -- the
    callee's declared edges must order every array its nodes share.
    `array_flags` is derived from the expanding call site's sources (the
    value a source carries decides array-ness, exactly what a first call
    decides for a top-level graph). The callee plan is audited once per
    expansion; a second call site re-runs it, and re-running a pure check
    over the same facts answers the same refusal.
    """
    from .audit import audit  # noqa: PLC0415 - lazy: audit imports vet/plan

    audit(plan, flags, param_names, set())
