# The warm-up of a `@graph` call: compile every node's kernel WITHOUT
# launching it, and resolve the coverage facts each node's launch is
# checked against.
#
# A graph node needs the device handle and the parsed argument layout in
# its kernel's cache, and only the kernel's own compile puts both there --
# which is why the warm-up runs the kernel's PREPARE phase only. Whether
# the kernel still compiles or is already in the cache (another graph or a
# plain call put it there), the node carries the same facts: the coverage
# fields come from the cache entry, and a body creation's domain extent
# from the warm values -- the two coverage checks (instantiation and per
# call) read them, so an already-compiled node cannot lose the check.
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..kernel import PyKernel
from ..utils import detect_work_size
from .bindings import _member_arrays_of, _matching_cache_entry, _node_arg_dtypes
from .coverage import _node_coverage, _node_domain
from .plan import CreatedBuffer, GraphConditional, GraphNode, GraphPlan
from .scene_binding import scene_dtypes, scene_params_of
from .scene_node import (GRAPH_NODE_OPTIX_REASON, node_positional_values,
                         refuse_and_name_scene_node)
from .vet import _positional_params


def _all_kernel_nodes(plan: GraphPlan) -> "List[GraphNode]":
    """Every kernel node the plan carries, outer and conditional bodies.

    A branch may run on any call, so its nodes warm, bind and read back
    exactly like the outer ones -- the executor walks the same lists.
    """
    nodes: List[GraphNode] = []
    for node in plan.nodes:
        if isinstance(node, GraphConditional):
            for body in node.bodies:
                nodes.extend(body)
        else:
            nodes.append(node)
    return nodes


def resolve_auto_work_sizes(node: GraphNode, values: "Tuple[object, ...]",
                            instance: object) -> None:
    """Freeze the launch geometry of one node whose call spelled no bracket.

    A node with NO work-size bracket derives its geometry the way a plain
    launch does -- from its own magic loop's domain -- instead of refusing
    (section 8.3's decided contract). The derivation reads the same facts
    the coverage check reads: the compiled entry's launch dimensions and
    the call's values, whose product is the domain's total. The chosen
    shape is the plain path's own heuristic (`utils.detect_work_size` at
    the 256-per-group budget, divisors only, so the total divides exactly),
    and it is FROZEN on the node: a graph freezes the launch geometry per
    instantiation, and the executor cache keys on the argument signature --
    a differently-shaped call instantiates another executor whose warm-up
    re-derives the shape from ITS values.

    A gid-style body states its domain with the bracket alone (`work_size_dims`
    empty): there is no loop to read an extent from, so a bracket-less call of
    one refuses with the bracket spelling -- the same refusal the plain path
    makes (`the work size cannot be derived`), never a buffer-shape guess.
    A zero-length domain freezes `(1, 1)`: one work item the bounds guard
    skips, which covers the empty domain the way any bracket does.
    """
    if node.work_sizes is not None:
        if node.bracket_stated:
            # A stated bracket is the plan's frozen fact: it never
            # re-derives, and it is what every warm-up's coverage check
            # compares against.
            return
        # A derived bracket is per-warm-up: the previous warm-up's shape is
        # not this call's answer (the plan is shared by every executor, so a
        # different-shaped call re-warms with its own signature). Reset and
        # re-derive from THIS call's values.
        node.work_sizes = None
    dims: object = node._coverage_dims
    entries: Optional[List[object]] = dims if isinstance(dims, list) else None
    if not entries:
        kernel_name: str = node.kernel.raw_func.__name__  # ty: ignore[unresolved-attribute]
        raise ValueError(
            f"the node launching '{kernel_name}' carries no work-size bracket and "
            f"its body dispatches on the work-item queries (a gid-style body), so "
            f"the geometry cannot be derived: state one "
            f"(`{node.name}[(blocks, threads)](...)` in the graph body) or give "
            f"the kernel a magic loop to derive it from")
    extents: List[int] = _node_domain(
        node, list(entries),
        node._coverage_param_names, values, instance,
        node._coverage_member_names)
    total: int = 1
    for extent in extents:
        total *= int(extent)
    if total <= 0:
        node.work_sizes = (1, 1)
        return
    # The plain path's own heuristic, at its own per-group budget: the local
    # size divides the total, so blocks = total // local exactly.
    _global: Tuple[int, ...]
    _local: Tuple[int, ...]
    _global, _local = detect_work_size(256, (total,))
    threads: int = int(_local[0])
    node.work_sizes = (total // threads if threads else 1, threads or 1)


def _created_by_name(plan: GraphPlan, name: str) -> CreatedBuffer:
    """The plan's CreatedBuffer one body creation name answers."""
    for created in plan.created:
        if created.name == name:
            return created
    raise KeyError(f"the plan carries no creation named '{name}'")


def _array_param_set_of(flags: Optional[List[bool]]) -> set:
    """The graph parameter indexes that carry ARRAYS (from the first call's flags)."""
    return set(index for index, flag in enumerate(flags or []) if flag)


class _WarmupMixin:
    """The warm-up: compile every node's kernel without launching it.

    The host object's own state is declared here as annotations -- the same
    pattern `_DevicePathMixin` follows -- so `ty` resolves what `self` reads;
    the composed class carries the real definitions and the MRO gives them
    to `self`.
    """

    _array_flags: Optional[List[bool]]

    def _warm_kernels(self, plan: GraphPlan, bound: Tuple[object, ...],
                      backend: str, device_keys: List[str],
                      instance: object = None) -> None:
        """Compile every node's kernel WITHOUT executing it.

        A graph node needs the device handle (`CUfunction`) and the parsed
        argument layout in its kernel's cache, and only the kernel's own
        compile puts both there. The warm-up therefore runs the kernel's
        PREPARE phase only -- the backend/device resolution, the argument
        typing and the compile -- and never the launch: the old warm-up ran
        each node's kernel for real on the caller's own arrays, so the
        graph's first call answered every kernel's effect twice (the
        reference's G-01), and an unsupported node kernel managed one real
        run before its error surfaced (G-07). The prepare phase's only host
        work is the host-region discovery run, which executes on isolated
        copies, and the created-value evaluation, which builds new arrays --
        neither touches the caller's data.

        The device keys name the devices the executor resolves its context
        from, so a kernel is compiled on the device the graph launches it
        on, and the entry match (`_matching_cache_entry`) reads the same
        keys -- a compile for another device of the backend does not satisfy
        this node.
        """
        array_params: set = _array_param_set_of(self._array_flags)
        for node in _all_kernel_nodes(plan):
            kernel: PyKernel = node.kernel
            member_arrays: set = _member_arrays_of(node, instance)
            created_by_name: Dict[str, object] = {
                created.name: created for created in plan.created}
            expected_dtypes: Dict[str, np.dtype] = _node_arg_dtypes(
                node, bound, instance, created_by_name)
            # The node's own positional arguments, in the kernel's declaration
            # order (`scene_node.node_positional_values` names the sources). The
            # values are what the TYPES are read from -- nothing is launched --
            # so the caller's arrays and scenes pass unchanged. BOTH branches
            # build them: the prepare compiles with them, and the node's warm
            # values (below) record them either way.
            values: List[object] = node_positional_values(node, bound, instance, plan)
            # A node taking an rt.Scene: its flattened pointer parameters, read
            # from the scene's manifest this call, join the layout match, and
            # its triangle arrays' dtypes the dtype check. The backends without
            # a traversal refuse the node here, by name.
            scenes: Dict[str, int] = scene_params_of(node, tuple(bound))
            scene_pointers: Dict[str, List[str]] = refuse_and_name_scene_node(
                backend, node, scenes, tuple(bound), device_keys)
            for scene_param in scenes:
                expected_dtypes.update(scene_dtypes(scene_param))  # ty: ignore[no-matching-overload]
            # The warm values travel with the node on BOTH branches: a body
            # creation's extent reads the fresh array the warm-up built (its
            # shape IS the plan's frozen shape) through `_warm_creation_value`
            # -- and a node skipped as already-compiled owes the plan the
            # same fact, or a creation-fed domain would raise KeyError later.
            node._warm_values = {
                name: value for name, value
                in zip(_positional_params(kernel.raw_func), values)
                if name != kernel._self_param}
            # The one cache match, the same one each executor's
            # `_device_kernel` reads: whether the kernel still compiles
            # decides only whether the prepare below runs -- the entry is
            # what the coverage facts come from on BOTH branches. The skip
            # branch is exactly where they used to be lost: a node whose
            # kernel another graph (or a plain call) had compiled carried no
            # coverage fields, and a bracket smaller than the loop's domain
            # then wrote only part of it and returned (G-04's other half).
            entry: object = _matching_cache_entry(
                kernel, node, array_params, member_arrays, device_keys,
                expected_dtypes, scene_pointers)
            if entry is None:
                # One prepare, no launch: `plan.entry` lands in the kernel's
                # `_cache` at the end of the prepare phase
                # (`_prepare_launch`), which is the fact the executor's
                # `_device_kernel` reads. The device key selects the device
                # the graph launches on (the same `_resolve_device` call the
                # real launch path makes).
                warm_instance: object = instance if getattr(kernel, "_is_method", False) \
                    else None
                from ..kernel.decorator.launch_plan import LaunchPlan  # noqa: PLC0415 (import cycle)
                warm_plan: object = LaunchPlan()
                device_sel: str = device_keys[0]
                kernel._prepare_launch(warm_plan, warm_instance, tuple(values),
                                       backend, device_sel, None, None, "call")
                entry = _matching_cache_entry(
                    kernel, node, array_params, member_arrays, device_keys,
                    expected_dtypes, scene_pointers)
            if scenes:
                # WHICH traversal the node runs. A graph node is an ordinary
                # kernel launch inside the backend's graph, so on CUDA it is
                # the compiled `__global__` kernel -- the linear traversal --
                # never the OptiX raygen program the same cache entry may also
                # carry (`optixLaunch` cannot be captured by a CUDA graph).
                node.rt_path = "hiprt" if backend == "hip" else "linear"
                node.optix_reason = GRAPH_NODE_OPTIX_REASON if backend == "cuda" else ""
            if entry is not None:
                # The coverage facts the entry records (its launch dimensions
                # and the parameter-name table): the per-call invoke re-runs
                # the check with them, because a counted domain reads the
                # call's own n and only the VALUE decides the comparison.
                node._coverage_dims = entry[2]
                node._coverage_param_names = entry[8].get("param_names") or {}
                node._coverage_member_names = list(
                    entry[8].get("work_size_members") or [])
                # A node whose call spelled no bracket derives its geometry
                # HERE, from its own magic loop's domain over this first
                # call's values (section 8.3) -- the coverage facts are in
                # hand, and the resolution is frozen per node: a stated
                # bracket never re-derives, and a derived one is baked into
                # the executor this warm-up precedes.
                # `bound`, not the node's positional values: the mapping in
                # `arg_params` indexes the GRAPH's parameters, and
                # `coverage.self_value_of` reads through it.
                resolve_auto_work_sizes(node, tuple(bound), instance)
        # The coverage check runs for EVERY node with a STATED bracket, skip
        # or warm: a bracket smaller than the loop's domain leaves part of the
        # domain unwritten, which the plain launch refuses with its own check
        # -- the same rule, resolved from the compiled entry's launch
        # dimensions and the first call's values. `_coverage_dims` stays None
        # for a node whose kernel has no launch dimensions (a gid-style body
        # states its domain with the bracket alone; its resolution refused
        # above). A node whose call spelled no bracket skips the check here
        # -- its geometry was derived FROM its domain, so the check would
        # compare a number against itself -- and the per-call invoke skips it
        # the same way (nothing stated, nothing to compare).
        for node in _all_kernel_nodes(plan):
            if node._coverage_dims is None or node.work_sizes is None:
                continue
            _node_coverage(node, node._coverage_dims,
                           node._coverage_param_names,
                           node._coverage_member_names,
                           bound, instance)
