# The inline expansion of a `@graph` callee (section 8.4's decided contract).
#
# A graph body may call another graph, and the callee is a SUBGRAPH -- a
# reusable DAG fragment, inlined at plan build. The callee's own plan is built
# (recursively, through this module's expander) and its nodes are SPLICED into
# the parent's plan: argument sources remapped onto the parent's scope, node
# names prefixed, internal edges preserved, and the whole block joining the
# parent's spine (a bare call) or becoming one limb (`fa = sub.launch(...)`).
# The audit then sees the subgraph's writes as the parent's own, so an
# ordering the body never declared across the boundary is refused -- and the
# warm-up, the coverage check and the executor cache need no new code, because
# a spliced node is an ordinary `GraphNode`.
#
# A CUDA/HIP child-graph NODE (`cuGraphAddChildGraphNode`) is deliberately NOT
# the shape: it would need a new driver binding, a sub-executor per (subgraph,
# signature), a per-call parameter route `cuGraphExecKernelNodeSetParams` does
# not serve, an audit that cannot see through an opaque child node, and an
# OpenCL fallback that is the inlined shape anyway.
#
# Refusals that keep the boundary honest, each at build with its reason:
# a work-size bracket on a graph callee (a graph has no work size of its own),
# a METHOD graph as callee (the receiver flow does not cross the boundary), a
# value-returning subgraph (a body binds only `name = ....launch(...)` and a
# parent `return` names graph parameters only, so the value has nowhere to
# go), recursion/cycles (A -> B -> A would recurse at build; the node-edge
# rule "edges only point at earlier nodes" does not cover a subgraph cycle),
# and a subplan carrying a runtime conditional (one expansion level of
# branches is what the executors carry -- the same rule a conditional body
# applies to a nested `if`).
from __future__ import annotations

import ast
from types import FunctionType
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING, cast

import numpy as np

from .literals import LiteralFolder, _UNRESOLVED
from .plan import CreatedBuffer, GraphConditional, GraphNode, GraphPlan
from .subgraph_sources import (SubgraphSources, _audit_subplan,
                               array_flags_of, refuse_callee)
from .vet import _lookup_name, _positional_params

if TYPE_CHECKING:
    # Annotation-only: a top-level import would close a cycle
    # (decorator -> oracle_path -> build -> subgraph -> decorator).
    from .arguments import ArgumentBinder
    from .decorator import GraphKernel


class _WalkState:
    """The builder facts the expander reads, declared for `ty`'s `self` walk.

    The pattern `KernelVetMixin` established: the expander is composed into
    `BodyBuilder`, whose definitions carry the real attributes -- the MRO
    gives them to the expander's `self._builder`-reached lookups, and the
    annotations here name them so the checker resolves each read. The
    protocol members are the walk's LIVE state: the folders, tables and
    caches the splice and the binding read, and the first call's own values
    (what a source's array-ness is derived from).
    """

    _func: FunctionType
    _literals: LiteralFolder
    _param_indexes: Dict[str, int]
    _created_index: Dict[str, object]
    # The kernel-call binder: the member/refusal helpers a subgraph call
    # site's binding reuses -- exactly the ones a kernel call site reaches.
    # The annotation is a string: the runtime class is build.py's own, and
    # a top-level import of it would close the decorator cycle.
    _binder: "ArgumentBinder"
    _nodes: List[object]
    _persistent: Set[int]
    _scopes: List[Set[int]]
    _tokens: Dict[str, List[int]]
    subgraphs: Dict[str, "GraphKernel"]
    _subgraph_plans: Dict[int, object]
    _subgraph_folders: Dict[str, object]
    _spliced_creations: List[CreatedBuffer]
    _spliced_fills: Dict[str, object]
    _expanding: Set[int]
    _bound_values: Tuple[object, ...]
    _bound_instance: object

    def _node_name(self, func_name: str) -> str:
        raise NotImplementedError

    def _refuse(self, node: ast.AST, message: str) -> None:
        raise NotImplementedError


class SubgraphExpander:
    """The inline expansion one body walk uses for a graph callee.

    The class reads the walk's own facts through the builder (the literal
    folder, the parameter table, the live creation recorder, the refusal
    positioner, the in-expansion chain) and owns the three jobs the callee
    needs: resolving the callee to an expandable graph (`callee_of`),
    binding its call site onto the parent's scope (`bind_callee_site`), and
    splicing its audited plan into the parent's (`expand`). The builder
    composes it once and reaches it from `_record_call`.
    """

    def __init__(self, builder: "_WalkState") -> None:
        self._builder: "_WalkState" = builder

    # ---------- resolution ----------

    def callee_of(self, name: str, node: ast.expr) -> Optional["GraphKernel"]:
        """The graph a body name names, vetted for expansion, or None.

        A name whose lookup answers a `GraphKernel` is a subgraph callee;
        anything else (a kernel, a python builtin, an undefined name) is the
        kernel path's business. Two vet refusals are the expansion's own: a
        METHOD graph (the receiver flow does not cross the boundary -- the
        callee's body would need the parent's receiver, and the parent's
        members are already the parent graph's own data flow), and a callee
        already on the expansion chain (recursion/cycles: A -> B -> A would
        recurse at build). The result is cached per body name, like the
        kernel vet's cache.
        """
        builder: "_WalkState" = self._builder
        cache: Dict[str, "GraphKernel"] = builder.subgraphs
        if name in cache:
            return cache[name]
        value: Optional[object] = _lookup_name(
            builder._func, name)
        if value is None or type(value).__name__ != "GraphKernel":
            return None
        callee: "GraphKernel" = value  # ty: ignore[invalid-assignment]
        if getattr(callee, "_is_method", False):
            refuse_callee(
                builder, node, name, callee,
                "a method graph takes a receiver, and the receiver flow does "
                "not cross a subgraph boundary: give the callee plain graph "
                "parameters (the parent's members are the parent graph's own "
                "data flow)")
        if id(callee) in builder._expanding:
            chain: str = " -> ".join(sorted(
                getattr(entry, "_name", "?") for entry
                in builder._expanding))
            refuse_callee(
                builder, node, name, callee,
                f"a graph cannot call itself or a graph that calls it ({chain} "
                f"-> {name} would recurse at build): the plan is a fixed DAG, "
                f"and no spelling unrolls a cycle")
        cache[name] = callee
        return callee

    # ---------- call-site binding ----------

    def bind_callee_site(self, call: ast.Call, subgraph: "GraphKernel",
                         func_name: str) -> SubgraphSources:
        """Which parent source feeds each subgraph parameter, in its order.

        The same four answers a kernel call site binds -- a parent graph
        parameter (by index), a parent body creation (by name), a receiver
        member (by attribute, a method graph's call site), a build-time
        scalar (the call site's own text, snapshotted with its expression
        for the per-call re-read) -- and nothing else: a name the build
        cannot evaluate refuses exactly where a kernel call site's does.
        """
        builder: "_WalkState" = self._builder
        folder: LiteralFolder = builder._literals
        param_indexes: Dict[str, int] = builder._param_indexes
        created_index: Dict[str, object] = builder._created_index
        callee_params: List[str] = _positional_params(subgraph.raw_func)
        if getattr(subgraph, "_is_method", False):
            callee_params = [name for name in callee_params
                             if name != getattr(subgraph, "_receiver_name")]
        sources: SubgraphSources = {}
        position: int = 0
        for argument in call.args:
            if isinstance(argument, ast.Starred):
                refuse_callee(builder, call, func_name, subgraph,
                              "a graph body's subgraph calls name their "
                              "arguments directly (no *args)")
            if position >= len(callee_params):
                refuse_callee(builder, call, func_name, subgraph,
                              f"the call passes more arguments than the "
                              f"subgraph declares ({len(callee_params)})")
            self._bind_one(argument, callee_params[position],
                           sources, folder, param_indexes,
                           created_index, call, func_name, subgraph)
            position += 1
        for keyword in call.keywords:
            if keyword.arg is None:
                refuse_callee(builder, call, func_name, subgraph,
                              "a graph body's subgraph calls name their "
                              "arguments directly (no **kwargs)")
            if keyword.arg not in callee_params:
                refuse_callee(builder, call, func_name, subgraph,
                              f"'{keyword.arg}' is not a parameter of the "
                              f"subgraph")
            if keyword.arg in sources:
                refuse_callee(builder, call, func_name, subgraph,
                              f"the call binds '{keyword.arg}' twice")
            keyword_name: str = keyword.arg  # ty: ignore[invalid-assignment]
            self._bind_one(keyword.value, keyword_name, sources, folder,
                           param_indexes, created_index, call,
                           func_name, subgraph)
        for callee_param in callee_params:
            if callee_param not in sources:
                refuse_callee(builder, call, func_name, subgraph,
                              f"the call passes no argument for "
                              f"'{callee_param}': a subgraph call binds every "
                              f"parameter its signature declares")
        return sources

    def _bind_one(self, argument: ast.expr, callee_param: str,
                  sources: SubgraphSources, folder: LiteralFolder,
                  param_indexes: Dict[str, int],
                  created_index: Dict[str, object],
                  call: ast.Call, func_name: str,
                  subgraph: "GraphKernel") -> int:
        """Bind one call-site argument onto one subgraph parameter.

        The answer is the position consumed (always one -- the caller's own
        loop advances it); the refusal is the boundary's own, raised through
        `refuse_callee`. The binder is the builder's own -- its member and
        refusal helpers are exactly the ones a kernel call site reaches.
        """
        builder: "_WalkState" = self._builder
        binder: object = builder._binder
        if isinstance(argument, ast.Name) and argument.id in created_index:
            sources[callee_param] = ("created", argument.id)
            return 1
        member: Optional[str] = binder._member_of(argument)
        if member is not None:
            sources[callee_param] = ("member", member)
            return 1
        literal: object = folder.literal_object(argument)
        if literal is not _UNRESOLVED:
            if isinstance(literal, np.ndarray):
                binder._refuse_an_array(argument, callee_param,
                                                literal)
            sources[callee_param] = (
                "const", (literal, None if isinstance(argument, ast.Constant)
                          else argument))
            return 1
        if not isinstance(argument, ast.Name):
            refuse_callee(
                builder, call, func_name, subgraph,
                f"the call passes '{callee_param}' an expression the build "
                f"cannot evaluate: a subgraph call's arguments are the "
                f"graph's own parameters, named directly, build-time "
                f"scalars, body creations, or a method graph's receiver "
                f"members (`self.<attr>`)")
        named: ast.Name = argument  # ty: ignore[invalid-assignment]
        graph_index: Optional[int] = param_indexes.get(named.id)
        if graph_index is None:
            binder._not_a_parameter(argument, named.id)
        sources[callee_param] = ("param", graph_index)
        return 1

    # ---------- expansion ----------

    def expand(self, call: ast.Call, subgraph: "GraphKernel", spine: bool,
               token: Optional[str], func_name: str) -> List[int]:
        """Splice the callee's audited plan into the parent's, and return the block.

        The callee plan builds ONCE per callee (cached on the builder, like
        the kernel vet's cache) and is spliced per CALL SITE: node names
        prefixed with the call site's own deduplicated name (`inner.fill`,
        `inner#2.fill`), argument sources remapped onto the parent's scope,
        internal edges re-indexed onto the parent's node list, the callee's
        own creations renamed and appended to the parent's plan. The block
        the call instantiates is the list of spliced node indexes: a bare
        call's exits join the persistent set (the spine), a token carries
        the whole block (`fa.wait()` / `with fa:` connect EVERY node of the
        block to what follows), and a never-waited token leaves the block a
        free limb whose entries still inherit the call site's own parents.
        """
        builder: "_WalkState" = self._builder
        sub_plan: GraphPlan
        callee_folder: LiteralFolder
        sub_plan, callee_folder = self._plan_of(subgraph)
        if sub_plan.returned_params:
            refuse_callee(
                builder, call, func_name, subgraph,
                f"it returns a value ({', '.join(sub_plan.returned_params)}): "
                f"a subgraph's return has nowhere to go -- a body binds only "
                f"`name = ....launch(...)` and a parent return names graph "
                f"parameters. Write into an array parameter instead")
        for sub_node in sub_plan.nodes:
            if isinstance(sub_node, GraphConditional):
                refuse_callee(
                    builder, call, func_name, subgraph,
                    "it carries a runtime conditional, and a conditional "
                    "cannot be inlined yet: one expansion level of branches "
                    "is what the executors carry (flatten the branches, or "
                    "fold the inner condition at build)")
        bound: Tuple[object, ...] = builder._bound_values
        instance: object = builder._bound_instance
        sources: SubgraphSources = self.bind_callee_site(call, subgraph,
                                                         func_name)
        flags: List[bool] = array_flags_of(sources, subgraph, bound, instance)
        _audit_subplan(sub_plan, flags,
                       list(_positional_params(subgraph.raw_func)))
        prefix: str = builder._node_name(func_name)
        block: List[int] = self._splice(sub_plan, sources, prefix,
                                        callee_folder, subgraph, bound,
                                        instance, spine, token)
        self._adopt_creations(sub_plan, prefix)
        return block

    def _plan_of(self, subgraph: "GraphKernel") -> "Tuple[GraphPlan, LiteralFolder]":
        """The callee's own plan, built once per callee and cached.

        The build is the callee's own walk -- a BodyBuilder over its body,
        whose expansion chain carries THIS builder's chain plus the callee
        (so a cycle refuses wherever it closes). The folder travels with the
        plan: the callee's own constants (`fill[(4,)](out, SCALE)` inside its
        body) re-read against the callee's module, while the call-site
        constants the parent passed re-read against the parent's -- the
        per-node folder table covers both.
        """
        builder: "_WalkState" = self._builder
        cache: Dict[int, object] = builder._subgraph_plans
        if id(subgraph) in cache:
            cached: object = cache[id(subgraph)]
            return cached  # ty: ignore[invalid-return-type]
        from .build import BodyBuilder  # noqa: PLC0415 - build imports this module

        sub_builder: BodyBuilder = BodyBuilder(
            subgraph.raw_func, subgraph._params, None, None,
            expanding=(builder._expanding | {id(subgraph)}))
        plan: GraphPlan = sub_builder.build()
        cache[id(subgraph)] = (plan, sub_builder._literals)
        return plan, sub_builder._literals

    def _splice(self, sub_plan: GraphPlan, sources: SubgraphSources,
                prefix: str, callee_folder: LiteralFolder,
                subgraph: "GraphKernel", bound: Tuple[object, ...],
                instance: object, spine: bool,
                token: Optional[str]) -> List[int]:
        """The splice itself: remap, rename, append; answer the block's indexes."""
        builder: "_WalkState" = self._builder
        nodes: List[object] = builder._nodes
        base: int = len(nodes)
        outer: Set[int] = set(builder._persistent)
        for scope in builder._scopes:
            outer |= scope
        param_names: List[str] = _positional_params(subgraph.raw_func)
        folders: Dict[str, object] = builder._subgraph_folders
        block: List[int] = []
        for position, sub_node in enumerate(sub_plan.nodes):
            if isinstance(sub_node, GraphConditional):
                continue  # refused above; the walk only splices kernel nodes
            new_node: GraphNode = GraphNode(
                f"{prefix}.{sub_node.name}", sub_node.kernel,
                sub_node.work_sizes, {}, set(), None)
            new_node.bracket_stated = sub_node.bracket_stated
            self._remap_arguments(new_node, sub_node, sources, param_names,
                                  prefix, callee_folder, folders)
            self._reindex_parents(new_node, sub_node, base, outer)
            nodes.append(new_node)
            block.append(base + position)
        parents_by_index: List[Set[int]] = [
            set(getattr(nodes[index], "parents")) for index in block]
        consumed: Set[int] = set()
        for parents in parents_by_index:
            consumed |= parents.intersection(block)
        exits: List[int] = [index for index in block if index not in consumed]
        if spine:
            builder._persistent.update(exits)
        if token is not None:
            builder._tokens[token] = list(block)
        return block

    def _reindex_parents(self, new_node: GraphNode, sub_node: GraphNode,
                         base: int, outer: Set[int]) -> None:
        """Point one spliced node's edges at the parent's node list.

        The callee's parents are ITS plan's indexes (position there == block
        position here, because the splice preserves order); an internal edge
        re-indexes onto the parent's list, and an entry node (no internal
        parent) inherits the call site's own parents -- the spine order and
        the scopes the call site sits under order the block against
        everything recorded before it.
        """
        if sub_node.parents:
            for parent in sub_node.parents:
                new_node.parents.add(base + parent)
        else:
            new_node.parents.update(outer)

    def _remap_arguments(self, new_node: GraphNode, sub_node: GraphNode,
                         sources: SubgraphSources, sub_params: List[str],
                         prefix: str, callee_folder: LiteralFolder,
                         folders: Dict[str, object]) -> None:
        """Point one spliced node's argument tables at the parent's scope.

        Every table remaps through the subgraph parameter the kernel
        parameter was bound to: `arg_params` to the parent's parameter
        index (or into `arg_consts`/`arg_created`/`arg_members`, when the
        source is a constant, a creation or a member), the callee's own
        creation references to their renamed parent-plan names, and the
        per-node constant folder to the callee's (whose scope the callee's
        own constant expressions were spelled in). The callee's `arg_consts`
        for a parameter that is NOT a subgraph parameter (an inner call's
        own constant) travel unchanged.
        """
        folders[new_node.name] = callee_folder
        for kernel_param, value in sub_node.arg_consts.items():
            if kernel_param in sub_node.arg_params:
                continue  # remapped below from its source
            new_node.arg_consts[kernel_param] = value
        for kernel_param, expr in sub_node.const_exprs.items():
            if kernel_param in sub_node.arg_params:
                continue
            new_node.const_exprs[kernel_param] = expr
        for kernel_param, sub_index in sub_node.arg_params.items():
            source_name: str = sub_params[int(sub_index)]
            kind: str
            payload: object
            kind, payload = sources[source_name]
            if kind == "param":
                # The payload IS the parent parameter index (the binder's
                # own record); the narrowing is by kind, spelled as a cast.
                parent_index: int = cast(int, payload)
                new_node.arg_params[kernel_param] = parent_index
            elif kind == "created":
                new_node.arg_created[kernel_param] = str(payload)
            elif kind == "member":
                new_node.arg_members[kernel_param] = str(payload)
            else:
                value_of: object
                expression: object
                const_pair: tuple = payload  # ty: ignore[invalid-assignment]
                value_of, expression = const_pair
                new_node.arg_consts[kernel_param] = value_of
                if expression is not None:
                    new_node.const_exprs[kernel_param] = expression
        for kernel_param, created_name in sub_node.arg_created.items():
            new_node.arg_created[kernel_param] = f"{prefix}.{created_name}"
        for kernel_param, member in sub_node.arg_members.items():
            if kernel_param not in new_node.arg_members:
                new_node.arg_members[kernel_param] = member

    def _adopt_creations(self, sub_plan: GraphPlan, prefix: str) -> None:
        """The subgraph's own creation buffers, renamed into the parent's plan.

        The executor allocates each and writes its initial value once, the
        oracle builds a fresh numpy array per call -- exactly what a parent
        creation gets. The dotted prefix (`inner.tmp`) cannot collide with a
        parent creation's name: parent names are body identifiers, and no
        identifier carries a dot.
        """
        builder: "_WalkState" = self._builder
        staged: List[CreatedBuffer] = builder._spliced_creations
        fills: Dict[str, object] = builder._spliced_fills
        for created in sub_plan.created:
            renamed: CreatedBuffer = CreatedBuffer(
                f"{prefix}.{created.name}", created.shape, created.dtype)
            staged.append(renamed)
            fills[renamed.name] = sub_plan.creation_fill.get(created.name, 0)
