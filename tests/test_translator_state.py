# The translator mixins' shared-state contract.
#
# `FunctionTranslator` composes 39 mixins; every one of them may reach `self.<name>`,
# which makes the *instance* a namespace whose fields are declared nowhere as a whole.
# The regression the vocabulary prevents is the lazy attribute: a mixin assigns
# `self.something = x` on first use and a second mixin reads `getattr(self, "something",
# fallback)` -- and when the reader's file never names the writer's, a rename on one side
# silently degrades every read to the fallback, with nothing failing. These tests pin the
# two halves of the contract:
#
# 1. every name a composed mixin stores is *declared* -- in `_InitMixin.__init__`, or as
#    a class-level attribute on a composed mixin (the owner), or on `FunctionTranslator`
#    itself (a constant);
# 2. a method name is spelled in exactly one composed mixin (MRO picks one silently; a
#    second copy is either dead, as the deleted `_loop_parameter_names` copy in
#    `host_regions.py` was, or a shadowing hazard for the next edit).
#
# The scan is mechanical on purpose: a new lazy attribute that skips its class-level
# declaration fails here, with the file and the name.
from __future__ import annotations

import ast
import pathlib

from pygpgpu.kernel import translator

TRANSLATOR_DIR = pathlib.Path(translator.__file__).parent

#: The non-mixin classes that legitimately store instance state: the static
#: recursion scan builds its own plan object (never composed into the
#: translator), `printf_format.ParsedFormat` is a value type -- it parses one
#: format string and holds the result, storing no translator state -- and
#: `rt_prim_code.PrimCallbackInfo` is the same kind of value type for one
#: compiled custom-primitive callback.
OWN_CLASSES = {"_Plan", "ParsedFormat", "PrimCallbackInfo"}


def _composed_mixins() -> set:
    """Every mixin composed into FunctionTranslator, directly or through another
    mixin's bases (e.g. `_AssignMixin(_StoreWrapMixin, _OuterStoreMixin, ...)`)."""
    bases = {b.id for b in ()}
    for node in ast.walk(ast.parse((TRANSLATOR_DIR / "__init__.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.ClassDef) and node.name == "FunctionTranslator":
            bases = {b.id for b in node.bases if isinstance(b, ast.Name)}
    class_bases: dict = {}
    for path in sorted(TRANSLATOR_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                class_bases[node.name] = [b.id for b in node.bases if isinstance(b, ast.Name)]
    composed: set = set()
    work: list = list(bases)
    while work:
        name = work.pop()
        if name in composed or name not in class_bases:
            continue
        composed.add(name)
        work.extend(class_bases[name])
    return composed


def _stores_and_defs() -> "tuple[dict, dict]":
    """(name -> writer files) for every `self.X = ...` store, and (name -> classes)
    for every method/class-level definition, across the translator package."""
    stores: dict = {}
    defs: dict = {}
    for path in sorted(TRANSLATOR_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # Map each node to its enclosing class, for the mixin check.
        parents: dict = {}
        stack: list = [(tree, None)]
        while stack:
            node, cls = stack.pop()
            parents[id(node)] = cls
            new_cls = cls
            if isinstance(node, ast.ClassDef):
                new_cls = node.name
            for child in ast.iter_child_nodes(node):
                stack.append((child, new_cls))

        def enclosing(node: ast.AST) -> "str | None":
            current = parents[id(node)]
            while current is not None and not isinstance(current, str):
                pass  # parents maps nodes, rebuilt below for classes only
            return None

        # Simpler: a second pass recording (node id -> class name).
        classes: dict = {}
        def visit(node: ast.AST, cls: "str | None") -> None:
            classes[id(node)] = cls
            new_cls = cls
            if isinstance(node, ast.ClassDef):
                new_cls = node.name
            for child in ast.iter_child_nodes(node):
                visit(child, new_cls)
        visit(tree, None)

        def owner_of(node: ast.AST) -> "str | None":
            current = classes[id(node)]
            return current

        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == "self" and isinstance(node.ctx, ast.Store)):
                cls = owner_of(node)
                if cls in OWN_CLASSES:
                    continue
                stores.setdefault(node.attr, set()).add(path.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cls = owner_of(node)
                if cls is not None:
                    defs.setdefault(node.name, set()).add(cls)
    return stores, defs


def _class_level_names() -> set:
    """Names a composed mixin or FunctionTranslator declares at class level."""
    bases = _composed_mixins() | {"FunctionTranslator"}
    names: set = set()
    for path in sorted(TRANSLATOR_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or node.name not in bases:
                continue
            for item in node.body:
                if isinstance(item, ast.Assign):
                    for target in item.targets:
                        if isinstance(target, ast.Name):
                            names.add(target.id)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    names.add(item.target.id)
    return names


def _init_declared_names() -> set:
    """Names `_InitMixin.__init__` stores on self (the constructor's declarations)."""
    tree = ast.parse((TRANSLATOR_DIR / "init.py").read_text(encoding="utf-8"))
    names: set = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == "self" and isinstance(node.ctx, ast.Store)):
            names.add(node.attr)
    return names


def test_every_stored_name_is_declared_somewhere() -> None:
    """A name a composed mixin writes must be declared: in `__init__`, at class
    level, or as a method (a property's fset runs through the same store). The scan
    covers module-level self-taking functions too (`bind_receiver_parameters`)."""
    stores, defs = _stores_and_defs()
    declared = _class_level_names() | _init_declared_names() | set(defs)
    undeclared = sorted(name for name in stores if name not in declared)
    assert undeclared == [], (
        f"translator mixins store undeclared state: {undeclared} -- declare each "
        f"as a class-level attribute on the mixin that owns it (see "
        f"_MagicLoopMixin._loop_params_cache for the shape)")


def test_method_names_are_spelled_in_one_composed_mixin() -> None:
    """A method defined in two composed mixins is resolved by MRO, silently: the
    second copy is dead at best and a shadowing hazard at worst."""
    _, defs = _stores_and_defs()
    bases = _composed_mixins()
    duplicated = {
        name: sorted(classes)
        for name, classes in sorted(defs.items())
        if len(classes & bases) > 1
    }
    assert duplicated == {}, (
        f"method names defined in more than one composed mixin: {duplicated} -- "
        f"keep one definition and reach it through self (MRO resolves the call)")


def test_the_documented_lazy_defaults_exist() -> None:
    """The lazy attributes the plan doc records, spot-checked on their owners."""
    class_names = _class_level_names()
    for name in ("_function_reads", "phase_gaps",
                 "_nested_extent_cache", "_reassigned_names",
                 "_swizzle_store_temps", "_token_counter", "_class_constant_receiver",
                 "has_barrier", "has_atomic64", "uses_random",
                 "random_sources", "random_needs_double"):
        assert name in class_names, (
            f"{name} lost its class-level declaration -- the mixin-contract scan "
            f"will re-derive the set, but the spot-check pins the documented ones")
