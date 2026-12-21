"""Device-call helpers for object arguments that own an ``rt.Scene`` member."""
from __future__ import annotations

import ast
from typing import Dict, List, Tuple

from .notation import Translated
from .predicates import is_ptr


def extra_scene_arguments(caller, node: ast.Call, args: List[Translated],
                          receiver_as_argument: bool
                          ) -> Tuple[List[Translated], Dict[str, str]]:
    """Append a receiver object's scene-member arrays to a device call."""
    mapping: Dict[str, str] = {}
    extras: List[Translated] = []
    if receiver_as_argument and isinstance(node, ast.Call) \
            and isinstance(node.func, ast.Attribute) \
            and isinstance(node.func.value, ast.Name):
        receiver_root = node.func.value.id
        prefix = receiver_root + "."
        for path, alias in caller.object_scene_members.items():
            if path.startswith(prefix):
                mapping["self." + path[len(prefix):]] = alias
                extras.append((alias, ("scene", alias)))
    if extras:
        args = list(args) + extras
    return args, mapping


def propagate_written_arguments(caller, raw_func, node: ast.Call,
                                written_names: object, self_param: str) -> None:
    """Mark caller arguments a callee writes through its structure parameters."""
    if not isinstance(node, ast.Call):
        # A magic method or property call is emitted from an operator node (BinOp,
        # Compare, Name, ...), not an ast.Call: it has no argument list to map back.
        return
    if not isinstance(written_names, (set, frozenset, list, tuple)):
        return
    code = getattr(raw_func, "__code__", None)
    names = list(code.co_varnames[:code.co_argcount]) if code is not None else []
    if self_param and names and names[0] == self_param:
        names = names[1:]
    for index, argument in enumerate(node.args):
        if index >= len(names) or names[index] not in written_names:
            continue
        root = caller._member_store_root(argument)
        if root and isinstance(caller._lookup(root), tuple) \
                and is_ptr(caller._lookup(root)):
            caller.member_writes.add(root)
