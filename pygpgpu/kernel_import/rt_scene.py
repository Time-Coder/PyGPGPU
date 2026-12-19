# The rt.Scene half of a handwritten module: which declarations take a scene,
# how a call's scene argument is expanded into the flattened device parameters
# the source declares, and how the stub spells the readable `scene: Scene`.
#
# A handwritten source has no Python AST, so nothing here reuses the translator's
# flattening: the scene is flattened on the HOST (through the same
# `flatten_scene_arguments` a @kernel launch runs) and the source's own declaration
# names the parameters it binds -- `rt/handwritten.py` holds the convention.
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ..rt import handwritten
from ..rt.handwritten import helper_name


def scenes_for(backend: str, signature: "Tuple[Tuple[str, str], ...]"
               ) -> List[handwritten.SceneDeclaration]:
    """The scene parameters a backend's declaration names (empty for an ordinary source)."""
    return handwritten.declared_scenes(signature, backend)


def scene_indexes(backend: str, signature: "Tuple[Tuple[str, str], ...]",
                  ) -> List[Tuple[int, handwritten.SceneDeclaration]]:
    """``(position, declaration)`` per scene argument of one declaration, in order."""
    positions: Dict[str, int] = {name: index
                                 for index, (name, _type) in enumerate(signature)}
    found: List[Tuple[int, handwritten.SceneDeclaration]] = []
    for declaration in scenes_for(backend, signature):
        found.append((positions[declaration.vertices[0]], declaration))
    found.sort(key=lambda pair: pair[0])
    return found


def device_slots(declaration: handwritten.SceneDeclaration) -> List[str]:
    """Every declared parameter name one scene's expansion fills, in order."""
    names: List[str] = [declaration.vertices[0], declaration.indices[0],
                        declaration.instances[0], declaration.count[0]]
    if declaration.handle is not None:
        names.append(declaration.handle[0])
    return names


def readable_signature(backend: str, signature: "Tuple[Tuple[str, str], ...]",
                       ) -> "Tuple[Tuple[str, str], ...]":
    """The declaration with each scene's flattened parameters replaced by ``scene: Scene``.

    This is the signature the stub publishes and the call signature a reader sees: a
    caller passes one ``rt.Scene`` where the source declares the scene's flattened
    parameters (and, for a real ``rt.Scene`` spelling the source wrote directly, that
    one parameter is already readable).
    """
    indexes: List[Tuple[int, handwritten.SceneDeclaration]] = scene_indexes(
        backend, signature)
    if not indexes:
        return signature
    consumed: set = set()
    for position, declaration in indexes:
        for slot in device_slots(declaration):
            consumed.add(slot)
        consumed.discard(signature[position][0])
    readable: List[Tuple[str, str]] = []
    scene_positions: Dict[int, handwritten.SceneDeclaration] = {
        position: declaration for position, declaration in indexes}
    for position, (name, type_str) in enumerate(signature):
        if position in scene_positions:
            readable.append((scene_positions[position].name, "rt.Scene"))
        elif name in consumed:
            continue
        else:
            readable.append((name, type_str))
    return tuple(readable)


def expand_arguments(backend: str, signature: "Tuple[Tuple[str, str], ...]",
                     bound: List[object], device: object,
                     type_map: Optional[Dict[str, str]] = None
                     ) -> Tuple[List[object], List[object]]:
    """``(device arguments, pending scene states)`` for one call's bound arguments.

    Every bound ``rt.Scene`` at a scene slot is expanded into the flattened values the
    source's declared parameters read, in the declaration's own order; every other
    value passes through untouched. A scene at a slot that declares no scene (a plain
    pointer parameter) is left for the backend's own dtype refusal to name.
    """
    indexes: List[Tuple[int, handwritten.SceneDeclaration]] = scene_indexes(
        backend, signature)
    if not indexes:
        return bound, []
    expanded: List[object] = []
    pending: List[object] = []
    position_to_scene: Dict[int, handwritten.SceneDeclaration] = {
        position: declaration for position, declaration in indexes}
    index: int = 0
    while index < len(bound):
        declaration: Optional[handwritten.SceneDeclaration] = position_to_scene.get(index)
        value: object = bound[index]
        if declaration is None or not _is_scene(value):
            expanded.append(value)
            index += 1
            continue
        slot_count: int = len(device_slots(declaration))
        values, states = handwritten.expand_scene_arguments(
            backend, declaration, value, device, type_map)
        expanded.extend(values)
        pending.extend(states)
        index += slot_count
    return expanded, pending


def _is_scene(value: object) -> bool:
    from ..rt.scene import Scene

    return isinstance(value, Scene)


def is_scene(value: object) -> bool:
    """Whether a call argument is an ``rt.Scene`` (the object the expansion consumes)."""
    return _is_scene(value)


def refuse_underivable(backend: str, kernel_name: str,
                       names: "List[str]") -> None:
    """Refuse a declaration whose scene parameters the convention cannot derive.

    ``rt/handwritten.py`` derives a scene's boundary from the names its flattened
    parameters carry (``_rt_vertices_<scene>`` and friends). A source that names
    only part of the set, or a handle the backend does not bind, is refused at
    import with the exact names it is missing -- a partial scene would otherwise
    pass as an ordinary kernel and reach the launch as a plain pointer mismatch.
    """
    for name in names:
        if not name.startswith("_rt_vertices_"):
            continue
        scene = name[len("_rt_vertices_"):]
        required = [f"_rt_indices_{scene}", f"_rt_instances_{scene}",
                    f"_rt_count_{scene}"]
        if backend in ("hip", "metal"):
            required.append(f"_rt_handle_{scene}")
        missing = [item for item in required if item not in names]
        if missing:
            raise SyntaxError(
                f"kernel_import: {kernel_name} in the {backend} source names "
                f"scene '{scene}' through '{name}' but declares not "
                f"{', '.join(repr(item) for item in missing)}: a handwritten "
                f"tracing kernel declares every flattened parameter of its "
                f"scene (vertices, indices, instances, count"
                f"{', handle' if backend in ('hip', 'metal') else ''}) with "
                f"the names flatten_scene_arguments produces")


def scene_slot_of(backend: str, signature: "Tuple[Tuple[str, str], ...]",
                  position: int) -> bool:
    """Whether the declared parameter at ``position`` is a flattened scene slot.

    A slot is every parameter of a scene declaration except the first (its vertex
    array), which is the one the caller's ``rt.Scene`` argument binds against.
    """
    for scene_position, declaration in scene_indexes(backend, signature):
        slots: List[str] = device_slots(declaration)
        if signature[position][0] in slots and position != scene_position:
            return True
    return False


__all__ = ["device_slots", "expand_arguments", "helper_name", "is_scene",
           "readable_signature", "refuse_underivable", "scene_indexes",
           "scene_slot_of", "scenes_for"]
