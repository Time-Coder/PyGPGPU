# The body-created buffers a @graph plan owns: `tmp = np.zeros(4, ...)`.
#
# A creation is a plan fact, frozen the way a work-size bracket is: the shape
# is a build-time literal (or arithmetic over them) and the dtype a numpy
# spelling, so the executor allocates ONE graph-lifetime buffer for it and
# the oracle a fresh numpy array per call. The name then feeds kernel calls
# like a graph parameter -- a data flow between nodes the caller never sees,
# which the audit treats exactly like a parameter's array -- and the
# boundary is the refusals: it cannot shadow a parameter or a token, it
# cannot travel through a `return`, and a creation whose shape carries a
# runtime term is refused (the size would vary per call).
from __future__ import annotations

import ast
from typing import Dict, List, Optional, Tuple

import numpy as np

from .literals import LiteralFolder, _UNRESOLVED
from .plan import CreatedBuffer


# The creations a body may spell, and the dtypes it may name for them: the
# buffer's size and element type are facts of the plan, so both spellings
# are closed tables.
CREATION_FUNCTIONS: Tuple[str, ...] = ("zeros", "ones", "empty", "full")
DTYPE_NAMES: Tuple[str, ...] = ("float32", "float64", "int8", "int16", "int32",
                                "int64", "uint8", "uint16", "uint32", "uint64",
                                "complex64", "complex128")


def is_creation_call(value: ast.expr) -> bool:
    """Whether an assignment's value is `np.zeros/ones/empty/full(...)`. """
    return (isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and isinstance(value.func.value, ast.Name)
            and value.func.value.id == "np"
            and value.func.attr in CREATION_FUNCTIONS)  # ty: ignore[unresolved-attribute]


class CreationRecorder:
    """The creation walk one body walk uses.

    The class carries the walk's own scope facts: the folder (a shape term
    must be build-time), the graph's parameter names (a creation must not
    shadow one), the launch tokens already bound, and the refusal
    positioner. The recorded buffers land in `created`, in creation order,
    which is the plan's `created` list and the python path's fresh-array
    order.
    """

    def __init__(self, folder: LiteralFolder, param_indexes: Dict[str, int],
                 token_names: Dict[str, List[int]], refuse_at) -> None:
        self._folder: LiteralFolder = folder
        self._param_indexes: Dict[str, int] = param_indexes
        self._token_names: Dict[str, List[int]] = token_names
        self._refuse = refuse_at
        # The walk's LIVE record: name -> the plan's CreatedBuffer, plus
        # `np.full`'s fill values. A creation recorded before a call is
        # visible to that call's binding (python's own order); one recorded
        # after it is not, which is exactly python's rule.
        self.created: "Dict[str, object]" = {}
        self.fill_values: Dict[str, object] = {}

    def walk_creation(self, statement: ast.Assign) -> None:
        """Record one literal-shaped creation, or refuse with the reason."""
        target: ast.expr = statement.targets[0]
        if not isinstance(target, ast.Name):
            self._refuse(statement,
                         "an array creation binds one plain name: "
                         "`tmp = np.zeros(4, dtype=np.float32)`")
            return
        name: str = target.id
        if name in self._param_indexes:
            self._refuse(statement,
                         f"an array creation must not shadow the graph parameter "
                         f"'{name}': the caller's value and the body's buffer are "
                         f"different storage")
        if name in self._token_names:
            self._refuse(statement,
                         f"'{name}' is a launch token: a token carries a launch's "
                         f"completion, not a buffer")
        if name in self.created:
            self._refuse(statement,
                         f"'{name}' is created twice: a body creation binds one name "
                         f"once (a second shape would make the plan ambiguous)")
        creation: ast.Call = statement.value  # ty: ignore[invalid-assignment]
        if not is_creation_call(creation):
            self._refuse(statement,
                         "an array creation is `np.zeros`/`np.ones`/`np.empty`/"
                         "`np.full` over a literal shape: the buffer's size is a "
                         "fact of the plan, frozen at build")
        function_name: str = creation.func.attr  # ty: ignore[unresolved-attribute]
        fill_value: object = 0
        dtype_argument: Optional[ast.expr] = None
        positional_dtype: bool = False
        keyword_dtype_seen: bool = False
        if function_name == "full":
            if len(creation.args) < 2:
                self._refuse(statement, "np.full takes a fill value")
            fill_literal: object = self._folder.literal_object(creation.args[1])
            if fill_literal is _UNRESOLVED \
                    or not isinstance(fill_literal, (int, float, bool)):
                self._refuse(statement,
                             "np.full's fill value must be a build-time number: "
                             "the buffer's contents are the plan's own")
            fill_value = fill_literal
            shape_arguments: List[ast.expr] = [creation.args[0]]
            # numpy's own signature: np.full(shape, fill_value, dtype=None)
            # -- the third positional is the dtype slot, the same reading
            # the zeros branch gives its second.
            if len(creation.args) == 3:
                dtype_argument = creation.args[2]
                positional_dtype = True
            elif len(creation.args) > 3:
                self._refuse(statement,
                             "np.full takes at most a shape, a fill value and "
                             "a dtype: more positional arguments have no "
                             "reading numpy would give")
        else:
            # numpy's own reading of `np.zeros(shape, dtype)`: the FIRST
            # positional is the shape, and a second positional is the DTYPE
            # slot -- `np.zeros(2, 2)` asks numpy for a dtype it cannot
            # interpret (the TypeError the plan used to answer with a (2, 2)
            # buffer, the G-13 split), and `np.zeros(4, np.float32)` is the
            # positional-dtype spelling numpy itself accepts. A third
            # positional has no slot numpy would read as a shape.
            if len(creation.args) > 2:
                self._refuse(statement,
                             f"np.{function_name} takes at most a shape and a "
                             f"dtype: {len(creation.args)} positional arguments "
                             f"have no reading numpy would give")
            shape_arguments: List[ast.expr] = [creation.args[0]]
            if len(creation.args) == 2:
                dtype_argument = creation.args[1]
                positional_dtype = True
        for keyword in creation.keywords:
            if keyword.arg == "dtype":
                dtype_argument = keyword.value
                keyword_dtype_seen = True
            elif keyword.arg == "order":
                self._refuse(statement,
                             "an array creation takes no `order=`: the graph's "
                             "buffers are C-contiguous device memory")
            else:
                self._refuse(statement,
                             f"an array creation takes no '{keyword.arg}=': the "
                             f"plan carries the shape and the dtype, nothing "
                             f"else")
        if positional_dtype and keyword_dtype_seen:
            # The dtype slot took the positional argument, and a `dtype=`
            # keyword arrived besides it: one slot, two spells (numpy
            # answers the same confusion with its own TypeError).
            self._refuse(statement,
                         "the dtype is spelled twice: a positional argument "
                         "and `dtype=`")
        shape: List[int] = []
        for argument in shape_arguments:
            extent: Optional[int] = self._literal_int(argument)
            if extent is None:
                self._refuse(argument,
                             "an array creation's shape must be build-time ints: a "
                             "size that varies per call changes what the plan "
                             "allocates (pass the array as a graph parameter)")
                return
            shape.append(extent)
        dtype: Optional[np.dtype] = self._creation_dtype(dtype_argument,
                                                         function_name)
        if dtype is None:
            self._refuse(statement,
                         "an array creation's dtype must be a numpy spelling "
                         "(`np.float32`): the buffer's element type is a fact of "
                         "the plan")
            return
        self.created[name] = CreatedBuffer(name, tuple(shape), dtype)
        self.fill_values[name] = fill_value

    def _literal_int(self, node: ast.expr) -> Optional[int]:
        """One build-time int (`4`, `2 * 3`), or None."""
        literal: object = self._folder.literal_object(node)
        if literal is _UNRESOLVED:
            return None
        if isinstance(literal, int) and not isinstance(literal, bool):
            return literal
        return None

    def _creation_dtype(self, node: Optional[ast.expr],
                        function_name: str) -> Optional[np.dtype]:
        """The numpy dtype a creation's `dtype=` spells (`np.float32`), or None."""
        if node is None:
            # numpy's own default: float64 for zeros/ones/empty, None for full
            # (which is then refused -- a fill value needs an explicit dtype).
            if function_name == "full":
                return None
            return np.dtype(np.float64)
        if isinstance(node, ast.Attribute) and node.attr in DTYPE_NAMES:
            try:
                return np.dtype(getattr(np, node.attr))
            except (TypeError, ValueError):
                return None
        return None
