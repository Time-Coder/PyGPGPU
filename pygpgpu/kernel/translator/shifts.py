# `<<` and `>>`: a count at or past the width, and the defined answer this package gives it.
#
# Split from the operator mixin by subject, per the file-size policy's rule: the operator
# module decides which operator a node is, this one decides what a shift's device code is.
from __future__ import annotations
import ast
from typing import Dict

from ..device_builtins import (
    python_shift_name,
    python_shift_source,
)
from .notation import (
    Translated,
)
from .predicates import (
    promote,
)


# The bit width of each translator scalar type name. `long` is 64 bits here because that is
# what the translator's own name means: `_CUDA_TYPE_NAMES` rewrites it to `long long` for
# CUDA C precisely because CUDA's `long` is 32-bit on Windows, so the value the type carries
# is 64 bits on every backend. `bool` travels as a byte (see `_kernel_scalar_type`).
SCALAR_BIT_WIDTH:Dict[str, int] = {
    "bool": 8, "char": 8, "uchar": 8,
    "short": 16, "ushort": 16,
    "int": 32, "uint": 32,
    "long": 64, "ulong": 64,
}

# The translator type names whose values are never negative, so a right shift past the width
# has no sign to fill.
UNSIGNED_SCALAR_TYPES:frozenset = frozenset({"bool", "uchar", "ushort", "uint", "ulong"})


class _ShiftsMixin:

    def _emit_shift(self, name:str, left:str, lt:object, right:str, rt:object,
                    node:ast.AST)->Translated:
        """`left << right` or `left >> right` with this package's defined answer.

        C leaves a shift by >= the width UNDEFINED, so each compiler invents one: an int32
        `1 << 32` is 0 on CUDA and on python/numpy but 1 on hip and on both OpenCL runtimes,
        and `8 >> 32` is 0 versus 8. Nothing reports it and the count arrives as DATA, which
        is the shape a hash, an RNG or a bit-packer uses -- so one kernel answers different
        numbers per device (K-19).

        The answer defined here is numpy's, because numpy is what the python backend runs for
        the same expression and the oracle is python's: a count inside [0, width) is the
        ordinary operator, and a count at or past the width (or a negative one) answers 0 for
        `<<` and the sign fill for `>>`. The width is the PROMOTED one, not either operand's:
        `np.int32(1) << np.int64(32)` is 4294967296 because the pair promotes to 64 bits, and
        `np.int8(1) << np.int32(8)` is 256 because it promotes to 32.

        A helper is emitted rather than an inline conditional, like python's floored `//` and
        `%`: the same step appears in the binary operator and in the augmented assignment, and
        a function keeps the generated source readable while each operand expression appears
        exactly once.
        """
        width_t:object = promote(lt, rt)
        width:int = SCALAR_BIT_WIDTH.get(width_t if isinstance(width_t, str) else "int", 32)
        device_ctype:str = self._device_type(width_t if isinstance(width_t, str) else "int")
        unsigned:bool = (width_t in UNSIGNED_SCALAR_TYPES)
        if name == "LShift":
            operation:str = "shift_left"
        else:
            # An unsigned operand has no sign to fill, so its right shift is a plain zero.
            operation = "shift_right_unsigned" if unsigned else "shift_right_signed"
        # The helper's name is per (operation, width): the right shift's two bodies would
        # otherwise collide on one name in a file holding both a signed and an unsigned pair.
        helper:str = python_shift_name(operation, device_ctype)
        source:str = python_shift_source(operation, device_ctype, self.backend, width)
        if source not in self.device_helpers:
            self.device_helpers.append(source)
        # The count travels at the promoted width too, so a narrow count's value is widened
        # rather than truncated: `x << np.int8(40)` must be an out-of-range shift, not `x << 8`.
        return f"{helper}(({device_ctype})({left}), ({device_ctype})({right}))", width_t
