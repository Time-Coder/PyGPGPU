# The width-safe shift: a count at or past the operand's width.
#
# C leaves a shift by >= the width UNDEFINED, so each compiler answers something else: with
# an int32 pair, `1 << 32` is 0 on CUDA and on python/numpy, 1 on hip and on both OpenCL
# runtimes, and `8 >> 32` is 0 versus 8. Nothing reports it, and the count arrives as DATA,
# which is exactly the shape a hash, an RNG or a bit-packer uses -- so the same kernel
# answers different numbers per device (K-19).
#
# The rule this package defines instead is numpy's own, because numpy is what the python
# backend runs for the same expression and the oracle is python's:
#
#   * a count INSIDE [0, width) is the ordinary C operator, unchanged;
#   * a count >= the width, or a negative one, answers 0 for `<<`, and the sign fill for
#     `>>` (0 for a non-negative operand, -1 for a negative one).
#
# The width is the PROMOTED width, not either operand's own: `np.int32(1) << np.int64(32)`
# is 4294967296 (an int64 shift by 32, inside its width), and `np.int8(1) << np.int32(8)`
# is 256 (promoted to int32, so 8 is inside it). Reading the count's own width instead
# would answer 0 for the first and refuse the second.
#
# Emitted as a device function, like python's floored `//` and `%` (see `floor.py`): the
# same step appears in the binary operator and in the augmented assignment, and a function
# keeps the generated source readable. The qualifier is per backend for the same reason --
# the definition is emitted into every source that uses it, and a file holding several
# kernels would otherwise carry several copies of a non-inline function, which C++ rejects.
from __future__ import annotations
from typing import Dict


from .floor import c_identifier_suffix

# The qualifier each backend's device function needs. `inline` is not decoration: a file
# holding several kernels would otherwise carry several copies of the same function, which
# CUDA and HIP (C++) reject as a redefinition. `__device__` is CUDA/HIP's own requirement
# -- a plain `static inline` function there would be a *host* function.
SHIFT_QUALIFIERS:Dict[str, str] = {
    "opencl": "static inline",
    "cuda": "__device__ static inline",
    "hip": "__device__ static inline",
    "metal": "static inline",
    "fpga": "static inline",
}


# The definition of each, as the C the generated source carries. `%(t)s` is the C type name
# (`int`, `long`, `uint`, ...), `%(n)s` its identifier-safe suffix and `%(w)d` the width in
# bits. The `%(`/`%%` spellings matter: this text goes through `%`-formatting.
#
# The signed right shift needs the sign fill -- C's own `>>` on a negative value at the
# width is undefined, which is the whole point -- so it is answered by a comparison rather
# than by a shift. An unsigned width has no sign to fill and its count can never be
# negative, so its right shift is a plain zero and the unsigned left shift is the same
# function as the signed one: only the right shift differs by signedness, which is why
# there are three bodies rather than four.
PYTHON_SHIFT_SOURCES:Dict[str, str] = {
    "shift_left": """\
%(q)s %(t)s __pygpgpu_shift_left_%(n)s(%(t)s a, %(t)s k)
{
    // C leaves a shift by >= the width (or by a negative count) undefined; numpy answers 0
    // for `<<`, and this is what every backend must answer.
    if (k < 0 || k >= %(w)d)
    {
        return 0;
    }
    return a << k;
}""",
    "shift_right_signed": """\
%(q)s %(t)s __pygpgpu_shift_right_signed_%(n)s(%(t)s a, %(t)s k)
{
    // The sign fill: an arithmetic shift past the width leaves only the sign bit, which is
    // 0 for a non-negative operand and -1 for a negative one. Written as a comparison
    // because the shift itself is undefined there.
    if (k < 0 || k >= %(w)d)
    {
        return (a < 0) ? -1 : 0;
    }
    return a >> k;
}""",
    "shift_right_unsigned": """\
%(q)s %(t)s __pygpgpu_shift_right_unsigned_%(n)s(%(t)s a, %(t)s k)
{
    // An unsigned operand has no sign to fill, and an unsigned count is never negative, so
    // the out-of-range answer is a plain zero.
    if (k >= %(w)d)
    {
        return 0;
    }
    return a >> k;
}""",
}


def python_shift_name(operation:str, ctype:str)->str:
    """The normalized helper name for one shift and one C width.

    The name is per (operation, width), and the right shift's two bodies are two operations:
    a file holding both a signed and an unsigned pair would otherwise define one name twice.
    """
    return f"__pygpgpu_{operation}_{c_identifier_suffix(ctype)}"


def python_shift_source(operation:str, ctype:str, backend:str, width:int)->str:
    """The device function giving one shift its defined answer for one width.

    `operation` is `"shift_left"` or `"shift_right"`; the right shift picks its body by the
    type's signedness. `width` is the promoted width in bits, which the caller knows and
    this module does not guess -- the C type name alone cannot answer it, because `long` is
    32 bits on CUDA/Windows and 64 elsewhere.
    """
    qualifier:str = SHIFT_QUALIFIERS.get(backend, SHIFT_QUALIFIERS["opencl"])
    return PYTHON_SHIFT_SOURCES[operation] % {"q": qualifier, "t": ctype,
                                              "n": c_identifier_suffix(ctype), "w": width}
