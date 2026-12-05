"""The explicit-conversion half of the print emitter: one value under one printf conversion.

An explicit conversion reaches a leaf from two spellings -- an f-string's numeric format
spec (`f"{x:.2f}"`, mapped by `print_fstring.py`) and a `%`-format string (`"%.2f" % x`,
parsed by `print_percent.py`) -- and both hand over the same thing: a printf conversion
whose LENGTH is not spelled, plus the value's own device type. The type is what decides the
length here, because a conversion and its argument must agree on a width or the device
printf reads the wrong bytes:

* an integer printed as an integer is cast to its own width and given that width's
  conversion (`%lld` on CUDA, `%ld` on OpenCL C) -- the old spelling was `%d` with a
  `long long` argument on every backend, which is undefined, and on OpenCL misaligned every
  argument after it (the real that followed printed `0.00`);
* python prints a NEGATIVE value under `%x`/`%X`/`%o` as a sign and the magnitude
  (`"%x" % -255` is `-ff`), which no printf conversion does, so a signed value splits the
  line into two leaves (K-35);
* a non-finite real is python's own text (`inf`, `-inf`, `nan`, padded as the flags ask),
  and the spelling is a property of the RUNTIME: AMD's OpenCL prints `infinity` under `%f`
  and `-nan(ind)` under `%g`. The three values are fixed text, so they are leaves too --
  the same layout the plain real argument uses.
"""
from __future__ import annotations

from typing import List, Tuple

from .builtins import (
    PRINT_INT_CASTS,
    PRINT_REAL_BIG,
)
from .predicates import (
    is_float,
)
from .type_map import UNSIGNED_INTEGER_TYPES


class _PrintConversionMixin:
    """Expands an explicit conversion into leaves; composed into `_PrintEmitMixin`."""

    def _expand_print_conversion(self, code:str, conversion:str, value_type:str,
                                 nonneg:bool, leaves:List[Tuple[str, List[str]]],
                                 selectors:List[Tuple[str, int]])->None:
        """Fold one explicit conversion into the leaves, recording the selector it needs.

        The conversion is `%[flags][width][.precision]letter` with no length: the length is
        derived from the value's type, below. A finite real and every integer is one leaf;
        a signed value under `%x`/`%X`/`%o` is two (sign or none) -- unless the value is
        known to be non-negative, which a non-negative literal is -- and a real under
        `%e`/`%f`/`%g` is four (nan, inf, -inf, finite).
        """
        letter:str = conversion[-1]
        if letter in "eEfFgG" and is_float(value_type):
            self._expand_real_conversion(code, conversion, leaves, selectors)
            return
        text:str
        argument:str
        text, argument = self._integer_conversion(code, conversion, value_type)
        if (letter not in "oxX" or nonneg or value_type in UNSIGNED_INTEGER_TYPES
                or value_type == "bool"):
            leaves[:] = [(fmt + text, args + [argument]) for fmt, args in leaves]
            return
        # python's `%x` of a negative value is a sign and the magnitude. The magnitude is
        # computed without overflow at the most negative value: step toward zero by one
        # (`v + 1` cannot overflow), negate, cast to the unsigned width, and step back.
        cast:str = PRINT_INT_CASTS[self.printf_backend][self._magnitude_key(value_type)]
        magnitude:str = f"({cast})(-(({code}) + 1)) + 1"
        expanded:List[Tuple[str, List[str]]] = []
        for fmt, args in leaves:
            expanded.append((fmt + text, list(args) + [argument]))
            expanded.append((fmt + "-" + text, list(args) + [magnitude]))
        leaves[:] = expanded
        selectors.append((f"(({code}) < 0 ? 1 : 0)", 2))

    def _integer_conversion(self, code:str, conversion:str,
                            value_type:str)->Tuple[str, str]:
        """The device conversion and the C argument for a value printed as a number.

        An integer printed as a real is widened to `double`, which is what the `%f` family
        reads. The decimal family prints a real TRUNCATED toward zero, which is python's own
        rule for `%d` (`"%d" % -1.5` is `-1`), so that case takes the 64-bit integer
        conversion. Everything else follows the value's own width through the two tables the
        plain integer argument already uses.
        """
        spec:str = conversion[1:-1]
        letter:str = conversion[-1]
        if letter in "eEfFgG":
            return conversion, f"((double)({code}))"
        if letter == "d":
            # python ignores `#` for `%d`; C leaves `%#d` undefined, so it is dropped.
            spec = spec.replace("#", "")
            if is_float(value_type):
                return (f"%{spec}{self._int_format('long')}",
                        self._int_argument(code, "long"))
            return f"%{spec}{self._int_format(value_type)}", self._int_argument(code, value_type)
        # The magnitude family: printf reads an unsigned integer, so the argument is cast to
        # the unsigned width of the value's own (`lu`/`llu` in the format table name it).
        key:str = self._magnitude_key(value_type)
        return (f"%{spec}{self._int_format(key)[:-1]}{letter}", self._int_argument(code, key))

    def _magnitude_key(self, value_type:str)->str:
        """The format-table entry whose width is the value's: `uint` up to 32 bits, else `ulong`."""
        return "ulong" if value_type in ("long", "ulong") else "uint"

    def _expand_real_conversion(self, code:str, conversion:str,
                                leaves:List[Tuple[str, List[str]]],
                                selectors:List[Tuple[str, int]])->None:
        """A real under `%e`/`%f`/`%g`: three fixed-text leaves and the conversion itself.

        The special values are rendered HERE, with python's own `%` operator, so the padding
        and the sign flags land exactly where python puts them (`"%010f" % inf` is
        `0000000inf`) and no runtime spelling can differ. A non-finite value is recognized
        without `isfinite`, the same way the plain real argument does it: by the value
        failing the comparison against the largest finite double.
        """
        number:str = self._next_temp()
        big:str = PRINT_REAL_BIG[False]
        self._emit(f"double _pc{number} = (double)({code});")
        selector:str = (f"((_pc{number} != _pc{number}) ? 0 : "
                        f"((_pc{number} <= {big} && _pc{number} >= -{big}) ? 3 : "
                        f"(_pc{number} < 0.0 ? 2 : 1)))")
        expanded:List[Tuple[str, List[str]]] = []
        for fmt, args in leaves:
            for special in (float("nan"), float("inf"), float("-inf")):
                expanded.append((fmt + self._c_string_text(conversion % special), list(args)))
            expanded.append((fmt + conversion, list(args) + [f"((double)({code}))"]))
        leaves[:] = expanded
        selectors.append((selector, 4))
