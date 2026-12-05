"""The `print("...%d..." % (...))` half of the print emitter: printf's own spelling.

A `%`-format string IS a printf format string, so it expands into exactly the pieces an
f-string's numeric format spec produces: its literal runs are fixed text and each conversion
is one value under an explicit conversion (`print_conversion.py` decides what that
conversion becomes per value type). This was the one print spelling that was refused -- as
`unsupported constant: '...'`, naming the STRING rather than the operation, with nothing
saying an f-string would work (K-35).

python's own rules are the contract, because the interpreter backend runs the same line:

* `%d`, `%i` and `%u` are one decimal family (python 3 spells `%u` exactly like `%d`, sign
  included), and they take a real too -- truncated toward zero, as `int()` would;
* `%x`, `%X` and `%o` need an integer, and a NEGATIVE one prints as a sign and the
  magnitude (`"%x" % -255` is `-ff`), which printf cannot do, so the emitter splits the
  line on the sign;
* `%s` prints the value the way `print(x)` already does, which is python's `str()`;
* a `*` width or precision, and a conversion count that disagrees with the operands, are
  refused with python's own reason (`TypeError` for the count) instead of being reported as
  a mismatch of pieces.
"""
from __future__ import annotations

import ast
import re
from typing import Any, List, Tuple

from .predicates import (
    is_float,
    is_int,
)
from .type_map import UNSIGNED_INTEGER_TYPES


# printf's own conversion, which is what a `%`-format string already spells:
#     %[flags][width][.precision][length]type
# The length modifier is python's own set (`h` and `l`; python refuses `ll` with a
# ValueError) and it is DROPPED here: the value's device type decides its width, and
# `print_conversion.py` spells the length the backend's printf reads.
_PERCENT_CONVERSION = re.compile(
    r"%"
    r"(?P<flags>[-+ #0]*)"
    r"(?P<width>\d+|\*)?"
    r"(?:\.(?P<precision>\d+|\*))?"
    r"(?P<length>h|l)?"
    r"(?P<type>[diouxXeEfFgGcrs%])")

# python's families. `u` sits with the decimal conversions because python 3 prints a
# negative value under `%u` as `-255`, not as the unsigned bit pattern.
_DECIMAL:str = "diu"
_MAGNITUDE:str = "oxX"
_REAL:str = "eEfFgG"


class _PrintPercentFormatMixin:
    """`print("...%d..." % (...))` as print pieces; composed into `_PrintEmitMixin`."""

    def _print_percent_format(self, node:ast.BinOp)->List[Tuple[str, str, Any]]:
        """`"...%d..." % (a, b)` as print pieces: text runs and explicit conversions.

        The operand may be a tuple or a single value, exactly as python reads it. `%%` is a
        literal percent. Each conversion consumes one value, so the count is checked in
        both directions before the pieces are built.
        """
        text:str = node.left.value  # type: ignore[attr-defined]
        arguments:List[ast.expr]
        if isinstance(node.right, ast.Tuple):
            arguments = list(node.right.elts)
        else:
            arguments = [node.right]

        pieces:List[Tuple[str, str, Any]] = []
        position:int = 0
        used:int = 0
        while position < len(text):
            percent:int = text.find("%", position)
            if percent < 0:
                pieces.append(("text", text[position:], None))
                break
            if percent > position:
                pieces.append(("text", text[position:percent], None))
            match:re.Match[str] = _PERCENT_CONVERSION.match(text, percent)
            if match is None:
                self._error(
                    f"'{text[percent:]}' is not a printf conversion: a `%`-format string is "
                    f"spelled %[flags][width][.precision]type, with type one of "
                    f"d/i/u/x/X/o/e/E/f/F/g/G/s/r (a literal `%` is `%%`)", node)
            consumed:str = match.group(0)
            if match.group("type") == "%":
                pieces.append(("text", "%", None))
                position = percent + len(consumed)
                continue
            if "*" in (match.group("width") or "", match.group("precision") or ""):
                self._error(
                    f"the conversion '{consumed}' takes its width or precision from a `*` "
                    f"argument, but the device printf format string is fixed in the generated "
                    f"code: write the width as a literal", node)
            if used >= len(arguments):
                self._error(
                    f"this `%`-format string has more conversions than the {len(arguments)} "
                    f"value(s) given: python raises TypeError for it", node)
            pieces.extend(self._percent_conversion(arguments[used], match, node))
            used += 1
            position = percent + len(consumed)

        if used < len(arguments):
            self._error(
                f"this `%`-format string has {used} conversion(s) but {len(arguments)} "
                f"value(s) were given: python raises TypeError for it (a conversion consumes "
                f"exactly one value; `%%` consumes none)", node)
        return pieces

    def _percent_conversion(self, argument:ast.expr, match:re.Match[str],
                            node:ast.BinOp)->List[Tuple[str, str, Any]]:
        """The pieces for one conversion and the value it consumes.

        What is refused here is refused with python's own reason, so the interpreter backend
        (which runs the line as written) and a device cannot disagree on what is legal: a
        `%x` of a real is a `TypeError`, a `%r` of a numpy scalar prints the class name
        (`np.float32(1.5)`), and the two combinations printf cannot spell -- a width on a
        signed `%x` (python's width counts the `-` sign) and a sign flag on `%x` -- name the
        text python would print.
        """
        letter:str = match.group("type") or ""
        consumed:str = match.group(0)
        flags:str = match.group("flags") or ""
        width:str = match.group("width") or ""
        precision:str = "" if match.group("precision") is None else f".{match.group('precision')}"
        spec:str = flags + width + precision

        if letter in "sr":
            if spec:
                self._error(
                    f"the conversion '{consumed}' pads or signs python's own text for the "
                    f"value, whose length the device cannot know before it is printed: "
                    f"print the value without flags or a width", node)
            if letter == "r":
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    # A literal's repr is fixed text, quotes included.
                    return [("text", repr(argument.value), None)]
                self._error(
                    "the conversion '%r' prints python's repr() of the value, and a numpy "
                    "scalar's repr carries its class name (`repr(np.float32(1.5))` is "
                    "`np.float32(1.5)`), which the device has no spelling for: use `%s` "
                    "for the value's own text", argument)
            # `%s` is str(), which is what print() already renders for the value.
            return self._print_argument(argument)
        if letter == "c":
            self._error(
                f"the conversion '{consumed}' prints a character, and a kernel has no "
                "character type: put the character in the text and print the value with "
                "`%d`", node)

        code, t = self._visit_expression(argument)
        wants_real:bool = letter in _REAL
        # A non-negative literal is known to have no sign, so the sign split a signed `%x`
        # needs cannot fire for it -- and a width on it means what printf means.
        nonneg:bool = (isinstance(argument, ast.Constant) and isinstance(argument.value, int)
                       and argument.value >= 0)
        # python's acceptance: an integer under any family, a real under the decimal family
        # (`"%d" % 1.5` truncates toward zero) and the real family, anything else a
        # TypeError -- a `%x` of a real included, which the message names.
        if not (is_int(t) or (is_float(t) and (letter in _DECIMAL or wants_real))):
            wanted:str = "a real" if wants_real else "an integer"
            self._error(
                f"the conversion '{consumed}' asks for {wanted}, but this value is a {t}: "
                f"python raises TypeError for it", argument)

        if letter in _MAGNITUDE:
            if "+" in flags or " " in flags:
                self._error(
                    f"the conversion '{consumed}' carries a sign flag, and python applies it "
                    f"to `%x`/`%o` too (`'{consumed[:-1] + 'x'}' % 255` is "
                    f"'{(consumed[:-1] + 'x') % 255}'), which printf does not for an "
                    f"unsigned conversion: drop the sign flag", node)
            if width and not nonneg and not (t in UNSIGNED_INTEGER_TYPES or t == "bool"):
                self._error(
                    f"the conversion '{consumed}' pads a negative value to the width "
                    f"INCLUDING its '-' sign (`'{consumed[:-1] + 'x'}' % -255` is "
                    f"'{(consumed[:-1] + 'x') % -255}'), which printf cannot do -- it would "
                    f"pad the digits alone. Print a value known to be non-negative without a "
                    f"width, or format it on the host", node)

        if letter in _DECIMAL:
            letter = "d"
        return [("conversion", code, (f"%{spec}{letter}", t, nonneg))]
