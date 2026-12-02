"""The printf format strings the print() emission builds, parsed once for both sides.

A Metal kernel has no printf output the host can drain (`printf` there writes to
a log only a completion-handler block can read), so print() on Metal writes
**records into a device buffer** instead: the leaf id the generated switch
selects, then the leaf's argument values as raw words. The host renders the
text after the launch. Both ends need the same fact -- how many 32-bit words
one argument occupies, and how a conversion decodes -- and both read it off the
leaf's printf format string, so this module is the one parser: the translator
sizes the records with it, and the host renderer decodes with it.

The generated formats are a small closed set (bare integer conversions, the
precision forms of e/f/g, and `l`/`ll` lengths for the 64-bit ones), but the
parser reads the general `[flags][width][.prec][length]conv` shape anyway --
parsing the general form is no harder, and it keeps the module honest about
what a format string *is* rather than about what we currently emit.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

# How many records one launch's output buffer holds. A record is written whole
# by one work item, so the capacity bounds *lines*, and a launch whose work
# items print more than this drops the surplus -- the same bounded-buffer
# behaviour an OpenCL runtime's printf buffer has, reported by the host when it
# drains (the head counter says how many allocations were attempted).
PRINT_BUFFER_RECORDS:int = 4096

# The conversions a value argument can carry. Each names an *encoding kind*
# (`i32`/`u32`/`i64`/`u64`/`f64`) -- how the device writes the value's words
# and how the host decodes them -- plus the spelling python's `%` operator
# takes. A 32-bit integer is one word; a 64-bit integer (MSL's `long` is
# 64-bit, and an explicit `ll` length says so) and a double are two. Anything
# else never appears: text lives in the format string, and a bool or a vector
# is expanded into text leaves and per-component conversions before a leaf
# exists.
_CONVERSION_CHARS:str = "diouxXfFeEgGaA"

_CONVERSION_KINDS:Dict[str, str] = {
    "d": "i32", "i": "i32", "o": "u32", "u": "u32", "x": "u32", "X": "u32",
    "f": "f64", "F": "f64", "e": "f64", "E": "f64", "g": "f64", "G": "f64",
    "a": "f64", "A": "f64",
}

_WORD_COUNTS:Dict[str, int] = {
    "i32": 1, "u32": 1, "i64": 2, "u64": 2, "f64": 2,
}

# The spelling python's `%` operator takes for each conversion. Integer kinds
# all become `%d` (the value is decoded to python's own int already, so the
# signedness lives in the decode, and `u`/`x`/`o` re-spell their digits
# because python has no `%u`); the float family keeps its conversion, with the
# uppercase forms mapped onto python's lowercase ones. A length modifier is
# dropped entirely -- python ints are arbitrary precision, so the decode's
# width is what the length said.
_PYTHON_SPELLINGS:Dict[str, str] = {
    "i32": "d", "u32": "d", "i64": "d", "u64": "d",
}

_FLOAT_SPELLINGS:Dict[str, str] = {
    "f": "f", "F": "f", "e": "e", "E": "e", "g": "g", "G": "g",
    "a": "a", "A": "a",
}


class ParsedFormat:
    """One leaf's format string, split into text runs and value conversions.

    `python_format` is the string python's `%` operator takes, with a value in
    the same position each conversion was; `conversions` triples each value's
    **encoding kind** (`i32`/`u32`/`i64`/`u64`/`f64`), that value's python
    conversion, and the number of 32-bit words its device encoding occupies --
    in argument order.
    """

    fmt:str = ""
    python_format:str = ""
    conversions:List[Tuple[str, str, int]]

    def __init__(self, fmt:str)->None:
        self.fmt = fmt
        self._parse()

    @property
    def word_count(self)->int:
        """The 32-bit words one record's argument block occupies."""
        return sum(words for _kind, _spelling, words in self.conversions)

    def _parse(self)->None:
        # `_parse` builds every field: `python_format` accumulates the text
        # runs, `conversions` records each value's kind, spelling and word
        # width. Declared at class level above.
        self.python_format = ""
        self.conversions = []
        fmt:str = self.fmt
        index:int = 0
        while index < len(fmt):
            char:str = fmt[index]
            if char != "%":
                self.python_format += char
                index += 1
                continue
            index += 1
            if index >= len(fmt):
                self.python_format += "%"
                break
            if fmt[index] == "%":
                self.python_format += "%%"
                index += 1
                continue
            # flags, width, precision: consumed and re-spelled, because python's
            # % takes the same shapes for the forms the emission builds.
            spec_start:int = index
            while index < len(fmt) and fmt[index] in "-+ 0#":
                index += 1
            while index < len(fmt) and fmt[index].isdigit():
                index += 1
            if index < len(fmt) and fmt[index] == ".":
                index += 1
                while index < len(fmt) and fmt[index].isdigit():
                    index += 1
            length_start:int = index
            length:str = ""
            while index < len(fmt) and fmt[index] in "lhzjzt":
                length += fmt[index]
                index += 1
            if index >= len(fmt) or fmt[index] not in _CONVERSION_CHARS:
                # A malformed conversion: the text stands as written, and no
                # value is claimed for it (the device writes none for it).
                self.python_format += fmt[spec_start - 1:]
                continue
            conv:str = fmt[index]
            index += 1
            kind:str = _CONVERSION_KINDS[conv]
            if length in ("l", "ll") and conv in "diuoxX":
                # MSL's `long` is 64-bit, and `ll` names 64-bit everywhere: the
                # value travels as two words and decodes as a 64-bit integer.
                kind = "i64" if conv in "di" else "u64"
            # The length modifier is dropped: python's % takes no `l`/`ll`, and
            # the decoded value's width carries what the length said. `F`/`E`/
            # `G` map onto python's lowercase forms.
            spelling:str = _FLOAT_SPELLINGS.get(conv, "g") if kind == "f64" \
                else "d"
            self.python_format += "%" + fmt[spec_start:length_start] + spelling
            self.conversions.append((kind, spelling, _WORD_COUNTS[kind]))


def parse_format(fmt:str)->ParsedFormat:
    """Split one printf format into its python spelling and per-conversion words."""
    return ParsedFormat(fmt)


def word_counts(fmt:str)->List[int]:
    """The 32-bit word widths of one format's arguments, in argument order."""
    return [words for _kind, _spelling, words in parse_format(fmt).conversions]
