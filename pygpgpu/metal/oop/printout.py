"""Rendering print()'s device records after a launch has finished.

A Metal kernel's print() writes **records** into a launch-owned device buffer
(see `translator.print_emit._emit_print_records`): one atomic allocation per
work item from the head counter, then the leaf's global id and the leaf's
argument values as raw 32-bit words. The host reads the buffer back through
the ordinary copy-back machinery (the buffers are launch arguments with
`Readed | Writed` flags, so `_finish_buffer` copies them home) and this module
turns the words back into text:

* the record's leaf id indexes the leaf-format table the translator built --
  the same printf format strings the OpenCL/CUDA paths hand to `printf`;
* the format's conversions (parsed by the shared `printf_format` module both
  sides use) say how many words each value occupies and what type it decodes
  as, so the record needs no type tag of its own;
* the values are substituted through python's own `%` operator, whose `d`/`f`
  /`e`/`g` forms are exactly the shapes the emission builds -- python renders
  the shortest round-trip forms itself, which is why the device side carries
  no formatting code at all.

Records are read in allocation order, which is the order the work items
reached their print() call -- the same interleaving an OpenCL runtime's printf
shows across work items, with the same whole-line guarantee (one record is one
line, written by one work item). A launch whose work items allocated more
records than the buffer holds has dropped the surplus; the head counter says
so, and the drain says that too rather than ending the output silently short.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ...kernel.translator.printf_format import parse_format

# The encoding kinds a record's values decode as, per the shared parser. An
# i32/u32 is one word read at its own width; an i64/u64 is two words (low word
# first, MSL's `unsigned long` splits `>> 32` onto the high one); an f64 is two
# words reinterpreted as the double's bits (`as_type<uint2>` on the device).


def render_records(head:np.ndarray, buf:np.ndarray,
                   leaves:List[str], stride:int)->str:
    """The text one launch's print records carry, in allocation order.

    `head` is the device's allocation counter (its first word is the number of
    records the launch attempted) and `buf` the record words; both arrived home
    through the launch's copy-back. `leaves` is the per-phase format table the
    translator registered, and `stride` the record layout's word count -- the
    same number the device's offset multiply used.
    """
    attempted:int = int(head[0])
    if attempted <= 0:
        return ""
    written:int = min(attempted, len(buf) // max(stride, 1))
    words:np.ndarray = buf.reshape(-1)
    pieces:List[str] = []
    for record in range(written):
        base:int = record * stride
        leaf_id:int = int(words[base])
        if not 0 <= leaf_id < len(leaves):
            # A leaf id the table does not name cannot be rendered; the record
            # is skipped rather than guessed at, and the count mismatch the
            # truncation note below reports is the honest signal.
            continue
        pieces.append(_render_leaf(words[base + 1:], leaves[leaf_id], stride - 1))
    text:str = "".join(pieces)
    if attempted > written:
        text += (
            f"\n[pygpgpu] print output truncated: the launch attempted "
            f"{attempted} record(s) but the buffer holds {written}")
    return text


def _render_leaf(words:np.ndarray, fmt:str, available:int)->str:
    """One record's text: the format's values decoded and substituted."""
    parsed = parse_format(fmt)
    values:List[object] = []
    cursor:int = 0
    for kind, _spelling, width in parsed.conversions:
        if cursor + width > available:
            # A record the device never finished writing (a launch that died
            # mid-line cannot happen -- a record is written whole -- but a
            # stride narrower than a format would claim). Stop rather than
            # read past the record.
            break
        values.append(_decode(words, cursor, kind, width))
        cursor += width
    try:
        return _unescape(parsed.python_format) % tuple(values)
    except (TypeError, ValueError):
        # A format python's % cannot take is a translator bug, not a caller's:
        # the raw words are the honest output.
        return "<unrenderable print record: %r>" % (fmt,)


def _unescape(text:str)->str:
    """The C string escapes the format literal carries, as the characters they name.

    The leaf texts are C string literals (the translator escapes them for the
    generated source), so a newline is the two characters `\\n` and a literal
    backslash is `\\\\`. `%%` stays: python's own `%` operator consumes it when
    the values are substituted.
    """
    escapes:Dict[str, str] = {"n": "\n", "t": "\t", "r": "\r",
                              '"': '"', "\\": "\\"}
    out:List[str] = []
    index:int = 0
    while index < len(text):
        char:str = text[index]
        if char == "\\" and index + 1 < len(text) and text[index + 1] in escapes:
            out.append(escapes[text[index + 1]])
            index += 2
        else:
            out.append(char)
            index += 1
    return "".join(out)


def _decode(words:np.ndarray, cursor:int, kind:str, width:int)->object:
    """One value's python form, from the record words the device wrote."""
    if width == 1:
        raw:int = int(words[cursor])
        return raw if kind == "u32" else _as_signed32(raw)
    low:int = int(words[cursor])
    high:int = int(words[cursor + 1])
    combined:int = low | (high << 32)
    if kind == "f64":
        return float(np.array([combined], dtype=np.uint64).view(np.float64)[0])
    if kind == "u64":
        return combined
    # i64: sign-extend the 64-bit value python's int already carries as
    # unsigned bits.
    return combined - (1 << 64) if combined >> 63 else combined


def _as_signed32(raw:int)->int:
    """The signed reading of a 32-bit word (`%d` of a negative int)."""
    return raw - (1 << 32) if raw >> 31 else raw
