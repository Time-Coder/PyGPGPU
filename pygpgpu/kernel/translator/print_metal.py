"""print()'s Metal channel: the records a kernel writes into the launch's buffer.

Metal's printf writes to a log only a completion-handler **block** can read,
and this bridge cannot receive blocks -- so the emission here writes the same
leaf structure the OpenCL/CUDA paths hand to `printf` as **records** into a
launch-owned device buffer instead: one atomic allocation per work item from
the head counter (`_print_head`, zeroed per launch), then the leaf's global id
and its argument values as raw 32-bit words into `_print_buf`. The host
renders the text after the launch (`metal/oop/printout.py`), reading the leaf's
format from the table the emission registers (`print_leaf_formats`) -- the
device side therefore carries no formatting code at all, and the text python
prints is built by python's own renderer.

A record is written whole by one work item, so a line never interleaves with
another's -- the same property the OpenCL path's per-call-site printf buffer
gives, and the reason one print() line is still one call site.
"""
from __future__ import annotations

import ast
from typing import List, Tuple

from .printf_format import PRINT_BUFFER_RECORDS, parse_format


class _PrintRecordMixin:
    """The record half of print()'s emission, composed into `_PrintEmitMixin`.

    The emission reaches the translator's own machinery through `self`
    (`_emit`, `_indent`, `_c_string_text`, `has_print`, `print_leaf_formats`),
    which is why it is a mixin rather than free functions.

    The lazy state: `_print_leaf_base` numbers this kernel's leaves globally
    across its print() sites (the host renderer indexes the format table by it),
    and `print_stride` is the widest site's record layout -- a launch scalar
    (`uint _print_stride`) because it is known only after the last site has
    been translated. Both are declared on `_InitMixin` beside `has_print`.
    """

    _print_leaf_base:int = 0
    print_stride:int = 1

    def _emit_print_records(self, leaves:List[Tuple[str, List[str]]],
                            selectors:List[Tuple[str, int]], node:ast.Call,
                            terminator:str)->None:
        """Emit the leaves as records, one allocation and one write per work item.

        The per-site *stride* is fixed: one leaf-id word plus every argument's
        words, sized from this site's widest leaf. The values are the leaf's own
        printf arguments, re-encoded per the kind the format's conversion names
        (`printf_format`): a 32-bit integer one word, a 64-bit integer or a
        double two. The leaf format texts register in `print_leaf_formats` in
        the same order, so global leaf id `base + position` indexes the table
        the host reads.
        """
        tail:str = self._c_string_text(terminator)
        base:int = getattr(self, "_print_leaf_base", 0)
        stride:int = 1 + max(
            (sum(words for _kind, _spelling, words in parse_format(fmt).conversions)
             for fmt, _args in leaves), default=0)
        for fmt, _args in leaves:
            self.print_leaf_formats.append(fmt + tail)

        self._emit("{")
        self._indent += 1
        self._emit("uint _pr = atomic_fetch_add_explicit(&_print_head[0], 1u, "
                   "memory_order_relaxed);")
        self._emit(f"if (_pr < {PRINT_BUFFER_RECORDS}u)")
        self._emit("{")
        self._indent += 1
        self._emit(f"device uint* _r = _print_buf + _pr * {stride}u;")
        if len(leaves) == 1:
            self._emit(self._print_record_case(base, *leaves[0]))
        else:
            index:str = "0"
            for selector, radix in selectors:
                index = f"(({index}) * {radix} + ({selector}))"
            cases:List[str] = []
            for position, (fmt, args) in enumerate(leaves):
                cases.append(self._print_record_case(base + position, fmt, args))
            self._emit(f"switch ((int){index})")
            self._emit("{")
            self._emit("\n".join(f"    {case}" for case in cases))
            self._emit("    default: break;")
            self._emit("}")
        self._indent -= 1
        self._emit("}")
        self._indent -= 1
        self._emit("}")
        self.has_print = True
        self._print_leaf_base = base + len(leaves)
        # The record layout's stride is the kernel's *widest* site: one buffer
        # serves every print() call, so a later site's stride raises the one
        # the earlier sites' offsets already use. The stride is a launch scalar
        # (`uint _print_stride`) for exactly this reason -- it is known only
        # once every site of the kernel has been translated.
        self.print_stride = max(int(getattr(self, "print_stride", 1)), stride)

    def _print_record_case(self, leaf_id:int, fmt:str, args:List[str])->str:
        """One `case` that writes the leaf's id and its values into the record.

        The values' encodings come from the format's own conversions -- both
        this emission and the host renderer parse the same string through
        `printf_format`, so what one writes the other reads. A double's two
        words are its bits (`as_type<uint2>` reinterprets the same 8 bytes),
        which is what a `%g` of any precision decodes from.
        """
        words:List[str] = [f"_r[0] = {leaf_id}u;"]
        cursor:int = 1
        cursor_arg:int = 0
        for kind, _spelling, _width in parse_format(fmt).conversions:
            arg:str = args[cursor_arg]
            cursor_arg += 1
            if kind in ("i32", "u32"):
                words.append(f"_r[{cursor}] = (uint)({arg});")
                cursor += 1
            elif kind in ("i64", "u64"):
                # MSL spells its 64-bit type `long`/`ulong` -- there is no `long long`
                # (the real xcrun metal compiler rejects the spelling outright). A 64-bit
                # value's two words are its bits through `as_type<uint2>`, the same
                # reinterpretation the double path below takes: `ulong` is 8 bytes and
                # `uint2` is 8 bytes, and little-endian puts the low word in `.x`.
                words.append(f"_r[{cursor}] = as_type<uint2>((ulong)({arg})).x;")
                words.append(f"_r[{cursor + 1}] = "
                             f"as_type<uint2>((ulong)({arg})).y;")
                cursor += 2
            else:
                words.append(f"_r[{cursor}] = as_type<uint2>((double)({arg})).x;")
                words.append(f"_r[{cursor + 1}] = "
                             f"as_type<uint2>((double)({arg})).y;")
                cursor += 2
        return "case %d: { %s break; }" % (leaf_id, " ".join(words))
