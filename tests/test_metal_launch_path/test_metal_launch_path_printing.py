"""The host half of Metal's print records: decode and render.

The device writes records -- leaf id, then values as 32-bit words -- and
`metal/oop/printout.py` turns them back into text after the copy-back has
brought the buffer home. Both ends read the value widths off the leaf's printf
format string through the shared `printf_format` parser, so these tests pin
that agreement directly: encode the way `_print_record_case` emits, decode,
and compare against python's own rendering.
"""
from __future__ import annotations

import numpy as np

from pygpgpu.kernel.translator.printf_format import parse_format, word_counts
from pygpgpu.metal.oop.printout import render_records


def test_a_format_names_each_value_width() -> None:
    """`%d` is one word; `%ld`, `%lld` and the real family are two.

    MSL's `long` is 64-bit, so its opencl-table conversion (`%ld`) travels as
    two words; a double is its bits, also two. The python spelling drops the
    length and maps `%u` onto `%d`, because the decoded value's width carries
    what the length said.
    """
    assert word_counts("x = %d\\n") == [1]
    assert word_counts("%ld\\n") == [2]
    assert word_counts("%llu\\n") == [2]
    assert word_counts("%.3g\\n") == [2]
    parsed = parse_format("%ld\\n")
    assert parsed.python_format == "%d\\n"
    parsed = parse_format("%u\\n")
    assert parsed.python_format == "%d\\n"
    parsed = parse_format("%% literal %d\\n")
    assert parsed.python_format == "%% literal %d\\n"


def test_the_renderer_decodes_a_record() -> None:
    """The words `_print_record_case` writes render as the line the body printed.

    The encodings below mirror the generated case exactly: a 32-bit integer as
    one word, a 64-bit integer low-word-first, a double as its bit pattern.
    """
    leaves = ["v = %d\\n", "%ld\\n", "%.3g\\n"]

    # "v = 5": leaf 0, one int word.
    head = np.array([1], dtype=np.uint32)
    buf = np.array([0, 5], dtype=np.uint32)
    assert render_records(head, buf, leaves, 2) == "v = 5\n"

    # A negative int reinterprets to the same bits the device wrote.
    buf = np.array([0, np.uint32(np.int32(-7)).view(np.uint32)], dtype=np.uint32)
    assert render_records(head, buf, leaves, 2) == "v = -7\n"

    # A 64-bit integer, low word first: leaf 1, two words.
    head = np.array([1], dtype=np.uint32)
    big = (1 << 40) + 3
    buf = np.array([1, big & 0xFFFFFFFF, big >> 32], dtype=np.uint32)
    assert render_records(head, buf, leaves, 3) == "%d\n" % big and \
        render_records(head, buf, leaves, 3) == str(big) + "\n"

    # A double's bits: leaf 2, two words reinterpreted as the float.
    head = np.array([1], dtype=np.uint32)
    value = np.float32(2.5)
    bits = np.array([value], dtype=np.float32).view(np.uint32)
    buf = np.array([2, int(bits[0]), 0], dtype=np.uint32)
    # A float32 widens to a double whose low 32 bits are its own -- the device
    # writes the double's words, so encode the widened value.
    widened = np.array([float(value)], dtype=np.float64).view(np.uint32)
    buf = np.array([2, int(widened[0]), int(widened[1])], dtype=np.uint32)
    assert render_records(head, buf, leaves, 3) == "%.3g\n" % float(value)


def test_the_renderer_reports_a_truncated_buffer() -> None:
    """Records the capacity dropped are announced, not silently lost.

    The head counter says how many allocations the launch attempted; the buffer
    holds what fit. An OpenCL printf buffer drops the surplus the same way --
    the difference is that here the drop is visible.
    """
    leaves = ["v = %d\\n"]
    head = np.array([5], dtype=np.uint32)
    buf = np.array([0, 1, 0, 2], dtype=np.uint32)  # stride 2, two records fit
    text = render_records(head, buf, leaves, 2)
    assert "v = 1\nv = 2\n" in text
    assert "truncated" in text and "5 record" in text and "2" in text


def test_an_empty_buffer_renders_nothing() -> None:
    """A launch whose work items never printed drains to no output."""
    head = np.array([0], dtype=np.uint32)
    buf = np.zeros(8, dtype=np.uint32)
    assert render_records(head, buf, ["%d\\n"], 2) == ""
