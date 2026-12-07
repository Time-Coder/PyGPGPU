"""`print("...%d..." % (...))` works, instead of being refused as an unsupported constant (K-35).

A `%`-format string IS a printf format string, so it expands into exactly the pieces an
f-string's numeric format spec produces: its literal runs are fixed text and each conversion
is one value printed through its own conversion. This was the one print spelling that was
refused -- as `unsupported constant: 'i=%d f=%.2f ...'`, naming the STRING rather than the
operation, with nothing saying that an f-string would work.

The device prints python's own text. The cases printf cannot spell by itself are leaves of
the same line, decided by the value's type: a negative value under `%x`/`%X`/`%o` is python's
sign and magnitude (`"%x" % -255` is `-ff`), and a non-finite real is python's text (`inf`,
padded as the flags ask) rather than the runtime's spelling -- AMD's OpenCL printf says
`infinity` under `%f`. What is refused is refused with python's own reason: `%r` of a numpy
scalar (its repr carries the class name), a `*` width, a conversion count that disagrees with
the operands, and the two combinations printf cannot spell at all (a width on a signed `%x`,
a sign flag on `%x`). `%s` is str(), which is what print() already renders for a value.

The device printf reaches the test at the file-descriptor level (`capfd`), so the TEXT the
device printed is checked, not only the generated source; the runtime's own startup lines sit
in the same stream, so the assertions are substrings. The python backend's output is captured
directly, as the oracle. The device lines come from racing work items, so every device kernel
here runs on ONE element.
"""
from __future__ import annotations

import numpy as np
import pytest
from conftest import requires_backend

from pygpgpu import kernel
from pygpgpu.kernel.decorator import infer_ctype
from pygpgpu.kernel.translator import FunctionTranslator


def generate(func, *types, backend: str = "cuda") -> str:
    """The rendered device source for `func`, without compiling it."""
    raw = getattr(func, "raw_func", func)
    argument_types = [infer_ctype(t) for t in types]
    translator = FunctionTranslator(raw, argument_types, backend, lambda name: None, {},
                                    is_kernel=True)
    translator.translate()
    return "\n\n".join(source for _, source in translator.render_kernels("k_probe"))


def percent_formats(out):
    for i in range(out.shape[0]):
        print("i=%d f=%.2f e=%.3e g=%g x=%x" % (i, out[i], out[i], out[i], i))


@kernel
def percent_formats_kernel(a):
    for i in range(a.shape[0]):
        print("i=%d f=%.2f e=%.3e g=%g x=%x" % (i, a[i], a[i], a[i], i))


@kernel
def percent_one_value(a):
    for i in range(a.shape[0]):
        print("%.2f" % a[i])


@kernel
def percent_single_operand(a):
    for i in range(a.shape[0]):
        print("v=%g" % a[i])


@kernel
def percent_bool_and_literal(a):
    for i in range(a.shape[0]):
        print("s=%s b=%s" % ("str", a[i] > 0))


@kernel
def percent_too_many_conversions(a):
    for i in range(a.shape[0]):
        print("%d %d" % i)  # noqa: F507


@kernel
def percent_too_few_conversions(a):
    for i in range(a.shape[0]):
        print("%d" % (i, i))  # noqa: F507


@kernel
def percent_star_width(a):
    for i in range(a.shape[0]):
        print("%*d" % (4, i))


@kernel
def percent_s_on_a_real(a):
    """`%s` is str(), which is what print() already renders for the value."""
    for i in range(a.shape[0]):
        print("v=%s" % a[i])


@kernel
def percent_r_on_a_real(a):
    for i in range(a.shape[0]):
        print("%r" % a[i])


@kernel
def percent_r_on_a_literal(a):
    for i in range(a.shape[0]):
        print("%r" % "lit")


@kernel
def percent_malformed(a):
    for i in range(a.shape[0]):
        print("%q" % i)  # noqa: F509


@kernel
def percent_negatives(a):
    """python prints a negative value under %x/%X/%o as a sign and the magnitude."""
    for i in range(a.shape[0]):
        print("x=%x X=%X o=%o u=%u" % (-255, -255, -255, -255))


@kernel
def percent_specials(a):
    """A non-finite real is python's text, padded as the flags ask."""
    for i in range(a.shape[0]):
        print("f=%f w=%010f p=%+f" % (a[i], a[i], a[i]))


@kernel
def percent_real_as_int(a):
    """python truncates a real toward zero under %d."""
    for i in range(a.shape[0]):
        print("d=%d" % a[i])


@kernel
def fstring_twin(a):
    """The f-string spelling of the same line, which already worked."""
    for i in range(a.shape[0]):
        print(f"i={i} f={a[i]:.2f}")


# ---------------------------------------------------------------------------
# What the generated format string says
# ---------------------------------------------------------------------------


def test_the_format_string_is_the_percent_format_with_printf_arguments():
    """The line is no longer refused: it renders as one printf per shape, in order.

    A real under an explicit conversion is four leaves (nan, inf, -inf, finite), so the
    all-finite leaf carries the whole format string and is the one checked here; the other
    leaves spell the special values as fixed text, which is what makes them exact on every
    runtime (AMD's OpenCL printf says `infinity`).
    """
    source = generate(percent_formats, np.zeros(1, np.float32))
    start = source.index('printf("i=%d f=%.2f e=%.3e g=%g x=%x')
    call = source[start:source.index(");", start)]
    # Five conversions, five arguments, in the order the conversions appear. An integer
    # conversion is cast to the width printf reads for it (`int` for `%d`, `unsigned int`
    # for `%x`, on this backend), and a real is one `(double)`.
    assert call.count("((double)(") == 3, call       # the three real conversions
    integer_casts:int = sum(call.count(f"({cast})(") for cast in
                            ("int", "unsigned int", "long long", "unsigned long long"))
    assert integer_casts == 2, call


def test_the_special_values_are_fixed_text_leaves():
    """A non-finite real is python's own text, not the runtime's spelling of it."""
    source = generate(percent_formats, np.zeros(1, np.float32))
    for text in ("f=inf ", "f=-inf ", "f=nan ", "f=%.2f ", "e=%.3e ", "g=%g "):
        assert text in source, source[:2000]


def test_the_opencl_source_casts_the_integer_to_its_own_width():
    """OpenCL's `%d` reads 32 bits, so the integer argument is an `(int)` there.

    A `(long long)` argument under `%d` made OpenCL's printf misalign every argument after
    it -- the real printed `0.00` -- so the cast follows `_int_argument`, which knows.
    """
    source = generate(percent_formats, np.zeros(1, np.float32), backend="opencl")
    call = source[source.index("printf("):source.index(");", source.index("printf("))]
    assert "(int)(" in call and "(long long)" not in call, call


@pytest.mark.parametrize("backend", ["cuda", "opencl"])
def test_the_launch_succeeds_on_the_printing_backends(backend):
    requires_backend('cuda', 'hip', 'opencl')
    """The launch is run too, so a malformed emission that still compiled would show up."""
    a = np.array([1.5, 2.5], dtype=np.float32)
    percent_formats_kernel[backend](a)


# ---------------------------------------------------------------------------
# The oracle prints python's own text
# ---------------------------------------------------------------------------


def test_the_oracle_prints_pythons_text(capsys):
    """The python backend runs the line as written, so its text is the reference."""
    a = np.array([1.5, 2.5], dtype=np.float32)
    percent_formats_kernel["python"](a)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("i=")]
    assert lines == ["i=0 f=1.50 e=1.500e+00 g=1.5 x=0",
                     "i=1 f=2.50 e=2.500e+00 g=2.5 x=1"], lines


def test_a_single_operand_need_not_be_a_tuple(capsys):
    """`"..." % x` with no parentheses is python's own spelling for one value."""
    percent_single_operand["python"](np.array([2.5], dtype=np.float32))
    assert capsys.readouterr().out.strip() == "v=2.5"


def test_a_string_literal_and_a_bool_under_s(capsys):
    """`%s` on a string literal is fixed text; on a bool it is python's True/False."""
    percent_bool_and_literal["python"](np.array([1.5], dtype=np.float32))
    assert capsys.readouterr().out.strip() == "s=str b=True"


def test_s_prints_the_value_s_own_text(capsys):
    """`%s` is str(), which is what print() already renders for the value."""
    percent_s_on_a_real["python"](np.array([1.5], dtype=np.float32))
    assert capsys.readouterr().out.strip() == "v=1.5"
    # A literal's repr is fixed text, quotes included.
    percent_r_on_a_literal["python"](np.array([1.5], dtype=np.float32))
    assert capsys.readouterr().out.strip() == "'lit'"


def test_the_fstring_twin_prints_the_same(capsys):
    """The spelling that already worked is untouched, and prints the same numbers."""
    fstring_twin["python"](np.array([1.5], dtype=np.float32))
    assert capsys.readouterr().out.strip() == "i=0 f=1.50"


# ---------------------------------------------------------------------------
# What the DEVICE prints, at the file-descriptor level
# ---------------------------------------------------------------------------


def device_line(capfd) -> str:
    """The one kernel line the device printed, without the runtime's own startup lines."""
    return capfd.readouterr().out.replace("\r\n", "\n")


def test_the_device_prints_the_documented_line(printing_backend, capfd):
    """The defect itself, on the device: the line is printed, not refused."""
    percent_formats_kernel[printing_backend](np.array([1.5], dtype=np.float32))
    assert "i=0 f=1.50 e=1.500e+00 g=1.5 x=0" in device_line(capfd), device_line(capfd)


def test_the_device_prints_a_negative_value_s_sign_and_magnitude(printing_backend, capfd):
    """`"%x" % -255` is `-ff` in python, so it is that on the device too."""
    percent_negatives[printing_backend](np.array([1.0], dtype=np.float32))
    assert "x=-ff X=-FF o=-377 u=-255" in device_line(capfd), device_line(capfd)


def test_the_device_prints_a_special_value_in_pythons_spelling(printing_backend, capfd):
    """`inf` under `%010f` is `0000000inf`, which no runtime printf spells that way."""
    percent_specials[printing_backend](np.array([np.inf], dtype=np.float32))
    assert "f=inf w=0000000inf p=+inf" in device_line(capfd), device_line(capfd)


def test_the_device_truncates_a_real_under_d(printing_backend, capfd):
    """`"%d" % 2.7` is `2` in python (toward zero), and the device prints the same."""
    percent_real_as_int[printing_backend](np.array([2.7], dtype=np.float32))
    assert "d=2" in device_line(capfd), device_line(capfd)


# ---------------------------------------------------------------------------
# What is refused, and why
# ---------------------------------------------------------------------------


@pytest.fixture
def printing_backend(gpu_backend):
    """A device backend whose runtime drains printf call sites.

    `print()` is deliberately refused on hip (launching a printf kernel makes the AMD
    driver drop the device), so hip is skipped here like every other print test does.
    """
    if gpu_backend == "hip":
        pytest.skip("print() is refused on hip by design")
    return gpu_backend


@pytest.mark.parametrize("kernel_object,reason", [
    (percent_too_many_conversions, "more conversions than"),
    (percent_too_few_conversions, "conversion(s) but"),
    (percent_star_width, "width or precision from a `*`"),
    (percent_r_on_a_real, "np.float32(1.5)"),
    (percent_malformed, "is not a printf conversion"),
], ids=["too-many", "too-few", "star-width", "r-on-real", "malformed"])
def test_the_unprintable_shapes_are_refused_by_name(printing_backend, kernel_object, reason):
    """Each refusal names its own cause -- none is the old "unsupported constant"."""
    with pytest.raises(SyntaxError) as caught:
        kernel_object[printing_backend](np.array([1.5], dtype=np.float32))
    message = str(caught.value)
    assert reason in message, message
    assert "unsupported constant" not in message, (
        "the refusal still names the string rather than the operation")


def test_the_python_backend_runs_the_unprintable_shapes_too():
    """The interpreter runs the body as written, so python's own errors answer there."""
    with pytest.raises(TypeError):
        percent_too_many_conversions["python"](np.array([1.5], dtype=np.float32))
    with pytest.raises(TypeError):
        percent_too_few_conversions["python"](np.array([1.5], dtype=np.float32))
