"""The OptiX install and runtime probe: finding the SDK, and reading the ABI table.

Two facts this file pin that cost a debugging session each:

* **The runtime is not a ``optix_8.dll``.** Since OptiX 7 it ships inside the display
  driver package as ``nvoptix.dll`` beside ``nvoptix.bin``, so a bare ``WinDLL`` lookup by
  the old name fails on a correct install. ``find_runtime`` globs the driver store.
* **``optixQueryFunctionTable`` wants the EXACT table size.** An oversized buffer answers
  ``OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH`` (7802) just as a short one does -- the
  first probe used 8 KB and looked like a broken driver.
"""
from __future__ import annotations

import os
import re

import pytest

from pygpgpu.rt import optix_probe


@pytest.mark.parametrize("result,expected", [
    (0, "success"),
    (7802, "OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH"),
    (7801, "OPTIX_ERROR_UNSUPPORTED_ABI_VERSION"),
    (-1, "the runtime was not found"),
    (12345, "OptixResult(12345)"),
])
def test_result_names_are_the_headers_spelling(result, expected):
    assert optix_probe.result_name(result) == expected


def test_the_exact_table_size_is_sixty_pointers():
    # sizeof(OptixFunctionTable) for ABI 118: 60 function pointers.
    assert optix_probe.EXACT_TABLE_BYTES == 60 * optix_probe.ctypes.sizeof(
        optix_probe.ctypes.c_void_p)


def test_the_installed_header_declares_the_abi_we_target():
    includes = optix_probe.sdk_include_dirs()
    if not includes:
        pytest.skip("no OptiX SDK headers installed")
    header = os.path.join(includes[0], "optix_function_table.h")
    with open(header, encoding="utf-8", errors="replace") as handle:
        source = handle.read()
    match = re.search(r"#define\s+OPTIX_ABI_VERSION\s+(\d+)", source)
    assert match is not None, "the header no longer spells the ABI version that way"
    assert int(match.group(1)) == optix_probe.TARGET_ABI_VERSION


def test_the_installed_header_has_sixty_table_fields():
    # The field count is what EXACT_TABLE_BYTES is derived from; a version bump that moves
    # it must fail here rather than as a 7802 at the first launch.
    includes = optix_probe.sdk_include_dirs()
    if not includes:
        pytest.skip("no OptiX SDK headers installed")
    header = os.path.join(includes[0], "optix_function_table.h")
    with open(header, encoding="utf-8", errors="replace") as handle:
        source = handle.read()
    body = source[source.index("typedef struct OptixFunctionTable"):]
    fields = re.findall(r"\(\s*\*\s*(\w+)\s*\)", body)
    assert len(fields) == 60


def test_a_machine_without_the_optix_runtime_reports_unusable(monkeypatch):
    monkeypatch.setattr(optix_probe, "find_runtime", lambda: None)
    report = optix_probe.probe()
    assert report["runtime"] is None
    assert report["usable"] is False
    assert report["table_result"] == -1


@pytest.mark.skipif(optix_probe.find_runtime() is None,
                    reason="this machine's driver carries no OptiX runtime")
def test_the_installed_runtime_answers_the_abi_table():
    result, table = optix_probe.query_function_table()
    assert result == 0, optix_probe.result_name(result)
    assert len(table) == optix_probe.EXACT_TABLE_BYTES
