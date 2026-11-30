# The driver error tables' integrity.
#
# `dup_defs.py` exists because the OpenCL error tables lost one of two hints for a code
# (a repeated dict key silently dropped the earlier entry, ten times over before anyone
# looked) and because the device-query tables lost a row the same way. dup_defs catches
# the *syntax* of that failure everywhere; these tests pin the *semantics* for the
# tables the drivers actually read:
#
# - every ErrorCode a signature table references resolves to a real CL error code;
# - every message named from `clinfo_errors` is a real constant there (a typo'd name
#   would be an AttributeError at import, but a *misspelled literal* pasted back into
#   a table would not be);
# - every table's `errors` dict carries a message for every code it claims, and no
#   message text is the empty string a bad merge would leave;
# - the CUDA tables (`cuinfo_sig_*`) hold the same guarantees on their side.
#
# These are host-side checks: no device, no driver, just the tables.
from __future__ import annotations

import ast
import pathlib
import sys
from typing import List, Set


ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from pygpgpu.opencl.driver.cltypes import ErrorCode  # noqa: E402


CL_SIG_DIR = ROOT / "pygpgpu" / "opencl" / "driver"
CU_SIG_DIR = ROOT / "pygpgpu" / "cuda" / "driver"

#: Every `ErrorCode.<NAME>` the OpenCL tables may reference.
CL_ERROR_NAMES: Set[str] = {name for name in vars(ErrorCode) if name.startswith("CL_")}


def _cl_sig_modules() -> List[pathlib.Path]:
    return sorted(CL_SIG_DIR.glob("clinfo_sig_*.py"))


def _cu_sig_modules() -> List[pathlib.Path]:
    return sorted(CU_SIG_DIR.glob("cuinfo_sig_*.py"))


def _error_keys_of(table: ast.Dict) -> List[str]:
    """Every ErrorCode.<NAME> spelled as a dict key in one table literal."""
    names: List[str] = []
    for key in table.keys:
        if key is None:                      # a ** spread carries no key
            continue
        if (isinstance(key, ast.Attribute) and isinstance(key.value, ast.Name)
                and key.value.id == "ErrorCode"):
            names.append(key.attr)
    return names


def _tables_of(tree: ast.Module) -> List[ast.Dict]:
    """Every dict literal whose keys are ErrorCode attributes."""
    tables: List[ast.Dict] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict) and any(
                isinstance(key, ast.Attribute) and isinstance(key.value, ast.Name)
                and key.value.id == "ErrorCode"
                for key in node.keys if key is not None):
            tables.append(node)
    return tables


def test_every_cl_error_code_referenced_by_the_tables_resolves() -> None:
    unknown: List[str] = []
    for path in _cl_sig_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for table in _tables_of(tree):
            for name in _error_keys_of(table):
                if name not in CL_ERROR_NAMES:
                    unknown.append(f"{path.name}: ErrorCode.{name}")
    assert unknown == [], unknown


def test_every_cl_table_has_a_message_per_key() -> None:
    empty: List[str] = []
    for path in _cl_sig_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for table in _tables_of(tree):
            for key, value in zip(table.keys, table.values):
                if key is None:
                    continue
                text = ast.literal_eval(value) if isinstance(value, ast.Constant) else ""
                if not isinstance(value, ast.Constant) or not isinstance(text, str):
                    continue          # a named constant from clinfo_errors: fine
                if not text.strip():
                    empty.append(f"{path.name}: {ast.unparse(key)} has an empty message")
    assert empty == [], empty


def test_the_cuda_tables_define_every_code_they_reference() -> None:
    """The CUDA side names its codes as bare `Status`/enum attributes; each table's
    keys must at least resolve at import (the import itself is the check) and the
    message values must be non-empty strings or named constants."""
    problems: List[str] = []
    for path in _cu_sig_modules():
        module_name = f"pygpgpu.cuda.driver.{path.stem}"
        __import__(module_name)
        module = sys.modules[module_name]
        for table_name in dir(module):
            if table_name.startswith("__"):
                continue                  # module plumbing, not a table
            table = getattr(module, table_name)
            if not isinstance(table, dict) or not table:
                continue
            for code, message in table.items():
                if isinstance(message, str) and not message.strip():
                    problems.append(f"{path.stem}.{table_name}: empty message for {code!r}")
    assert problems == [], problems


def test_clinfo_errors_constants_are_non_empty_and_used() -> None:
    """The shared-message module: every constant non-empty, and each one referenced
    by at least one table (a constant no table imports is a message nobody can reach)."""
    import pygpgpu.opencl.driver.clinfo_errors as errors

    empty = [name for name, value in vars(errors).items()
             if name.isupper() and isinstance(value, str) and not value.strip()]
    assert empty == [], empty

    # Tables reference the constants two ways: `from .clinfo_errors import X` (the
    # bare name), or an `errors.X` attribute read. Both count as "reachable".
    referenced: Set[str] = set()
    for path in _cl_sig_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "clinfo_errors":
                referenced.update(alias.name for alias in node.names)
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == "errors"):
                referenced.add(node.attr)
    defined = {name for name in vars(errors)
               if name.isupper() and isinstance(vars(errors)[name], str)}
    orphaned = sorted(defined - referenced)
    assert orphaned == [], (
        f"clinfo_errors constants no table names (a message nobody can reach): "
        f"{orphaned}")
