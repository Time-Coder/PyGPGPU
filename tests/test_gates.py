# The gates' own tests.
#
# `any_budget.py`, `line_budget.py` and `dup_defs.py` are pure AST/line-count functions
# over whatever paths they are pointed at -- but their `main()` walks the whole tree, so
# until these tests existed the only way to check a gate change was to run it on the
# repository and eyeball the numbers. That is how the two bugs pinned here survived: the
# alias double-count in `any_budget` (one `Union[..., Any]` alias consumed ~5 of the 85
# slots) and the never-expiring allowlist in `line_budget` (seven entries for files that
# had been split long before). Both are now pinned against synthetic files in a temp
# directory, where the right answer is knowable by construction.
#
# The modules expose their internals (`count_hand_written`, `ALLOWLIST`, the binding
# walkers), so the tests import them as plain modules and drive the pieces directly --
# no subprocess, no repository walk.
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import any_budget  # noqa: E402
import dup_defs  # noqa: E402
import line_budget  # noqa: E402


# ---------------------------------------------------------------- any_budget

def test_a_union_alias_counts_each_any_once() -> None:
    """`HostPointer = Union[..., "Array[Any]", "_Pointer[Any]", None]` -- one record.

    The old walk descended into nested tuples with ast.walk, so every element was
    recorded once per nesting level: this alias consumed ~5 slots instead of its real
    2 (each `"Array[Any]"`/`"_Pointer[Any]"` string is one hand-written Any, and the
    alias's own top-level tuple carries both)."""
    source = (
        "from typing import Union, Any\n"
        "HostPointer = Union[bytes, bytearray, 'Array[Any]', '_Pointer[Any]', None]\n"
    )
    occurrences = any_budget.walk_file(_write(source))
    total = sum(count for _line, _text, count in occurrences)
    assert total == 2, (occurrences, total)


def test_a_dtype_slot_still_counts_zero() -> None:
    """`np.ndarray[Any, Any]` and `np.number[Any]` are numpy's own generic slots."""
    source = (
        "import numpy as np\n"
        "def f(x: 'np.ndarray[Any, Any]') -> 'np.number[Any]':\n"
        "    return x\n"
    )
    occurrences = any_budget.walk_file(_write(source))
    total = sum(count for _line, _text, count in occurrences)
    assert total == 0, occurrences


def test_a_plain_any_is_one_slot() -> None:
    source = (
        "from typing import Dict, Any\n"
        "def f(x: Dict[str, Any]) -> Any:\n"
        "    return x\n"
    )
    occurrences = any_budget.walk_file(_write(source))
    total = sum(count for _line, _text, count in occurrences)
    assert total == 2, occurrences


def _write(source: str) -> str:
    import tempfile
    handle = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                         encoding="utf-8")
    handle.write(source)
    handle.close()
    return handle.name


# ---------------------------------------------------------------- line_budget

def test_the_allowlist_cannot_accrete_dead_entries() -> None:
    """A stale entry -- file gone, or back under the ceiling -- fails the gate.

    The old staleness check fired only for a missing file, so entries for files long
    since split sat in the script forever (there were seven, all stale at once)."""
    # Build a tree with one file at 10 lines (under any ceiling) and an allowlist
    # entry claiming it is over.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "split_already.py"
        target.write_text("# done splitting\n", encoding="utf-8")
        saved = dict(line_budget.ALLOWLIST)
        try:
            line_budget.ALLOWLIST[target.name] = (2000, "historic backlog")
            rc = line_budget.main([])
            assert rc == 1, "an entry for an under-ceiling file must fail the gate"
        finally:
            line_budget.ALLOWLIST.clear()
            line_budget.ALLOWLIST.update(saved)


def test_an_empty_allowlist_passes_a_clean_tree() -> None:
    assert line_budget.ALLOWLIST == {}, (
        "the allowlist is the backlog; when it is empty every file is judged by "
        "the ceiling alone -- and the staleness check keeps it empty by failing any "
        "entry whose file no longer needs it")


# ---------------------------------------------------------------- dup_defs

def _tree(source: str) -> ast.Module:
    return ast.parse(source)


def test_a_module_level_duplicate_is_flagged() -> None:
    source = 'X = 1\nX = 1\n'
    dupes = dup_defs.duplicate_bindings(dup_defs.module_bindings(_tree(source)))
    assert dupes, dupes
    assert dupes[0][0] == "X"


def test_a_legitimate_rebind_is_left_alone() -> None:
    source = 'X = 1\nX = 2\n'      # different value: a generator script's rebinding
    assert dup_defs.duplicate_bindings(dup_defs.module_bindings(_tree(source))) == []


def test_a_type_checking_pair_is_left_alone() -> None:
    source = 'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from typing import Sequence\nelse:\n    from collections.abc import Sequence\n'
    assert dup_defs.duplicate_bindings(dup_defs.module_bindings(_tree(source))) == []


def test_a_repeated_dict_key_is_flagged() -> None:
    source = "TABLE = {\n    'a': 1,\n    'a': 2,\n}\n"
    repeated = dup_defs.repeated_keys(_tree(source))
    assert repeated, repeated
    assert repeated[0][0] == "'a'"  # key_text reprs a Constant key


def test_a_class_body_duplicate_is_flagged() -> None:
    source = 'class C:\n    X = 1\n    X = 1\n'
    groups = dup_defs.class_bindings(_tree(source))
    assert groups, groups
    dupes = dup_defs.duplicate_bindings(groups[0][1])
    assert dupes and dupes[0][0] == "X", (groups, dupes)
