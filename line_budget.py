# -*- coding: utf-8 -*-
"""The file-size budget: no first-party source file may pass 500 lines.

This script is the whole policy: it walks the first-party sources, applies the exemptions
named in AGENTS.md, and fails when a file is over the ceiling without being on the allowlist
below.

The allowlist is the backlog, and it is deliberately explicit and countable. Finishing a split
means deleting its entry here, in the same commit, so the remaining work is always the length
of the list. An entry records the line count the file had when it was accepted, and a file that
grows past its recorded count fails as well - otherwise an allowlisted file could quietly get
worse while it waits.

Usage:
    python line_budget.py            the check (exit 1 on a violation)
    python line_budget.py --list     also print the warning band (351-500 lines)
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Iterator, List, Tuple

# The hard ceiling, in lines. Everything below is measured in physical lines, so a blank line
# counts: that is what a reviewer scrolls past, which is the thing the ceiling is about.
CEILING: int = 500

# The band the plan calls "warning": allowed, but every file here should be split by the time
# the area around it is touched. Printed by --list, never a failure.
WARNING: int = 350

# Source kinds the budget applies to. Device headers are in scope (`kernel/include/complex.h`
# is 1,000+ lines of our own code); the vendored SDK headers are excluded by path below.
EXTENSIONS: Tuple[str, ...] = (".py", ".cl", ".cu", ".hip", ".metal", ".h")

# Directories that are never walked. `pcpp` is the vendored C preprocessor, the driver
# `include` trees are the vendor SDK headers, and the rest are caches and build output.
SKIP_DIRECTORIES: Tuple[str, ...] = (
    ".git", ".ruff_cache", ".pytest_cache", "__pycache__", "pygpgpu.egg-info",
    "build", "dist", "pcpp", "__clcache__", "__cucache__", "__hipcache__", "__metalcache__",
    "__optixcache__",
)

# Path fragments (posix-style, so this works on either platform) that opt a file out.
EXEMPT_FRAGMENTS: Tuple[str, ...] = (
    "/driver/include/",   # the CUDA / OpenCL SDK headers, copied verbatim
    "/pcpp/",             # the vendored preprocessor
)

# Generated stubs are written by the import hooks and by vec_types/helper.py; a stub describes
# one class and cannot be assembled from parts.
EXEMPT_EXTENSIONS: Tuple[str, ...] = (".pyi",)

# The backlog: file -> (recorded line count, why it is still over the ceiling).
# Removing an entry is the act of finishing that split. EMPTY as of 2026-11-30: every
# file the old entries named was split or slimmed below the ceiling (the struct-builder
# mixins, the clinfo/cuinfo data modules, the complex.h split all landed), so the
# allowlist starts clean -- and a file over the ceiling now has nowhere to hide.
# The check below flags a STALE entry (its file back under the ceiling), so an entry
# only earns its place while the file is actually over.
ALLOWLIST: Dict[str, Tuple[int, str]] = {}


def source_files(root: str) -> Iterator[Tuple[str, str]]:
    """Yield (relative posix path, absolute path) for every file the budget applies to."""
    for directory, sub_directories, names in os.walk(root):
        sub_directories[:] = [name for name in sub_directories if name not in SKIP_DIRECTORIES]
        for name in names:
            if os.path.splitext(name)[1] not in EXTENSIONS:
                continue
            full: str = os.path.join(directory, name)
            relative: str = os.path.relpath(full, root).replace(os.sep, "/")
            if any(fragment in "/" + relative for fragment in EXEMPT_FRAGMENTS):
                continue
            yield relative, full


def line_count(path: str) -> int:
    """Physical lines, counting blank ones: what a reviewer scrolls past."""
    with open(path, "rb") as handle:
        return len(handle.read().splitlines())


def main(argv: List[str]) -> int:
    root: str = os.path.dirname(os.path.abspath(__file__))
    violations: List[str] = []
    grown: List[str] = []
    backlog: List[Tuple[int, str]] = []
    warning: List[Tuple[int, str]] = []

    for relative, full in source_files(root):
        count: int = line_count(full)
        allowed: Tuple[int, str] | None = ALLOWLIST.get(relative)
        if count > CEILING:
            if allowed is None:
                violations.append(f"{count:6}  {relative}  (not on the allowlist)")
            elif count > allowed[0]:
                grown.append(f"{count:6}  {relative}  (allowlisted at {allowed[0]})")
            else:
                backlog.append((count, relative))
        elif count > WARNING:
            warning.append((count, relative))

    backlog.sort(reverse=True)
    warning.sort(reverse=True)

    print(f"line budget: ceiling {CEILING} lines, warning band over {WARNING}")
    print(f"  over the ceiling and allowlisted: {len(backlog)}")
    if backlog:
        print(f"  backlog lines remaining: {sum(count for count, _ in backlog)}")

    for name, entries in (("over the ceiling, not allowlisted", violations),
                          ("allowlisted but grown past its recorded count", grown)):
        if entries:
            print(f"\n{name}:")
            for entry in entries:
                print("  " + entry)

    if "--list" in argv or "-l" in argv:
        print(f"\nwarning band ({len(warning)} files):")
        for count, relative in warning:
            print(f"{count:6}  {relative}")

    if violations or grown:
        print("\nFAILED: the backlog is the ALLOWLIST below in this script.")
        return 1

    # An entry can go stale two ways: the file is gone, or the split landed and the
    # file is back under the ceiling. Both mean the entry should be removed -- the
    # first was silent before (a check that only fired for missing files), so the
    # allowlist could accrete entries for files long since split. Both now fail.
    stale: List[str] = [name for name in ALLOWLIST if not os.path.isfile(os.path.join(root, name))]
    under:List[str] = [name for name, (recorded, _why) in ALLOWLIST.items()
                       if name not in stale
                       and line_count(os.path.join(root, name)) <= CEILING]
    problems:List[str] = sorted(stale) + sorted(under)
    if problems:
        print("\nallowlist entries to remove (the file is gone, or back under the ceiling):")
        for name in problems:
            print("  " + name)
        return 1

    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
