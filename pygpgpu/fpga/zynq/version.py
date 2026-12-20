"""The board agent's version: a digest of the stdlib-only files that make it up.

`hello` carries the board's digest (`agent_version`), so the host can tell whether the
agent files on the board are the ones this checkout would push -- an up-to-date board
is then skipped by `deploy()` instead of being copied again.
"""
from __future__ import annotations

import hashlib
import os
from typing import Tuple

# The files the board agent needs, all stdlib-only (the board's Linux needs no numpy).
# `mmio.py` holds the MMIO seam the agent imports (`Mmio`, `DevMemIo`, `as_int`,
# `as_float`), so it must be pushed with the rest or the board's agent fails to import.
AGENT_FILES: Tuple[str, ...] = ("protocol.py", "mmio.py", "register_map.py", "version.py",
                               "agent.py", "agent_main.py")

_DIR: str = os.path.dirname(os.path.abspath(__file__))


def agent_fingerprint()->str:
    """A short digest of the agent files: equal on host and board means the same agent."""
    digest = hashlib.md5()
    for name in AGENT_FILES:
        try:
            with open(os.path.join(_DIR, name), "rb") as handle:
                digest.update(name.encode("utf-8"))
                digest.update(b"\0")
                digest.update(handle.read())
        except OSError:
            digest.update(name.encode("utf-8"))
    return digest.hexdigest()[:16]


__all__ = ["AGENT_FILES", "agent_fingerprint"]
