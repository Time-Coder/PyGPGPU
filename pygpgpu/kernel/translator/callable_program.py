"""OptiX continuation-callable promotion for monomorphized Python helpers.

A helper whose translated body (transitively) calls ``trace``/``trace_any`` cannot be an
ordinary inline ``__device__`` function inside the raygen program: OptiX requires
traversal from a continuation-callable (CC) program invoked through
``optixContinuationCall`` and one SBT callable record per specialization. This module
owns the slot/entry bookkeeping and the call-site spelling; the translator's ordinary
helper cache still owns the monomorphized body and its C name.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from typing_extensions import Protocol

from .notation import Translated


class _CallableCallee(Protocol):
    uses_trace: bool
    _optix_calls_callable: bool

    def render_device(self, c_name: str,
                      shape_params: Optional[List[Tuple[str, int]]] = None,
                      callable_entry: bool = False) -> str: ...


def callable_definition(raw_func: object, param_types: List[object], c_name: str,
                        callee: _CallableCallee,
                        shape_params: Optional[List[Tuple[str, int]]],
                        entries: List[str],
                        slots: Dict[object, int]) -> Optional[Tuple[str, int, str]]:
    """Register and render the CC entry for a tracing helper, or None for a pure one."""
    if not (callee.uses_trace or callee._optix_calls_callable):
        return None
    key: Tuple[object, Tuple[object, ...]] = (raw_func, tuple(param_types))
    slot = slots.get(key)
    if slot is None:
        slot = len(entries)
        entry_name = f"__continuation_callable__{c_name}"
        slots[key] = slot
        entries.append(entry_name)
    else:
        entry_name = entries[slot]
    code = callee.render_device(entry_name, shape_params, callable_entry=True)
    return entry_name, slot, code


def callable_call_code(entry: Dict[str, object],
                       argument_codes: List[str]) -> Optional[Translated]:
    """The ``optixContinuationCall<ReturnT>(slot, args...)`` call site, or None."""
    if not entry.get("optix_callable"):
        return None
    return_type = entry.get("return_type")
    slot = entry.get("optix_slot")
    if not isinstance(return_type, str) or not isinstance(slot, int):
        raise RuntimeError("malformed OptiX callable cache entry")
    joined = ", ".join(argument_codes)
    call = (f"optixContinuationCall<{return_type}>({slot}, {joined})"
            if joined else f"optixContinuationCall<{return_type}>({slot})")
    return call, return_type


__all__ = ["callable_call_code", "callable_definition"]
