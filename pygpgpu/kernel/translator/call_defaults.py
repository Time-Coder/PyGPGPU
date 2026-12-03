# The omitted-defaulted-parameter binding of a device call site.
#
# A helper's defaulted parameter the call site omits binds the default's own
# type: the callee's translator pairs its tree's parameters with the call's
# type list by position, so a shortened list left the defaulted name unbound
# ("unknown name 's'", the K-11 shape). The monomorphization makes the
# defaulted value part of the signature -- a call site that spells the
# argument is a different monomorphized body under the same name rule as
# everything else -- and the call site carries the defaults' own C literals,
# appended after the supplied arguments in the same order.
from __future__ import annotations

import ast
import inspect
from typing import Callable, Dict, List, Optional

from .notation import Translated
from .predicates import infer_ctype

def _bind_omitted_defaults(name:str, raw_func:Callable, args:List[Translated],
                           call_codes:List[str], param_types:List[object],
                           node:ast.Call, type_map:Optional[Dict[str, str]]) -> List[object]:
    """Extend param_types with the omitted defaulted parameters' own types.

    The callee's translator pairs its tree's parameters with `param_types` by
    position, so a shortened list left the defaulted name unbound ("unknown
    name 's'", the K-11 shape). The monomorphization makes the defaulted value
    part of the signature -- a call site that spells the argument is a
    different monomorphized body under the same name rule as everything else.
    The defaults' own C literals are appended to `call_codes` in the same
    order (a python float renders with the device's float suffix).

    Returns the C literals in case the caller needs them separately; the
    parameters are refused when the helper declares no default to bind.
    """
    signature_parameters:object = inspect.signature(raw_func).parameters
    all_params:List[inspect.Parameter] = list(signature_parameters.values())
    omitted_types:List[object] = []
    omitted_codes:List[str] = []
    for position in range(len(args), len(all_params)):
        parameter:inspect.Parameter = all_params[position]
        if parameter.default is inspect.Parameter.empty:
            raise SyntaxError(
                f"the call of '{name}' omits '{parameter.name}' and the helper "
                f"declares no default")
        default_t:object = infer_ctype(parameter.default, type_map)
        omitted_types.append(default_t)
        value:object = parameter.default
        if default_t == "float":
            omitted_codes.append(f"{float(value)!r}f")
        elif default_t == "double":
            omitted_codes.append(f"{float(value)!r}")
        elif default_t == "bool":
            omitted_codes.append("1" if value else "0")
        else:
            omitted_codes.append(repr(value))
    head:int = len(args)
    param_types[head:head] = omitted_types
    call_codes[head:head] = omitted_codes
    return omitted_types
