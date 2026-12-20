"""HLS C++ kernel emission: the FPGA backend's render side.

HLS synthesizes a *plain C++ function*: the top (the name `v++ --syn.top` names) is the one
that takes the buffers and scalars, carries the interface directives and loops over the
work-item domain. The body the translator built is the one-work-item program; emitted as
a static helper function whose parameter names are the top's, the helper is called once
per work-item with ``_wi`` bound to the loop counter (``_work_item_id`` answers ``_wi``
under ``_hls_syntax``), so the per-work-item `return;` guards exit the helper -- the loop
simply moves to the next position.

The loop bound is one hidden trailing scalar parameter ``int _hls_count`` on every top
(declared last by ``parameter_declarations``). The host fills it per call with the product
of the magic loop's extents -- a `range(n)` bound, a literal count, an `ndindex` product,
a `@kernel(domain=...)` shape -- or with the launch bracket's total work-item count for a
gid-style body, so the renderer never has to synthesize extent parameters it does not
declare.

The source is shared by every HLS toolchain: the spots where the dialects differ -- the
top function declaration, the interface directives, the pipeline directive -- are macro
calls (`HLS_KERNEL_TOP`, `HLS_IF_M_AXI`, `HLS_IF_AXILITE`, `HLS_IF_AXILITE_RETURN`,
`HLS_PIPELINE`) that the toolchain's dialect header defines (see
``pygpgpu/fpga/toolchains.py`` and ``dialect/vitis/hls_dialect.h``).
"""
from __future__ import annotations

from typing import List

# The hidden trailing scalar every HLS top declares and the host appends last.
HLS_COUNT_PARAMETER: str = "_hls_count"


class _HlsRenderMixin:

    def _hls_refuse(self, what:str, node:object)->None:
        """Refuse a GPU-only construct on the fpga backend by name."""
        self._error(
            f"{what} has no HLS implementation: the fpga backend runs the whole domain "
            f"as one serial loop in the synthesized circuit, so there is no thread grid "
            f"to synchronize or make an update atomic", node)

    def _hls_trailing_params(self, params:List[str])->None:
        """Append the hidden `_hls_count` work-loop bound the HLS top declares last."""
        if self._hls_syntax:
            params.append(f"int {HLS_COUNT_PARAMETER}")

    def _hls_check_scalar(self, t:object, name:str)->None:
        """Refuse a by-value composite top-level scalar under `_hls_syntax`."""
        if self._hls_syntax:
            refuse_hls_composite_scalar(t, name)

    def _hls_random_entry_lines(self)->List[str]:
        """The random state a drawing kernel declares in its work-item helper.

        The HLS helper is called once per work item, so the state lives there and is
        seeded from the launch seed and `_wi` (the generic `random_entry_lines` asks
        `emit_index`, which answers `_wi` for the HLS backend). It must sit inside the
        helper, where `_wi` is in scope -- not in the top function.
        """
        return self.random_entry_lines()

    def _hls_parameter_names(self)->List[str]:
        """The kernel's declared parameters in order (the values the wrapper forwards)."""
        names:List[str] = []
        for declaration in self.parameter_declarations():
            tokens:List[str] = declaration.replace("*", " ").split()
            if tokens:
                names.append(tokens[-1])
        return names

    def _hls_structure_parameters(self)->List[str]:
        """The top parameters that point at a user structure (for `HLS_DATA_PACK`).

        A structure pointer is a buffer of records; Vitis packs each member to the AXI
        word width unless the dialect is told otherwise, while the host layout is the
        packed dtype. `HLS_DATA_PACK` is the dialect's hook for that (an empty macro on
        plain C++, a `DATA_PACK` pragma on Vitis), and it names the parameter.
        """
        from .. import structs as _structs_module  # noqa: PLC0415

        names:List[str] = []
        outer_names:set = set(self.outer_vars) | set(self.host_values) | set(self.host_scalars)
        for name, t in self.params:
            if name in outer_names or not is_ptr_type(t):
                continue
            candidate:object = t[1]
            if isinstance(candidate, str) and _structs_module.dtype_for(candidate) is not None:
                names.append(name)
        return names

    def _render_hls_kernel(self, c_name:str)->str:
        """One HLS C++ kernel function: the directives, the top function and the work loop."""
        params:List[str] = self.parameter_declarations()
        param_names:List[str] = self._hls_parameter_names()
        # A helper might also hold helpers; keep the work-item body as its own function.
        # `_wi` is the work-item position: passed in as a parameter (the HLS work loop's
        # counter), so a helper declared as a plain function has it in scope.
        work_item_name:str = f"{c_name}_wi"
        helper_params:List[str] = list(params) + ["const int _wi"]
        helper_header:str = (f"static void {work_item_name}({', '.join(helper_params)})")
        helper_body_lines:List[str] = list(self._hls_random_entry_lines()) + list(self.lines)
        helper_body:str = self._render_body(helper_body_lines)
        helper:str = f"{helper_header}\n{{\n{helper_body}\n}}"

        lines:List[str] = []
        lines.append(f"HLS_KERNEL_TOP({c_name})({', '.join(params)})")
        lines.append("{")
        # Structure parameters carry the dialect's packing directive before the interface
        # directives, so Vitis packs the record members the way the host layout does.
        for structure_param in self._hls_structure_parameters():
            lines.append(f"HLS_DATA_PACK({structure_param})")
        # Interface directives: every buffer is an AXI master port (`m_axi`), every scalar
        # an AXI-Lite control register, and `return` the control handshake -- the shape
        # Vitis links into a kernel that XRT drives. Each is a macro so the directive's
        # spelling belongs to the toolchain's dialect header, not to this source.
        bundle_index:int = 0
        for declaration, name in zip(params, param_names):
            base:str = declaration.rsplit(name, 1)[0].rstrip()
            if base.endswith("*"):
                lines.append(f"HLS_IF_M_AXI({name}, gmem{bundle_index})")
                bundle_index += 1
            else:
                lines.append(f"HLS_IF_AXILITE({name})")
        lines.append("HLS_IF_AXILITE_RETURN()")
        lines.append(f"for (int _wi = 0; _wi < {HLS_COUNT_PARAMETER}; ++_wi)")
        lines.append("{")
        lines.append("HLS_PIPELINE(1)")
        forward:str = ", ".join(param_names + ["_wi"])
        lines.append(f"    {work_item_name}({forward});")
        lines.append("}")
        lines.append("}")
        # One definition per kernel: the piece is the helper followed by the top. The
        # source-file merge keys a definition by its first signature line, and the
        # helper's line is not the top's, so the two travel as one piece here (the
        # helper has no identity of its own otherwise and a re-merge would duplicate the
        # top -- the second copy of the top is what "already been defined" reports).
        return f"{helper}\n\n" + "\n".join(lines)


def is_ptr_type(t:object)->bool:
    """Whether a translator type is the `("*", base)` pointer marker."""
    return isinstance(t, tuple) and len(t) == 2 and t[0] == "*"


def hls_scalar_type(t:str)->str:
    """The C++ spelling of one internal scalar type name under `_hls_syntax`.

    HLS C++ is C++14, so the OpenCL scalar aliases (`uchar`, `ushort`, `uint`, `ulong`)
    map to the full C forms exactly as CUDA does; `half` has no HLS type and is refused
    by name pointing at float32.
    """
    from .notation import _CUDA_TYPE_NAMES  # noqa: PLC0415

    if t == "half":
        raise SyntaxError(
            "fp16 (np.float16 / half) is not supported on the fpga backend: the "
            "HLS dialect has no half type, so use np.float32 instead") from None
    return _CUDA_TYPE_NAMES.get(t, t)


def refuse_hls_composite_scalar(t:object, name:str)->None:
    """Refuse a by-value complex/quaternion top-level scalar on HLS.

    Vitis HLS does not accept a composite value as an `s_axilite` top-level parameter:
    the generated `c64 value` / `quatf value` argument has no register mapping. The
    pointer form (an array parameter) is fine and is what the message points at.
    """
    if isinstance(t, str) and t in ("c64", "c128", "quatf", "quatd"):
        raise SyntaxError(
            f"the {t} scalar parameter '{name}' is passed by value, which the fpga "
            f"backend cannot map onto an AXI-Lite register: pass a one-element array "
            f"of {t} instead (for example np.zeros(1, dtype=...))") from None


__all__ = ["HLS_COUNT_PARAMETER", "_HlsRenderMixin"]
