"""HLS C++ kernel emission: the FPGA backend's render side.

HLS synthesizes a *plain C++ function*: the top (the name `v++ --syn.top` names) is the one
that takes the buffers and scalars, carries the interface directives and loops over the
work-item domain. The body the translator built is the one-work-item program; emitted as
a static helper function whose parameter names are the top's, the helper is called once
per work-item with ``_wi`` bound to the loop counter (``_work_item_id`` answers ``_wi``
under ``_hls_syntax``), so the per-work-item `return;` guards exit the helper -- the loop
simply moves to the next position.

The source is shared by every HLS toolchain: the spots where the dialects differ -- the
top function declaration, the interface directives, the pipeline directive -- are macro
calls (`HLS_KERNEL_TOP`, `HLS_IF_M_AXI`, `HLS_IF_AXILITE`, `HLS_IF_AXILITE_RETURN`,
`HLS_PIPELINE`) that the toolchain's dialect header defines (see
``pygpgpu/fpga/toolchains.py`` and ``dialect/vitis/hls_dialect.h``).
"""
from __future__ import annotations

from typing import List


class _HlsRenderMixin:

    def _hls_refuse(self, what:str, node:object)->None:
        """Refuse a GPU-only construct on the fpga backend by name."""
        self._error(
            f"{what} has no HLS implementation: the fpga backend runs the whole domain "
            f"as one serial loop in the synthesized circuit, so there is no thread grid "
            f"to synchronize or make an update atomic", node)

    def _hls_loop_bound(self)->str:
        """The expression bounding the HLS work loop over the whole domain.

        The body is translated as one work item; the HLS wrapper runs it once per position
        in the launch's domain, so the bound is the product of the magic-loop extents --
        each an extent parameter (`_out_shape0`) or a literal, which are exactly the
        values `work_size_dims` names. Without a magic loop (a gid-style body) there is
        no domain to loop over and the body runs once (`1`).
        """
        extents:List[str] = []
        for param_index, dim in self.work_size_dims:
            if param_index is None:
                extents.append(str(dim))
            elif dim >= 0:
                extents.append(self._shape_var(param_index, dim))
            else:
                extents.append(self._tail_var(param_index, -dim - 2))
        if not extents:
            return "1"
        return " * ".join(f"({extent})" for extent in extents)

    def _hls_parameter_names(self)->List[str]:
        """The kernel's declared parameters in order (the values the wrapper forwards)."""
        names:List[str] = []
        for declaration in self.parameter_declarations():
            tokens:List[str] = declaration.replace("*", " ").split()
            if tokens:
                names.append(tokens[-1])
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
        helper_body_lines:List[str] = list(self.lines)
        helper_body:str = self._render_body(helper_body_lines)
        helper:str = f"{helper_header}\n{{\n{helper_body}\n}}"

        lines:List[str] = []
        lines.append(f"HLS_KERNEL_TOP({c_name})({', '.join(params)})")
        lines.append("{")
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
        bound:str = self._hls_loop_bound()
        lines.append(f"for (int _wi = 0; _wi < {bound}; ++_wi)")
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


__all__ = ["_HlsRenderMixin"]
