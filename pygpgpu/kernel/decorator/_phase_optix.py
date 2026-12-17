"""Launching a traced kernel as an OptiX raygen program.

The compilation produces both the ordinary CUDA ``__global__`` kernel (the linear
traversal, and the fallback for an argument shape OptiX cannot bind) and, when OptiX was
usable, a raygen program that runs ``trace`` on the RT cores. The launch chooses the
OptiX path per call from the supplied values, and drives it on a worker for ``launch()``
so the caller never blocks on the GPU.
"""
from __future__ import annotations

import concurrent.futures
from typing import Tuple

from ...futures import Future


# One shared pool for non-blocking OptiX launches: a launch is a blocking driver call on
# the worker that owns the context, and the host tail settles on the same worker.
_OPTIX_WORKERS: concurrent.futures.ThreadPoolExecutor = (
    concurrent.futures.ThreadPoolExecutor(
        max_workers=4, thread_name_prefix="pygpgpu-optix"))


class _OptixLaunchMixin:

    @staticmethod
    def _optix_plan_enabled(plan: object) -> bool:
        meta = plan.launch_meta
        return isinstance(meta, dict) and bool(meta.get("optix_enabled"))

    @staticmethod
    def _optix_supported(plan: object, phase_index: int = 0,
                         launch_args: object = None) -> bool:
        from ...rt import optix_kernel as _optix_kernel
        usable, reason = _optix_kernel.supports_launch_reason(
            plan, phase_index, launch_args)  # type: ignore[arg-type]
        if not usable:
            meta = getattr(plan, "launch_meta", None)
            if isinstance(meta, dict):
                meta["optix_reason"] = reason or meta.get("optix_reason", "")
        return usable

    @staticmethod
    def _launch_optix(plan: object, phase_index: int = 0,
                      launch_args: object = None) -> None:
        from ...rt import optix_kernel as _optix_kernel
        _optix_kernel.launch(plan, phase_index, launch_args)  # type: ignore[arg-type]

    def _launch_optix_async(self, plan: object, args: Tuple[object, ...],
                            instance: object) -> object:
        """Run the OptiX launch on a worker and settle the tail once it completes."""
        future: Future = Future()

        def work() -> None:
            try:
                context = getattr(plan.device_obj, "default_context", None)
                if context is not None:
                    context.make_current()
                self._launch_optix(plan)
            except BaseException as error:  # noqa: BLE001 - delivered through the future
                if not future.done():
                    future.set_exception(error)
            else:
                if not future.done():
                    future.set_result(None)

        _OPTIX_WORKERS.submit(work)
        plan.future = future
        plan.tail_statements = list(
            plan.launch_meta.get("body_tail")
            or plan.launch_meta.get("phase_tail") or [])
        has_object_writes = bool(plan.object_binding.written)
        has_print_records = bool(getattr(plan, "_metal_print_records", None))
        if not plan.tail_statements and not plan.outer_state["writable"] \
                and not plan.return_state and not has_object_writes \
                and not has_print_records \
                and getattr(plan, "receiver_write_back", None) is None:
            return future
        return self._with_tail(
            future, plan.tail_statements, args, instance,
            plan.carried_slots, plan.gap_slots, plan.created_objects, plan.outer_state,
            plan.outer_writable, plan.return_state, plan.returns, plan.full, plan.created,
            object_binding=plan.object_binding, print_drain=None)


__all__ = ["_OptixLaunchMixin"]
