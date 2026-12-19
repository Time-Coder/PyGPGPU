from __future__ import annotations
from typing import (
    Optional,
    Tuple,
)

from .launch_plan import ANSWERED, LaunchPlan
from ._phase1 import _PrepareLaunchMixin
from ._phase2 import _BuildLaunchMixin
from ._phase3 import _RunLaunchMixin
from ._phase_async import _PhaseAsyncMixin
from ._phase_optix import _OptixLaunchMixin
from ._build_phase_args import _BuildPhaseArgsMixin
from .. import tape_hook


class _PykernelInvokeMixin(
        _PrepareLaunchMixin, _BuildLaunchMixin, _RunLaunchMixin,
        _PhaseAsyncMixin, _OptixLaunchMixin, _BuildPhaseArgsMixin):


    def _invoke_inner(self, instance:object, args:Tuple[object, ...],
                      backend_sel:Optional[str], device_sel:Optional[str],
                      global_size:Optional[Tuple[int, ...]], local_size:Optional[Tuple[int, ...]],
                      launch:str = "call")->object:
        """One launch, in three phases.

        The phases share their state through `plan`, a plain namespace: the first
        decides which kernel runs, the second packs the values the launch carries, and
        the third runs the phases and settles the result.
        """
        plan:object = LaunchPlan()
        answered:object = self._prepare_launch(plan, instance, args, backend_sel,
                                            device_sel, global_size, local_size, launch)
        if answered is ANSWERED:
            # the interpreter backend answers the call from the first phase
            return plan.result
        self._build_launch(plan, instance, args, backend_sel, device_sel,
                          global_size, local_size, launch)
        result:object = self._run_launch(plan, instance, args, backend_sel, device_sel,
                            global_size, local_size, launch)
        self._commit_scene_reconciliation(plan, result, launch)
        # A tape records kernel launches only -- never device operations -- and the hook
        # is a two-line module so a plain launch pays one None check, not an import.
        # The instance rides with the record: a method kernel's adjoint keeps the
        # origin's signature, so its backward launch needs the receiver.
        tape_hook.record(self, args, {}, instance)
        return result

    @staticmethod
    def _commit_scene_reconciliation(plan:object, result:object, launch:str)->None:
        """Adopt scene state and clear primitive dirty flags after a successful launch.

        A synchronous launch commits here; a non-blocking launch commits when its future
        settles without an exception, so a failed translation, compile or device build
        keeps ``dirty`` set and the next call rebuilds.
        """
        from ...futures import Future
        from .rt_scene import commit_scene_states

        pending = getattr(plan, "scene_pending", None)
        if not isinstance(pending, list) or not pending:
            return
        if launch == "launch" and isinstance(result, Future):
            def done(future: Future) -> None:
                try:
                    if future.cancelled() or future.exception() is not None:
                        return
                except BaseException:  # noqa: BLE001 - a cancelled future has no result
                    return
                commit_scene_states(pending)

            result.add_done_callback(done)
            return
        commit_scene_states(pending)
