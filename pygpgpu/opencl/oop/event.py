from __future__ import annotations

from .clobject import CLObject
from ctypes import pointer, c_void_p
import threading
from typing import Dict, Optional, Callable, List, TYPE_CHECKING, Union, Set
from typing_extensions import override

from ..driver import (
    CL,
    cl_event,
    IntEnum,
    CLInfo,
    cl_event_info,
    cl_int,
    cl_command_execution_status,
    CL_EVENT_NOTIFY_CALLBACK,
    ptr_cl_event,
    ErrorCode
)

from ...futures import Future

if TYPE_CHECKING:
    from .context import Context


class Event(CLObject):

    __retained_events:Set[Event] = set()

    def __init__(self, context:Context, event_id:Optional[cl_event]=None, func:Optional[CL.Func]=None):
        error_code = cl_int(0)
        self._context:Context = context
        self._is_user_event:bool = False
        self._func:Optional[CL.Func] = func
        if not event_id:
            event_id = CL.clCreateUserEvent(context.id, pointer(error_code))
            self._is_user_event:bool = True

        CLObject.__init__(self, event_id)
        # Resolved through CLObject._callback_targets rather than py_object(self),
        # which would make this object reference itself and only be freed by the
        # cyclic collector (see CLObject._callback_data).
        self._user_data = self._callback_data()
        Event.__retained_events.add(self)

        self.on_status_changed_callbacks:List[Callable[[Event, Union[cl_command_execution_status, ErrorCode]], None]] = []
        self.on_submitted_callbacks:List[Callable[[Event], None]] = []
        self.on_completed_callbacks:List[Callable[[Event, ErrorCode], None]] = []
        self.on_started_callbacks:List[Callable[[Event], None]] = []
        # Guards the completed-callback list. Two threads can reach the same completion --
        # the driver's callback thread and the launching thread, which drains what is left
        # after its wait so the synchronous contract holds (see `drain_completed`) -- and
        # the list has to be handed to exactly one of them.
        self._completed_lock:threading.Lock = threading.Lock()

        CL.clSetEventCallback(self.id, cl_command_execution_status.CL_SUBMITTED, Event._pfn_notify, self._user_data)
        CL.clSetEventCallback(self.id, cl_command_execution_status.CL_RUNNING, Event._pfn_notify, self._user_data)
        CL.clSetEventCallback(self.id, cl_command_execution_status.CL_COMPLETE, Event._pfn_notify, self._user_data)

        if self.finished:
            try:
                Event.__retained_events.remove(self)
            except:
                pass

    def wait(events:Union[Event, List[Event]])->None:
        if isinstance(events, Event):
            events = [events]

        if not events:
            return

        CL.clWaitForEvents(len(events), Event.events_ptr(events))
        error_messages:List[str] = []
        for event in events:
            if event.status not in [cl_command_execution_status.CL_COMPLETE, ErrorCode.CL_SUCCESS]:
                error_messages.append(event.error_message)

        if error_messages:
            raise RuntimeError("\n\n".join(error_messages))

    @staticmethod
    def events_ptr(events:List[Event])->ptr_cl_event:
        if len(events) == 0:
            return None
        else:
            return (cl_event * len(events))(*[event.id for event in events])

    @staticmethod
    def create_future(events:List[Event])->Future:
        future = Future()
        error_messages:List[str] = []
        copied_events:List[Event] = events.copy()

        def on_completed(event:Event, error_code:ErrorCode):
            copied_events.remove(event)
            if error_code != ErrorCode.CL_SUCCESS:
                error_messages.append(event.error_message)

            if not copied_events:
                # Runs on a driver thread; the future is a
                # `pygpgpu.futures.Future`, whose await half schedules this
                # completion onto the awaiting loop itself.
                if not error_messages:
                    future.set_result(None)
                else:
                    future.set_exception(RuntimeError("\n\n".join(error_messages)))

        if not events:
            future.set_result(None)
        else:
            for i in range(len(events)-1, -1, -1):
                event = events[i]
                if event.finished:
                    on_completed(event, event.status)
                else:
                    event.on_completed_callbacks.append(on_completed)

        return future

    def _run_completed(self, error_code:Union[cl_command_execution_status, ErrorCode])->None:
        """Run every completion callback still pending, exactly once, on this thread.

        Whoever takes the list runs it; the other thread finds it empty. That matters
        because a callback that ran twice was how a read-back copied a pooled buffer a
        LATER launch had already claimed and uploaded: the driver's callback thread ran
        the copy and released the buffer, the pool handed it to another thread, and the
        launching thread's own drain then copied the other launch's bytes into the
        caller's array (a wrong answer on a call that returned normally).

        The loop re-checks the list because a callback may append to it while it runs --
        a read-back that triggers another release -- and every registered callback still
        has to run exactly once per completion.
        """
        while True:
            with self._completed_lock:
                pending:List[Callable[[Event, ErrorCode], None]] = self.on_completed_callbacks
                if not pending:
                    return
                self.on_completed_callbacks = []
            for on_completed in pending:
                on_completed(self, error_code)

    def drain_completed(self)->None:
        """Run the completion callbacks still pending, on the CALLING thread.

        The driver's callbacks are not ordered against `clFinish` or `clWaitForEvents`:
        both answer when the COMMANDS complete, while the python callbacks can still be
        queued on the driver's thread. A launching thread calls this after its waits so
        the synchronous contract is real -- by the time the call answers, every copy has
        landed AND every pooled buffer this launch claimed has been returned to the pool
        here, not on a driver thread the next caller cannot see.
        """
        self._run_completed(self.status)

    @property
    def context(self)->Context:
        return self._context

    @property
    def status(self)->Union[cl_command_execution_status, ErrorCode]:
        status = self.command_execution_status
        if status > 0:
            return cl_command_execution_status(status)
        else:
            return ErrorCode(status)
    
    @status.setter
    def status(self, status:cl_command_execution_status)->None:
        if not self._is_user_event:
            raise RuntimeError("cannot set status of a non-user event")
        
        CL.clSetUserEventStatus(self.id, status)

    @property
    def finished(self)->bool:
        # only CL_COMPLETE counts as finished; a failed status query (ErrorCode) does not mean the event ended,
        # otherwise the synchronous callback path would be taken by mistake and copy dirty data before the event truly completes
        return (self.status == cl_command_execution_status.CL_COMPLETE)

    @property
    def func(self)->CL.Func:
        return self._func
    
    @property
    def error_message(self)->str:
        error_code = self.status
        if error_code < 0:
            if self._func is not None:
                return f"{error_code}:\n" + CLInfo.func_signatures[self._func.__name__]["errors"][error_code]
            else:
                return str(error_code)
        else:
            return ""

    @CL_EVENT_NOTIFY_CALLBACK
    def _pfn_notify(event_id:cl_event, event_command_status:cl_int, user_data:c_void_p):
        if event_command_status > 0:
            status = cl_command_execution_status(event_command_status)
        else:
            status = ErrorCode(event_command_status)
        
        self:Event = CLObject._from_callback(user_data)
        if self is None or not isinstance(self, Event):
            # The wrapper was collected while the callback was still queued, or the
            # user data did not resolve to an Event; nothing to notify.
            return
        
        for on_status_changed in self.on_status_changed_callbacks:
            on_status_changed(self, status)

        if status == cl_command_execution_status.CL_RUNNING:
            for on_started in self.on_started_callbacks:
                on_started(self)
        elif status == cl_command_execution_status.CL_SUBMITTED:
            for on_submitted in self.on_submitted_callbacks:
                on_submitted(self)
        else:
            if event_command_status > 0:
                error_code = ErrorCode.CL_SUCCESS
            else:
                error_code = status

            # Every callback runs exactly once whichever thread gets here first: the
            # driver's, or the launching thread's own drain after its wait (see
            # `_run_completed`).
            self._run_completed(error_code)

        if (status == cl_command_execution_status.CL_COMPLETE or isinstance(status, ErrorCode)) and self in Event.__retained_events:
            Event.__retained_events.remove(self)

    @override
    @staticmethod
    def _prefix()->str:
        return "CL_EVENT"

    @override
    @staticmethod
    def _get_info_func()->object:
        return CL.clGetEventInfo

    @override
    @staticmethod
    def _info_types_map()->Dict[IntEnum, type]|None:
        return CLInfo.event_info_types

    @override
    @staticmethod
    def _info_enum()->type|None:
        return cl_event_info

    @override
    @staticmethod
    def _release_func():        
        return CL.clReleaseEvent
