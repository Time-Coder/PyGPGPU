"""The device-driver binding machinery the backends' driver modules share.

Five drivers -- CUDA, NVRTC, HIP, OpenCL, Metal -- carry the same load-bearing
arrangement: a background thread initializes the runtime when the backend package is
imported, every driver call waits for that initialization through its ``Func`` wrapper,
and a load failure is recorded (``last_init_error``) instead of raised, so
``import pygpgpu.<backend>`` succeeds on a machine without the runtime and the failure
surfaces at the first real call. This module holds the pieces of that arrangement that
are identical across those modules, so a fix reaches all of them at once (the HIP
driver's error message names the failing call; its siblings' did not, purely because
the code was pasted five times).

What stays per backend is everything that genuinely differs: the DLL discovery (CUDA's
SONAME probe, HIP's ROCm-root search, NVRTC's nvcc-relative glob), the signature table,
the error-code conversion (an enum wrap for CUDA/NVRTC, a plain int for HIP), the
error-message production (a static table, or HIP's runtime query), the
``errcode_ret`` out-parameter convention, and the preheat call. The contract's rules
are in AGENTS.md: ``init()`` never raises, is never called synchronously, and the two
hooks it starts are private.
"""
from __future__ import annotations

import threading
from ctypes import Array, addressof, _Pointer
from typing import Callable, Dict, Optional, Tuple


def make_init_hooks(init_callable:Callable[[], None], thread_name:str
                    )->"tuple[Callable[[], None], Callable[[], None]]":
    """The background-initialization hooks one driver module publishes.

    ``(start_init, wait_ready)``, spelled once instead of five times. ``start_init``
    runs ``init_callable`` on a named daemon-less thread the first time it is called
    and returns at once (idempotent under a lock); ``wait_ready`` blocks on the one
    event the thread sets in a ``finally`` -- so a failed initialization also releases
    the waiters, whose next real call fails with the driver's own error. Both are
    private to the driver module that binds them: the backend package starts the
    thread at import, and a caller never asks for the initialization or waits for it
    explicitly.
    """
    done = threading.Event()
    state:Dict[str, Optional[threading.Thread]] = {"thread": None}
    lock = threading.Lock()

    def start_init() -> None:
        with lock:
            if state["thread"] is not None:
                return

            def run() -> None:
                try:
                    init_callable()
                finally:
                    done.set()

            thread = threading.Thread(target=run, name=thread_name)
            state["thread"] = thread
            thread.start()

    def wait_ready() -> None:
        done.wait()

    return start_init, wait_ready


def pre_bind_entry_points(dll_provider:Callable[[], object],
                          func_signatures:Dict[str, Dict[str, object]]
                          )->Optional[BaseException]:
    """Bind every entry point's argument and return types, once, at initialization.

    Takes the dll *provider* rather than a loaded handle, so the DLL-load failure a
    machine without the runtime hits lands inside this try -- the same exception the
    hand-written drivers used to catch. A missing runtime must not fail the import:
    the entries are bound lazily anyway (``Func.__call__`` loads them on first use),
    so a load failure here only means "nothing to pre-bind". The error is answered for
    the driver module to record in its ``last_init_error`` (diagnostic only -- nothing
    here can make a broken runtime look usable).
    """
    try:
        dll = dll_provider()
        for func_name, func_info in func_signatures.items():
            if "dll_func" in func_info:
                continue
            bind_entry_point(dll, func_name, func_info)
        return None
    except BaseException as error:
        return error


def bind_entry_point(dll:object, name:str, func_info:Dict[str, object])->object:
    """One entry point's first-use binding: ``argtypes``/``restype`` onto the CDLL function."""
    if "dll_func" in func_info:
        return func_info["dll_func"]

    func = getattr(dll, name)
    func.argtypes = list(func_info["args"].values())
    func.restype = func_info["restype"]
    func_info["dll_func"] = func
    return func


def resolve_call_arguments(args:Tuple[object, ...], kwargs:Dict[str, object],
                           func_info:Dict[str, object]
                           )->"tuple[Tuple[object, ...], Optional[list]]":
    """Fold keyword arguments into their positional places for the C call.

    The signature tables name every parameter in order, so a caller may pass trailing
    arguments by keyword; the C function wants them positional. Answers the positional
    argument tuple and the parameter-name list (``None`` when no keyword fold
    happened -- the ``errcode_ret`` convention needs the names only then).
    """
    current_n_args:int = len(args)
    target_n_args:int = len(func_info["args"])
    if current_n_args >= target_n_args:
        return args, None

    args_names = list(func_info["args"].keys())
    filled = list(args)
    for i in range(current_n_args, target_n_args):
        filled.append(kwargs[args_names[i]])
    return tuple(filled), args_names


def describe_ctypes_type(tp:object)->str:
    """A ctypes class or instance's readable C spelling, for the call trace."""
    name = tp.__name__ if isinstance(tp, type) else type(tp).__name__

    name_map = {
        'c_char': 'char',
        'c_wchar': 'wchar',
        'c_byte': 'char',
        'c_ubyte': 'uchar',
        'c_short': 'short',
        'c_ushort': 'ushort',
        'c_int': 'int',
        'c_uint': 'uint',
        'c_long': 'long',
        'c_ulong': 'ulong',
        'c_longlong': 'int64_t',
        'c_ulonglong': 'uint64_t',
        'c_float': 'float',
        'c_double': 'double',
        'c_bool': 'bool',
        'c_void_p': 'void*',
        'c_char_p': 'char*',
        'LP_c_ubyte': 'uchar*'
    }
    return name_map.get(name, "void*")


def describe_ctypes_arg(arg:object)->str:
    """One call argument as the trace prints it: typed pointer, array, value, or NULL."""
    if type(arg).__name__ == 'CArgObject':
        obj = arg._obj
        type_name = describe_ctypes_type(obj)
        addr = addressof(obj)
        return f"({type_name}*)(0x{addr:x})"

    if isinstance(arg, _Pointer):
        pointed_type = arg._type_
        type_name = describe_ctypes_type(pointed_type)
        addr = addressof(arg.contents) if arg else 0
        return f"({type_name}*)(0x{addr:x})"

    if isinstance(arg, Array):
        elem_type = arg._type_
        elem_type_name = describe_ctypes_type(elem_type)
        length = len(arg)
        addr = addressof(arg)
        return f"({elem_type_name}[{length}])(0x{addr:x})"

    if hasattr(arg, 'value'):
        return str(arg.value)

    if arg is None:
        return "NULL"

    return str(arg)


def call_trace(name:str, args:Tuple[object, ...], kwargs:Dict[str, object])->str:
    """The full ``name(a, b)`` line the verbose call trace prints."""
    parts = [describe_ctypes_arg(arg) for arg in args]
    parts.extend(f"{key}={describe_ctypes_arg(value)}" for key, value in kwargs.items())
    return name + "(" + ", ".join(parts) + ")"


class DriverMetaBase(type):
    """The metaclass plumbing a ctypes driver's registry shares.

    One lazily loaded DLL handle and one ``name -> Func`` map per driver, with unknown
    attribute reads resolving into cached ``Func`` wrappers. ``last_init_error`` is
    the recorded load failure -- diagnostic only; every real call re-raises whatever
    the driver itself raises. A backend's metaclass subclasses this and supplies its
    own ``dll()`` (each backend's DLL discovery is genuinely different) and ``Func``;
    the two storages are per-subclass because each backend assigns its own in its
    class body.
    """

    _dll_cache:Optional[object] = None
    _func_map:Dict[str, Callable] = {}
    last_init_error:Optional[BaseException] = None
    # The signature table the driver's `Func.__call__` reads. `__getattr__` consults it
    # before handing a `Func` out, so `hasattr(CUDA, "cuInit")` answers from the same
    # table the call would -- and a misspelled symbol refuses at the attribute read
    # with the driver named, instead of creating a Func that fails at the CALL with a
    # bare `KeyError: '<name>'` and no explanation.
    _signature_table:Optional[Dict[str, Dict[str, object]]] = None

    def __getattr__(cls, name:str)->Callable:
        if name.startswith("_"):
            raise AttributeError(
                f"{cls.__name__} has no private attribute {name!r}")
        if cls._signature_table is not None and name not in cls._signature_table:
            raise AttributeError(
                f"{cls.__name__} has no driver entry point {name!r}")
        if name not in cls._func_map:
            cls._func_map[name] = cls.Func(name)
        return cls._func_map[name]
