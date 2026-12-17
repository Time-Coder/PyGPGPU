"""A minimal Objective-C runtime bridge, bound with ctypes from libobjc.

The Metal backend drives the Metal.framework device API, which is an
Objective-C API: objects are reached by sending messages (`objc_msgSend`)
rather than by calling C functions. This module holds the ctypes plumbing for
that -- loading libobjc, registering selectors, and sending messages -- so the
rest of the backend reads like the CUDA/HIP/OpenCL drivers read.

The bridge loads lazily: nothing here touches libobjc until `load()` is called,
and `load()` is only called from the backend's background init thread (see
metal.py). On a machine without libobjc the load fails with the CDLL OSError,
which the init contract records instead of raising at import.
"""
from __future__ import annotations

from typing import Any, Callable, Optional
from threading import Lock
from ctypes import (CDLL, CFUNCTYPE, Structure, c_bool, c_char_p, c_double,
                    c_size_t, c_void_p)

# The path is the macOS default; a nonstandard install is reached through
# ctypes.util.find_library, tried once when the default does not exist.
OBJC_PATH = "/usr/lib/libobjc.dylib"  # type: str


class ObjC:
    """The libobjc primitives, loaded once and reused by every message send.

    All attributes are None until `load()` succeeds.

    **A message send is serialized, and it has to be.** `objc_msgSend` is variadic in
    C, so ctypes needs the called method's own signature set on the shared function
    object before every call (`msg.argtypes`, `msg.restype`). Those are properties of
    ONE object used by every send, so two threads readying different signatures at the
    same time can hand the wrong one to `objc_msgSend` -- which is undefined behaviour
    at the ABI level, not a python exception. The launch path has no lock of its own
    (a Metal command queue is thread-safe at the framework level), so the serialization
    belongs here, where the shared state is.

    **One message is the exception, and it is the only one that blocks for a kernel.**
    `send` holds the lock across the call, which is right for a message that answers in
    microseconds and wrong for `-waitUntilCompleted`: that one blocks until the device
    has finished, so holding the lock would put every other thread's sends behind the
    GPU -- another launch's `commit`, another blocking call's binding, and the
    completion poller's `status` read. `wait_until_completed` binds it once, with its
    own fixed signature, so the callable is immutable and needs no lock; two threads
    waiting on different command buffers do not interact. Keeping the lock off that one
    message is what makes two blocking launches on two threads overlap.
    """

    lib:CDLL|None = None
    # Why the bridge is unusable on this host, when it is: a non-Apple machine can
    # LOAD a library called libobjc (GNUstep's, on Linux) that has none of Apple's
    # runtime symbols, and `lib.objc_msgSend` then raised `AttributeError: <path>:
    # undefined symbol: objc_msgSend` out of the background init -- an error about a
    # symbol, when the real fact is "this machine has no Metal". The load records
    # that reason here and answers None; `available()` is what callers ask.
    unavailable_reason:Optional[str] = None

    # Serializes the signature set-up and the send that follows it.
    _send_lock:Lock = Lock()

    # `-waitUntilCompleted`, bound once in `load()` with a fixed signature (see the
    # class docstring). None until the bridge loads. The object is a ctypes function
    # pointer, which `ctypes` exports no type for; the annotation names the only thing
    # this code does with it -- call it with (command buffer, selector).
    _wait_callable:Optional[Callable[[int, int], None]] = None

    @staticmethod
    def available()->bool:
        """Whether the bridge is usable here: Apple's runtime symbols are present.

        False on a machine without Apple's libobjc, and False before `load()` has run
        (a caller that needs the bridge calls `load()` first). This is the question a
        *test selector* asks; the failure itself is recorded, never raised, so a
        device selector surfaces one readable message instead of a symbol error.
        """
        return ObjC.lib is not None

    @staticmethod
    def load()->Optional[CDLL]:
        """Load libobjc once and bind the primitives the bridge needs.

        Answers None when this host has no usable Apple runtime, with
        `unavailable_reason` saying why. Loading a library *named* libobjc is not the
        same as having Apple's: GNUstep ships a `libobjc.so` on Linux that lacks
        `objc_msgSend` and the rest, so binding a symbol is the honest test and a
        missing one turns into "unavailable", not an `AttributeError` from the
        background init thread.
        """
        if ObjC.lib is not None:
            return ObjC.lib
        if ObjC.unavailable_reason is not None:
            return None
        global OBJC_PATH
        import os
        if not os.path.exists(OBJC_PATH):
            import ctypes.util
            found = ctypes.util.find_library("objc")
            if found:
                OBJC_PATH = found
        try:
            lib = CDLL(OBJC_PATH)
        except OSError as error:
            ObjC.unavailable_reason = f"cannot load {OBJC_PATH}: {error}"
            return None

        try:
            lib.objc_getClass.argtypes = [c_char_p]
            lib.objc_getClass.restype = c_void_p
            lib.sel_registerName.argtypes = [c_char_p]
            lib.sel_registerName.restype = c_void_p
            # objc_msgSend is called with per-call argtypes/restype set by `send`,
            # because its real signature is the callee's -- that is what a message
            # send means. The platform ABI places it correctly for ctypes calls.
            lib.objc_msgSend.restype = c_void_p
            lib.objc_retain.argtypes = [c_void_p]
            lib.objc_retain.restype = c_void_p
            lib.objc_release.argtypes = [c_void_p]
            lib.objc_release.restype = None
            lib.object_getClassName.argtypes = [c_void_p]
            lib.object_getClassName.restype = c_char_p
            lib.object_isClass.argtypes = [c_void_p]
            lib.object_isClass.restype = c_bool

            # `-waitUntilCompleted` gets its own callable: one fixed signature, built
            # once and never mutated, so it can run without `_send_lock` -- it blocks for
            # the whole kernel, and holding the lock there would serialize every other
            # thread's sends behind the GPU (see the class docstring). It is a separate
            # binding of the same symbol, not a re-signature of `lib.objc_msgSend`, so
            # nothing here depends on what `send` last set.
            ObjC._wait_callable = CFUNCTYPE(None, c_void_p, c_void_p)(
                ("objc_msgSend", lib))
        except AttributeError as error:
            # A library named libobjc without Apple's runtime: GNUstep's on Linux.
            ObjC.unavailable_reason = (
                f"{OBJC_PATH} is not Apple's Objective-C runtime ({error})")
            return None

        ObjC.lib = lib
        return lib

    @staticmethod
    def class_(name:str)->int:
        """Look an Objective-C class up by name (0 when absent)."""
        return ObjC.lib.objc_getClass(name.encode("ascii"))

    @staticmethod
    def sel(name:str)->int:
        """Register (or look up) a selector; SEL values are interned strings."""
        return ObjC.lib.sel_registerName(name.encode("ascii"))

    @staticmethod
    # The result is whatever `restype` names, and `restype` is a runtime argument to
    # a ctypes call, so no annotation can be more specific than this one.
    def send(obj:int, sel_name:str, argtypes:tuple = (), restype = c_void_p,
             *args)->Any:
        """Send one message: `[obj sel_name: ...args]`.

        `argtypes`/`restype` describe the CALLED method's signature, set per
        call -- objc_msgSend is variadic in C but every message has one real
        signature, and ctypes needs it spelled to pass the value correctly.
        """
        lib = ObjC.lib
        msg = lib.objc_msgSend
        # The signature belongs to the shared function object, so it is set and used
        # under the lock: a concurrent send with a different signature would otherwise
        # call `objc_msgSend` with the other call's argument layout.
        with ObjC._send_lock:
            msg.restype = restype
            msg.argtypes = [c_void_p, c_void_p, *argtypes]
            return msg(obj, ObjC.sel(sel_name), *args)

    @staticmethod
    def retain(obj:int)->int:
        """Take ownership of a +0 (autoreleased) reference at the python boundary."""
        return ObjC.lib.objc_retain(obj)

    @staticmethod
    def release(obj:int)->None:
        ObjC.lib.objc_release(obj)

    @staticmethod
    def wait_until_completed(command_buffer:int)->None:
        """Block until the command buffer finishes, WITHOUT the send lock.

        This is the one message that must not travel through `send`: it runs for the
        kernel's whole duration, and `send` holds `_send_lock` across the call (the
        signature lives on the shared `objc_msgSend` function object). Holding it
        there would put every other thread's sends behind the GPU -- another
        launch's `commit`, another blocking call's bindings, and the completion
        poller's `status` read -- so two blocking launches on two threads would
        serialize on the lock instead of overlapping on their queues.

        The callable is built in `load()` with a fixed signature and is never
        mutated, so it needs no lock: several threads waiting on different command
        buffers do not interact.
        """
        wait:Optional[Callable[[int, int], None]] = ObjC._wait_callable
        if wait is None:
            raise RuntimeError(
                "the Objective-C bridge is not loaded; ObjC.load() runs first")
        wait(command_buffer, ObjC.sel("waitUntilCompleted"))

    @staticmethod
    def class_name(obj:int)->str:
        return ObjC.lib.object_getClassName(obj).decode("ascii")

    @staticmethod
    def send_int(obj:int, sel_name:str)->int:
        """Send a message whose result is an integer (NSUInteger / NSInteger).

        The result type is `c_size_t`, not `c_ulong`: `NSUInteger` is pointer-sized,
        which `c_ulong` is on macOS and is not on Windows. `registryID` is a 64-bit
        value, so the wrong width would truncate it.
        """
        return ObjC.send(obj, sel_name, (), c_size_t)

    @staticmethod
    def send_float(obj:int, sel_name:str)->float:
        """Send a message whose result is a double."""
        return ObjC.send(obj, sel_name, (), c_double)

    @staticmethod
    def send_ptr(obj:int, sel_name:str, argtypes:tuple = (), *args)->int:
        """Send a message that returns an object pointer."""
        return ObjC.send(obj, sel_name, argtypes, c_void_p, *args)

    @staticmethod
    def string(text:str)->int:
        """An `NSString` object for `text`.

        Every Objective-C method whose parameter list names an object takes an
        object, and the bridge must build one rather than pass a bare C string:
        `objc_msgSend` does not convert, so a `c_char_p` where the callee reads
        `NSString *` hands it a garbage "object" pointer. What the callee then
        does is undefined behaviour -- observed here as `newLibraryWithSource:`
        never answering (a wedged compile request), which is why this helper
        exists beside `describe`.
        """
        return ObjC.send_ptr(
            ObjC.class_("NSString"), "stringWithUTF8String:",
            (c_char_p,), c_char_p(text.encode("utf-8")))

    @staticmethod
    def describe(obj:int)->str:
        """The UTF-8 text of an NSString's description, or "" when the object is null.

        `-UTF8String` returns a `const char*` owned by the string; the bytes are
        decoded immediately, so the reference never outlives the message. An
        `NSError` does not answer `UTF8String` (sending it there is an
        `NSInvalidArgumentException` that terminates the process), so the
        description is taken through `localizedDescription` -- which every
        `NSObject` answers and which, for an `NSError`, is the human-readable
        reason the error was raised for.
        """
        if not obj:
            return ""
        lib = ObjC.load()
        if lib is None:
            # A host with no Apple runtime cannot have an Objective-C object to
            # describe; answering "" keeps this a diagnostic, not a crash.
            return ""
        # `object_isClass` (a C function, not a message) and a direct probe of the
        # documented `NSString` conformance keep this off the message path entirely:
        # an `NSError` is not an `NSString`, so its text travels through
        # `localizedDescription`; anything else is read through `UTF8String`. A
        # `respondsToSelector:` probe here would be a class-method send whose BOOL
        # return the variadic bridge misdeclares, and a wrong declaration segfaults
        # rather than raising -- the plain check avoids the whole question.
        if lib.object_isClass is not None and lib.object_isClass(obj):
            # A class object (rare here): its `description` is the readable text.
            text:int = ObjC.send_ptr(obj, "description")
            return ObjC.describe(text) if text else ""
        is_error:bool = ObjC.class_name(obj) == "NSError"
        if not is_error:
            utf8 = ObjC.send(obj, "UTF8String", (), c_char_p)
            return utf8.decode("utf-8") if utf8 else ""
        text = ObjC.send_ptr(obj, "localizedDescription")
        return ObjC.describe(text) if text else ""

    @staticmethod
    def struct_result(obj:int, sel_name:str, fields:int,
                      argtypes:tuple = (), *args)->tuple:
        """Send a message returning an N-field NSUInteger struct (MTLSize, MTLOrigin).

        objc_msgSend's result type is set to a ctypes Structure built on the fly,
        which is what makes the call read the returned bytes correctly: a small
        struct travels in registers on arm64 and through the stret convention on
        x86_64, and ctypes picks the platform's convention from the declared type.
        ``argtypes``/``args`` carry any arguments the method takes (for example
        ``accelerationStructureSizesWithDescriptor:``).
        """
        field_names = [f"f{index}" for index in range(fields)]
        # `NSUInteger` fields are pointer-sized: `c_size_t`, never `c_ulong`, whose
        # width is 8 bytes on macOS and 4 elsewhere.
        struct_type = type("MTL_UInt%d" % fields,
                           (Structure,), {"_fields_": [(n, c_size_t) for n in field_names]})
        lib = ObjC.lib
        msg = lib.objc_msgSend
        # The signature is shared state, exactly as in `send`: set and used under the
        # same lock, or a concurrent send could call `objc_msgSend` with the other
        # call's return convention.
        with ObjC._send_lock:
            msg.restype = struct_type
            msg.argtypes = [c_void_p, c_void_p, *argtypes]
            result = msg(obj, ObjC.sel(sel_name), *args)
        return tuple(getattr(result, name) for name in field_names)

