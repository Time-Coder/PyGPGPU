from __future__ import annotations

from ctypes import c_void_p, sizeof, _SimpleCData, Structure, c_size_t, pointer, c_char
from typing import Dict
from typing_extensions import get_args, get_origin
from abc import ABC, abstractmethod
import itertools
import weakref

from ..driver import IntEnum, IntFlag, cl_bool, cl_uint, CLInfo


class CLObject(ABC):

    # Registry that lets a native callback find the object it was registered for
    # without the object referencing itself. Storing a ctypes.py_object(self) in
    # the driver's user_data works, but py_object holds a strong reference, so the
    # object formed a cycle with itself and was only reclaimed by the cyclic
    # collector -- delaying clReleaseEvent well past its last use. A registry key
    # plus this weak registry keeps the identity stable for the driver while
    # leaving the reference weak.
    #
    # The key is a NEVER-REUSED counter, not `id(self)`. `id()` is an address, and
    # CPython hands the same address to a new object as soon as the old one is
    # collected: a driver callback still queued for a collected event then resolved
    # to whatever object had been created at that address since, and ran ITS pending
    # callbacks -- a read-back copy and a pooled-buffer release that had not happened
    # yet, which is how one launch's bytes landed in another caller's array (K-18).
    # A counter cannot collide, so a stale callback resolves to None and does nothing.
    _callback_targets:weakref.WeakValueDictionary = weakref.WeakValueDictionary()
    _callback_counter = itertools.count(1)

    def _callback_data(self) -> c_void_p:
        """The void* to hand a driver callback; resolves back via _from_callback.

        The number travels BY VALUE. A pointer into this object would be freed with
        it, and a callback still queued for the dead object could read a later
        object's number out of the reused memory -- the same confusion a reused
        `id()` caused.
        """
        ident:int = next(CLObject._callback_counter)
        CLObject._callback_targets[ident] = self
        return c_void_p(ident)

    @classmethod
    def _from_callback(cls, user_data:c_void_p):
        """Resolve the object a callback was registered for, or None if it is gone."""
        try:
            ident = user_data.value if isinstance(user_data, c_void_p) else int(user_data)
        except Exception:
            return None
        if ident is None:
            return None
        return cls._callback_targets.get(ident)

    def __init__(self, id:c_void_p):
        if isinstance(id, int):
            id = c_void_p(id)
            
        self._id = id
        self._info:Dict[str, object] = {}
        self._finalizer = weakref.finalize(self, self._release, self._id)

    @property
    def id(self)->c_void_p:
        return self._id
    
    def __hash__(self):
        # A NULL handle is a real state -- a creation the driver refused -- and its
        # `c_void_p.value` is `None`. Returning that made python refuse the object with
        # "`__hash__` method should return an integer", a message about hashing for what is
        # really a failed handle. A NULL address hashes as 0, which is its own number.
        if isinstance(self._id, c_void_p):
            return self._id.value or 0
        elif hasattr(self._id, "value"):
            return self._id.value or 0
        else:
            return self._id

    def __getattr__(self, name:str)->object:
        if name in self._info:
            return self._info[name]

        key = None
        info_enum = self._info_enum()
        if hasattr(info_enum, f"{self._prefix()}_{name.upper()}"):
            key = getattr(info_enum, f"{self._prefix()}_{name.upper()}")
        elif hasattr(info_enum, f"{self._prefix()}_{name.upper()}_KHR"):
            key = getattr(info_enum, f"{self._prefix()}_{name.upper()}_KHR")
        elif hasattr(info_enum, f"CL_{name.upper()}"):
            key = getattr(info_enum, f"CL_{name.upper()}")
        elif hasattr(info_enum, f"CL_{name.upper()}_KHR"):
            key = getattr(info_enum, f"CL_{name.upper()}_KHR")

        if key is None:
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

        value = self._fetch_info(key)
        if key not in CLInfo.no_cached_info:
            self._info[name] = value

        return value
    
    def __eq__(self, other:CLObject)->bool:
        return (self.__class__ == other.__class__ and self.id == other.id)
    
    def _fetch_info(self, key)->object:
        get_info_func = self._get_info_func()

        result_size = c_size_t()
        get_info_func(self.id, key, 0, None, pointer(result_size))

        result_bytes = (c_char * result_size.value)()
        get_info_func(self.id, key, result_size, result_bytes, None)

        info_types_map = self._info_types_map()
        cls = info_types_map[key]
        return self._parse_result(result_bytes, cls)

    def __repr__(self)->str:
        try:
            result = f"{self.__class__.__name__}('{self.name}')"
        except:
            _id = self.id
            if not isinstance(_id, int):
                _id = _id.value

            result = f"{self.__class__.__name__}(0x{_id:x})"

        return result

    @staticmethod
    @abstractmethod
    def _prefix()->str:
        pass

    @staticmethod
    @abstractmethod
    def _get_info_func()->object:
        pass

    @staticmethod
    @abstractmethod
    def _info_types_map()->Dict[IntEnum, type]|None:
        pass

    @staticmethod
    @abstractmethod
    def _info_enum()->type|None:
        pass

    @staticmethod
    @abstractmethod
    def _release_func()->object:
        pass

    @classmethod
    def _release(cls, obj_id:c_void_p):
        release_func = cls._release_func()
        if obj_id and release_func is not None:
            release_func(obj_id)

    @staticmethod
    def _parse_result(buffer:bytes, cls:type):
        # Detect a `typing.List[...]` annotation without relying on `. __name__`,
        # which CPython 3.7's typing raises an AttributeError for on parameterized
        # forms (e.g. List[c_size_t]); get_origin works on 3.7 through typing_extensions
        # and on 3.9+ through the stdlib.
        if get_origin(cls) is not None and get_origin(cls).__name__ == "list":
            args = get_args(cls)
            ele_cls = args[0]
            if issubclass(ele_cls, (IntFlag, IntEnum)):
                step:int = ele_cls.size()
            else:
                step:int = sizeof(ele_cls)
            n:int = len(buffer) // step
            result = []
            offset:int = 0
            for i in range(n):
                value = CLObject._parse_result(buffer[offset:offset+step], ele_cls)
                result.append(value)
                offset += step
            return result

        if issubclass(cls, _SimpleCData):
            return cls.from_buffer_copy(buffer).value
        elif issubclass(cls, Structure):
            return cls.from_buffer_copy(buffer)
        elif issubclass(cls, cl_bool):
            return bool(cl_uint.from_buffer_copy(buffer).value)
        elif issubclass(cls, IntEnum):
            return cls(cls.dtype().from_buffer_copy(buffer).value)
        elif issubclass(cls, IntFlag):
            return cls(cls.dtype().from_buffer_copy(buffer).value)
        elif issubclass(cls, str):
            return buffer.value.decode("utf-8")
        elif issubclass(cls, bytes):
            return buffer.raw
        