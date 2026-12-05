from __future__ import annotations

from ctypes import c_int, c_void_p, pointer
from typing import Dict, Union, TYPE_CHECKING
from abc import ABC, abstractmethod
import itertools
import weakref

from ..driver import CUInfo

if TYPE_CHECKING:
    from .context import Context
    from .device import Device


class CUObject(ABC):

    _instances = weakref.WeakValueDictionary()

    # Registry that lets a native callback find the object it was registered for
    # without the object referencing itself.
    #
    # Callbacks receive a void* the driver carries back verbatim. Storing a
    # ctypes.py_object(self) there would work, but py_object holds a strong
    # reference, so the object formed a reference cycle with itself and could
    # only be reclaimed by the cyclic collector -- a stream stayed alive long
    # after its last use, which is what made streams pile up. Storing a registry
    # key instead and resolving it through this weak registry keeps the identity
    # stable for the driver while leaving the reference weak, so the object dies
    # as soon as nothing else holds it.
    #
    # The key is a NEVER-REUSED counter, not `id(self)`: `id()` is an address, and
    # CPython hands the same address to a new object once the old one is collected,
    # so a callback still queued for a dead stream resolved to whatever object had
    # been created at that address since and ran ITS callbacks (the OpenCL twin of
    # this was measured answering another launch's bytes, K-18). The number also
    # travels BY VALUE, because a pointer into the object would be freed with it.
    _callback_targets:weakref.WeakValueDictionary = weakref.WeakValueDictionary()
    _callback_counter = itertools.count(1)

    def _callback_data(self) -> c_void_p:
        """The void* to hand a driver callback; resolves back via _from_callback."""
        ident:int = next(CUObject._callback_counter)
        CUObject._callback_targets[ident] = self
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

    def __init__(self, id:Union[int, c_void_p]):
        self._id:Union[int, c_void_p] = id
        self._info:Dict[str, object] = {}
        self._finalizer = weakref.finalize(self, self._release, self._id)
        CUObject._instances[self.__hash__()] = self

        self._context = None
        if self.__class__.__name__ not in ["Context", "Device", "NVRTCProgram"]:
            from .context import Context
            self._context = Context.current()

    @property
    def id(self)->Union[int, c_void_p]:
        return self._id
    
    @property
    def context(self)->Context:
        if self.__class__.__name__ == "Context":
            return self
        else:
            return self._context
    
    @property
    def device(self)->Device:
        if self.__class__.__name__ == "Device":
            return self
        else:
            try:
                return self._context.device
            except:
                return None
    
    @staticmethod
    def instance(id:Union[int, c_void_p])->CUObject:
        if isinstance(id, c_void_p):
            id = id.value

        if id not in CUObject._instances:
            return None
        
        return CUObject._instances[id]

    def __hash__(self)->int:
        # A NULL handle is a real state -- a creation the driver refused -- and its
        # `c_void_p.value` is `None`. Returning that made python refuse the object with
        # "`__hash__` method should return an integer", which is a message about hashing
        # for what is really a failed handle; and `__init__` itself hashes the object to
        # record it in `_instances`, so the NULL case could not even be constructed. A NULL
        # address hashes as 0, which is its own number.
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

        if key is None:
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

        value = self._fetch_info(key)
        if key not in CUInfo.no_cached_info:
            self._info[name] = value

        return value
    
    def __eq__(self, other:CUObject)->bool:
        return (self.__class__ == other.__class__ and self.id == other.id)
    
    def _fetch_info(self, key)->int:
        get_info_func = self._get_info_func()

        result = c_int(0)
        ptr_result = pointer(result)
        get_info_func(ptr_result, key, self.id)

        return result.value

    def __repr__(self)->str:
        try:
            result = f"{self.__class__.__name__}('{self.name}')"
        except:
            _id = self.id
            if isinstance(_id, int):
                result = f"{self.__class__.__name__}({_id})"
            else:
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
    def _info_enum()->type|None:
        pass

    @staticmethod
    @abstractmethod
    def _release_func()->object:
        pass

    @classmethod
    def _release(cls, obj_id:Union[c_void_p, int]):
        release_func = cls._release_func()
        if obj_id and release_func is not None:
            # Destruction runs from weakref.finalize as well, where raising is
            # pointless: the interpreter only prints the error and carries on. A
            # handle can legitimately be dead by then -- a stream cached for a
            # thread whose CUDA context has since been destroyed, for instance --
            # so a failed destroy is swallowed rather than reported.
            try:
                release_func(obj_id)
            except BaseException:
                pass
        