# The `inline` singleton: the outermost `with` item, and the catcher of a block.
"""`with inline, kernel(...):` needs two objects, and this is the outer one.

The inner item (`kernel(...)`, a `_KernelSpec`, or the bare `kernel` factory object) is
entered second and raises :class:`~.site.InlineBlock` from its `__enter__`; this singleton's
`__exit__` catches that exception, which is what suppresses the body. Suppressing it is the
mechanism, not a trick: a `with` body only runs when its head returns normally, so raising
from the last head item and returning True here means the caller's frame never executes a
line of device code.

`inline` must therefore come **first**. `with kernel, inline:` enters the manager first, so
its exception escapes before this catcher is on the stack -- the capture refuses it there,
because it finds no `with` headed by `inline` to match. `inline` alone is refused too,
because the block would otherwise silently do nothing.

There is no result slot. A `with` statement has no value of its own, and a block's `return`
is refused (`refusals._refuse_a_return`: CPython has no way for `__exit__` to make the
enclosing function return, so a block's `return` would read two ways and the block refuses
rather than pick one), which leaves nothing for `__enter__` to hand out -- it answers None,
and `with inline as result` is refused at capture (`refusals._refuse_an_as_target`). The
answer reaches the caller's frame through what the body writes: an array element, a captured
object's member, or a module `global`.
"""
from __future__ import annotations

from types import TracebackType
from typing import Optional, Type

from .site import InlineBlock


class _Inline:
    """The fixed singleton exported as `inline`.

    Fixed, not a factory: it is entered before the block manager exists, and its only job is
    to be the outermost catcher of the block signal.
    """

    def __enter__(self)->None:
        # Nothing to bind: a block's `with` carries no value, and `with inline as result`
        # is refused at capture with the channels that work instead.
        return None

    def __exit__(self, exc_type:Optional[Type[BaseException]],
                 exc:Optional[BaseException],
                 traceback:Optional[TracebackType])->bool:
        if exc_type is InlineBlock:
            site:object = exc
            assert site is not None
            if site.consumed:                       # a re-raise must not launch twice
                return True
            site.consumed = True
            try:
                _launch_site(site)
            finally:
                # The frame is only needed to read this call's captured values; holding it
                # afterwards would keep a finished caller alive for the rest of the process.
                site.frame = None
            return True
        if exc_type is None:
            raise SyntaxError(
                "`inline` must be paired with `kernel`: the block is a kernel body, and "
                "without a `kernel` head there is nothing to launch. Write "
                "`with inline, kernel:` (or `with inline, kernel(...):` with options) and put "
                "the body under it")
        return False                                # a real error from the head propagates


def _launch_site(site:InlineBlock)->object:
    """Launch one captured block, through the cache that gives one kernel per site."""
    from .launch import launch_block

    return launch_block(site)


# The singleton. It is exported from `pygpgpu` and `pygpgpu.kernel`, and it must be the one
# object every block compares against -- `_find_with` uses identity, not a name or a class.
INLINE:_Inline = _Inline()
inline:_Inline = INLINE
