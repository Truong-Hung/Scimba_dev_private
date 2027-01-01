"""An unbounded memo for function factories that torch.compile can read."""

from __future__ import annotations

import functools
from typing import Any, Callable


def memo(fn: Callable) -> Callable:
    """``functools.lru_cache(maxsize=None)`` for a factory, readable by dynamo.

    Same contract as ``lru_cache`` (one result per hashable argument tuple,
    kept for the process), also under ``classmethod``. On JAX the two are
    the same. BACKEND DIFFERENCE (torch): dynamo does not read an
    ``lru_cache``: it traces the wrapped function at every call, and stops on
    a ``super()`` inside it (the fast-assembly factories). Here a hit is a
    dict lookup, which dynamo traces, and the stored value is what it then
    inlines: a loop body compiled after its first eager iterations finds
    every factory already built.

    Args:
        fn: The factory, of hashable arguments.

    Returns:
        The memoised factory.
    """
    store: dict = {}

    @functools.wraps(fn)
    def memoised(*args: Any) -> Any:
        value = store.get(args)
        if value is None:
            value = fn(*args)
            store[args] = value
        return value

    memoised.cache_clear = store.clear
    return memoised
