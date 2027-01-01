"""A dict that keeps only its most recently used entries (module-level caches)."""

from __future__ import annotations

import collections
from typing import Any


class BoundedCache(collections.OrderedDict):
    """A memo that forgets its least recently used entries beyond ``kept``.

    A drop-in for the ``dict`` of a module-level cache: ``get`` and item
    assignment refresh the entry, an assignment past ``kept`` entries drops
    the oldest. A sweep over many meshes then holds the last few topologies
    instead of all of them.

    Args:
        kept: The number of entries kept.
    """

    def __init__(self, kept: int) -> None:
        super().__init__()
        self.kept = int(kept)

    def get(self, key: Any, default: Any = None) -> Any:
        """The value of ``key`` (now the most recent entry), else ``default``.

        Args:
            key: The key.
            default: Returned on a miss.

        Returns:
            The cached value, or ``default``.
        """
        try:  # one step each (a set-up thread may evict meanwhile)
            self.move_to_end(key)
            return super().__getitem__(key)
        except KeyError:
            return default

    def __setitem__(self, key: Any, value: Any) -> None:
        """Store ``value`` as the most recent entry, dropping the oldest past ``kept``.

        Args:
            key: The key.
            value: The value.
        """
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.kept:
            self.popitem(last=False)
