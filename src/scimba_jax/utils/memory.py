"""Giving freed memory back to the operating system."""

from __future__ import annotations

import ctypes
import ctypes.util
import sys


def release_freed_memory() -> None:
    """Return the allocator's free pages to the operating system.

    Large numpy and XLA buffers freed by a set-up stay resident in the
    process (macOS: `malloc` keeps them, the resident size only grows over
    successive set-ups; glibc: the heap is not trimmed). This asks the
    allocator to release them. Nothing happens where the call is not
    available, and live arrays are untouched.
    """
    try:
        if sys.platform == "darwin":
            libc = ctypes.CDLL(ctypes.util.find_library("c") or "libSystem.B.dylib")
            libc.malloc_zone_pressure_relief(None, 0)
        elif sys.platform.startswith("linux"):
            ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
