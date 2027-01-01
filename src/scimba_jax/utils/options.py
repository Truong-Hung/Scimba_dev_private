"""Reject keyword options that no class reads (typos would be ignored silently)."""

from __future__ import annotations

import ast
import functools
import inspect
import textwrap
from typing import Any


@functools.cache
def read_options(cls: type) -> frozenset[str]:
    """The option names read from ``kwargs`` in the source of ``cls`` and its bases.

    Args:
        cls: The class.

    Returns:
        Every literal name of a ``kwargs.get(...)``, ``kwargs.pop(...)`` or
        ``kwargs[...]`` in the classes of its MRO.
    """
    names: set[str] = set()
    for klass in cls.__mro__:
        try:
            source = textwrap.dedent(inspect.getsource(klass))
        except (OSError, TypeError):
            continue
        for node in ast.walk(ast.parse(source)):
            target = None
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("get", "pop")
                and node.args
            ):
                target, key = node.func.value, node.args[0]
            elif isinstance(node, ast.Subscript):
                target, key = node.value, node.slice
            if (
                isinstance(target, ast.Name)
                and target.id == "kwargs"
                and isinstance(key, ast.Constant)
                and isinstance(key.value, str)
            ):
                names.add(key.value)
    return frozenset(names)


def check_options(given: dict[str, Any], *classes: type) -> None:
    """Raise if ``given`` holds an option none of ``classes`` reads.

    Args:
        given: The keyword options.
        *classes: The classes the options are meant for.

    Raises:
        TypeError: If an option is read by none of the classes.
    """
    known = frozenset().union(*(read_options(cls) for cls in classes))
    unknown = sorted(set(given) - known)
    if unknown:
        names = ", ".join(cls.__name__ for cls in classes)
        raise TypeError(
            f"unknown option(s) {unknown} for {names}; accepted: {sorted(known)}"
        )
