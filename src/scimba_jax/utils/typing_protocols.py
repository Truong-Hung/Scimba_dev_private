"""Common typing protocols to replace mypy_extensions usage.

This module provides type-safe alternatives to mypy_extensions constructs
using the standard library's typing.Protocol.
"""

from typing import Any, Protocol

import scimba

NDARRAY_TYPE = scimba.xp.ndarray


class OneArgCallable(Protocol):
    """Protocol for callable with variable NDARRAY_TYPE arguments.

    Replaces: Callable[[NDARRAY_TYPE], NDARRAY_TYPE]
    """

    def __call__(self, args: NDARRAY_TYPE) -> NDARRAY_TYPE: ...  # noqa: D102


class TwoArgsCallable(Protocol):
    """Protocol for callable with variable NDARRAY_TYPE arguments.

    Replaces: Callable[[NDARRAY_TYPE, NDARRAY_TYPE], NDARRAY_TYPE]
    """

    def __call__(self, args0: NDARRAY_TYPE, args1: NDARRAY_TYPE) -> NDARRAY_TYPE: ...  # noqa: D102


class VarArgCallable(Protocol):
    """Protocol for callable with variable NDARRAY_TYPE arguments.

    Replaces: Callable[[VarArg(NDARRAY_TYPE)], NDARRAY_TYPE]
    """

    def __call__(self, *args: NDARRAY_TYPE) -> NDARRAY_TYPE: ...  # noqa: D102


class VarArgCallableTuple(Protocol):
    """Protocol for callable with variable NDARRAY_TYPE arguments, returning tuples.

    Replaces: Callable[[VarArg(NDARRAY_TYPE)], tuple[NDARRAY_TYPE, ...]]
    """

    def __call__(self, *args: NDARRAY_TYPE) -> tuple[NDARRAY_TYPE, ...]: ...  # noqa: D102


# Not used
# class AnyVarArgCallable(Protocol):
#     """Protocol for callable with variable Any and NDARRAY_TYPE arguments.

#     Replaces: Callable[[Any, VarArg(NDARRAY_TYPE)], NDARRAY_TYPE]
#     """

# def __call__(
#     self,
#     model: Any,
#     *args: NDARRAY_TYPE
# ) -> NDARRAY_TYPE: ...  # noqa: D102


class VarArgAnyCallable(Protocol):
    """Protocol for callable with variable arguments of any type.

    Replaces: Callable[[VarArg(Any)], NDARRAY_TYPE]
    """

    def __call__(self, *args: Any) -> NDARRAY_TYPE: ...  # noqa: D102


class FuncTypeCallable(Protocol):
    """Protocol for functions taking a tensor x and keyword arguments.

    Replaces: Callable[[Arg(NDARRAY_TYPE, "x"), KwArg(Any)], NDARRAY_TYPE]
    """

    def __call__(self, x: NDARRAY_TYPE, **kwargs: Any) -> NDARRAY_TYPE:  # noqa: D102
        ...


class FuncFuncArgsCallable(Protocol):
    """Protocol for higher-order functions.

    This function takes another function and additional args.

    Replaces: Callable[[TYPE_FUNC_ARGS, VarArg(TYPE_ARGS)], NDARRAY_TYPE]
    """

    def __call__(self, func: VarArgCallable, *args: NDARRAY_TYPE) -> NDARRAY_TYPE: ...  # noqa: D102


# Convenient type aliases for backward compatibility
FUNC_TYPE = FuncTypeCallable
TYPE_FUNC_ARGS = VarArgCallable
NDARRAYS_FUNC_TYPE = VarArgCallable
PRE_PROCESSING_FUNC_TYPE = VarArgCallableTuple | VarArgCallable
ANY_NDARRAYS_FUNC_TYPE = VarArgAnyCallable
TYPE_FUNC_FUNC_ARGS = FuncFuncArgsCallable
