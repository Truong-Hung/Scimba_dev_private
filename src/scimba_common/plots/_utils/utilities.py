"""Private utility functions for checking types of arguments."""

from typing import Any, Sequence

import numpy as np


def _is_sequence_float(i_elem: Any) -> bool:
    """Check if the input is a sequence of floats.

    This function verifies whether the input is a sequence and whether all elements
    within the sequence are floats.

    Args:
        i_elem: The element to check.

    Returns:
        True if the input is a sequence of floats, False otherwise.
    """
    return isinstance(i_elem, Sequence) and all(
        isinstance(elem, float) for elem in i_elem
    )


def _is_list_sequence_float(l_elems: Any) -> bool:
    """Check if the input is a list of sequences of floats.

    This function verifies whether the input is a list and whether all elements
    within the list are sequences of floats.

    Args:
        l_elems: The element to check.

    Returns:
        True if the input is a list of sequences of floats, False otherwise.
    """
    return isinstance(l_elems, list) and all(
        _is_sequence_float(elem) for elem in l_elems
    )


def _is_sequence_list_sequence_float(i_elems: Any) -> bool:
    """Check if the input is a sequence of lists of sequences of floats.

    This function verifies whether the input is a sequence and whether all elements
    within the sequence are lists of sequences of floats.

    Args:
        i_elems: The element to check.

    Returns:
        True if the input is a sequence of lists of sequences of floats,
            False otherwise.
    """
    return isinstance(i_elems, Sequence) and all(
        _is_list_sequence_float(elem) for elem in i_elems
    )


def _is_list_float(i_elem: Any) -> bool:
    """Check if the input is a list of floats.

    This function verifies whether the input is a list and whether all elements
    within the list are floats.

    Args:
        i_elem: The element to check.

    Returns:
        True if the input is a list of floats, False otherwise.
    """
    return isinstance(i_elem, list) and all(isinstance(elem, float) for elem in i_elem)


def _is_sequence_list_float(l_elems: Any) -> bool:
    """Check if the input is a sequence of lists of floats.

    This function verifies whether the input is a sequence and whether all elements
    within the sequence are lists of floats.

    Args:
        l_elems: The element to check.

    Returns:
        True if the input is a sequence of lists of floats, False otherwise.
    """
    return isinstance(l_elems, Sequence) and all(
        _is_list_float(elem) for elem in l_elems
    )


def _is_sequence_str(i_elem: Any) -> bool:
    """Check if the input is a sequence of strings.

    This function verifies whether the input is a sequence and whether all elements
    within the sequence are strings.

    Args:
        i_elem: The element to check.

    Returns:
        True if the input is a sequence of strings, False otherwise.
    """
    return isinstance(i_elem, Sequence) and all(
        isinstance(elem, str) for elem in i_elem
    )


def _is_sequence_str_or_none(i_elem: Any) -> bool:
    """Check if the input is a sequence of strings.

    This function verifies whether the input is a sequence and whether all elements
    within the sequence are strings.

    Args:
        i_elem: The element to check.

    Returns:
        True if the input is a sequence of strings, False otherwise.
    """
    return (
        isinstance(i_elem, Sequence)
        and not isinstance(i_elem, str)
        and all((elem is None) or (isinstance(elem, str)) for elem in i_elem)
    )


def _is_sequence_nparray(l_elem: Any) -> bool:
    """Check if the input is a sequence of Numpy arrays.

    This function verifies whether the input is a sequence and whether all elements
    within the sequence are Numpy arrays.

    Args:
        l_elem: The element to check.

    Returns:
        True if the input is a sequence of Numpy arrays, False otherwise.
    """
    return isinstance(l_elem, Sequence) and all(
        isinstance(L, np.ndarray) for L in l_elem
    )


def _is_dict_int_int(elem: Any) -> bool:
    """Check if the input is a dict[int, int].

    This function verifies whether the input is a dict[int, int].

    Args:
        elem: The element to check.

    Returns:
        True if the input is a dict[int, int], False otherwise.
    """
    return isinstance(elem, dict) and all(
        isinstance(key, int) and isinstance(elem[key], int) for key in elem
    )


def _is_dict_str_int(elem: Any) -> bool:
    """Check if the input is a dict[str, int].

    This function verifies whether the input is a dict[str, int].

    Args:
        elem: The element to check.

    Returns:
        True if the input is a dict[str, int], False otherwise.
    """
    return isinstance(elem, dict) and all(
        isinstance(key, str) and isinstance(elem[key], int) for key in elem
    )


def _is_sequence_int_or_dict_int_int(l_elem: Any) -> bool:
    """Check if the input is a sequence of integers or of dict[int, int].

    This function verifies whether the input is a sequence and whether all elements
    within the sequence are integers or dict[int, int].

    Args:
        l_elem: The element to check.

    Returns:
        True if the input is a sequence of integers or dict[int, int], False otherwise.
    """
    return isinstance(l_elem, Sequence) and all(
        isinstance(L, int) or _is_dict_int_int(L) for L in l_elem
    )


def _is_sequence_int_or_dict_str_int(l_elem: Any) -> bool:
    """Check if the input is a sequence of integers or of dict[str, int].

    This function verifies whether the input is a sequence and whether all elements
    within the sequence are integers or dict[str, int].

    Args:
        l_elem: The element to check.

    Returns:
        True if the input is a sequence of integers or dict[str, int], False otherwise.
    """
    return isinstance(l_elem, Sequence) and all(
        isinstance(L, int) or _is_dict_str_int(L) for L in l_elem
    )


def _is_sequence_int(l_elem: Any) -> bool:
    """Check if the input is a sequence of integers.

    This function verifies whether the input is a sequence and whether all elements
    within the sequence are integers.

    Args:
        l_elem: The element to check.

    Returns:
        True if the input is a sequence of integers, False otherwise.
    """
    return isinstance(l_elem, Sequence) and all(isinstance(L, int) for L in l_elem)


def _is_sequence_sequence_int(l_elem: Any) -> bool:
    """Check if the input is a sequence of sequences of integers.

    This function verifies whether the input is a sequence and whether all elements
    within the sequence are sequences of integers.

    Args:
        l_elem: The element to check.

    Returns:
        True if the input is a sequence of sequences of integers, False otherwise.
    """
    return isinstance(l_elem, Sequence) and all(_is_sequence_int(L) for L in l_elem)


def _scientific_str(x: float) -> str:
    """``x`` as ``1.23e-4``: 3 significant figures, no trailing zeros."""
    mantissa, exp = f"{x:.2e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    exp_val = exp[1:].lstrip("0") or "0"
    return f"{mantissa}e{exp[0]}{exp_val}"


def format_value(x: float) -> str:
    """Short string of a plotted time or parameter value.

    Scientific notation outside ``[0.01, 1000)`` (also when rounding reaches
    1000), otherwise up to 3 significant figures without trailing zeros.

    Args:
        x: The value.

    Returns:
        Its string representation.
    """
    if x == 0.0:
        return "0"
    abs_x = abs(x)
    if (abs_x < 0.01) or (abs_x >= 1000):
        return _scientific_str(x)
    digits_before = int(np.floor(np.log10(abs_x))) + 1 if abs_x >= 1 else 0
    s = f"{x:.{max(3 - digits_before, 0)}f}"
    try:
        rounded_val = float(s)
    except ValueError:
        rounded_val = x
    if abs(rounded_val) >= 1000:
        return _scientific_str(x)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s
