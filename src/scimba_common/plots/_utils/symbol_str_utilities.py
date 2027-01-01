"""Utility functions for chains of symbols."""

from typing import Any


def _common_prefix_len(str1: str, str2: str) -> tuple[int, str]:
    prelen = 0
    while (
        (len(str1) > prelen) and (len(str2) > prelen) and (str1[prelen] == str2[prelen])
    ):
        prelen += 1
    return prelen, str1[0:prelen]


def _get_key_with_longest_common_prefix(s: str, d: dict[str, Any]) -> tuple[int, str]:
    prelen, prefix = 0, ""
    for key in d:
        if len(key) <= len(s):
            le, pe = _common_prefix_len(s, key)
            if le > prelen:
                prelen, prefix = le, pe
    return prelen, prefix


def _first_variable_symbol(
    symstr: str, symb_dict: dict[str, list[str]]
) -> tuple[str, str]:
    for variable_type in symb_dict:
        if variable_type == "components":
            continue

        for symbol in symb_dict[variable_type]:
            if symstr.startswith(symbol):
                return (symbol, variable_type)

    raise ValueError(f"could not find variable symbol for {symstr}")
