import pytest

from scimba_common.plots._utils.symbol_str_utilities import (
    _common_prefix_len,
    _first_variable_symbol,
    _get_key_with_longest_common_prefix,
)


def test_common_prefix_len():
    lr, sr = _common_prefix_len("", "")
    assert (lr == 0) and (sr == "")
    lr, sr = _common_prefix_len("", "a")
    assert (lr == 0) and (sr == "")
    lr, sr = _common_prefix_len("a", "")
    assert (lr == 0) and (sr == "")
    lr, sr = _common_prefix_len("a", "a")
    assert (lr == 1) and (sr == "a")
    lr, sr = _common_prefix_len("a", "ab")
    assert (lr == 1) and (sr == "a")
    lr, sr = _common_prefix_len("ab", "a")
    assert (lr == 1) and (sr == "a")
    lr, sr = _common_prefix_len("a", "ba")
    assert (lr == 0) and (sr == "")
    lr, sr = _common_prefix_len("ba", "a")
    assert (lr == 0) and (sr == "")


def test_get_key_with_longest_common_prefix():
    d = {"u": 0, "ux": 0, "uxy": 0}
    e = {}
    lr, sr = _get_key_with_longest_common_prefix("u", e)
    assert (lr == 0) and (sr == "")
    lr, sr = _get_key_with_longest_common_prefix("v", d)
    assert (lr == 0) and (sr == "")
    lr, sr = _get_key_with_longest_common_prefix("u", d)
    assert (lr == 1) and (sr == "u")
    lr, sr = _get_key_with_longest_common_prefix("uxx", d)
    assert (lr == 2) and (sr == "ux")


def test_first_variable_symbol():
    symb_dict = {
        "components": ["u"],
        "space_variables": ["x", "y"],
        "time_variable": ["t"],
    }

    with pytest.raises(ValueError, match="could not find variable symbol for"):
        _first_variable_symbol("w", symb_dict)

    sym, vtype = _first_variable_symbol("xy", symb_dict)
    assert (sym == "x") and (vtype == "space_variables")

    sym, vtype = _first_variable_symbol("xt", symb_dict)
    assert (sym == "x") and (vtype == "space_variables")

    sym, vtype = _first_variable_symbol("ty", symb_dict)
    assert (sym == "t") and (vtype == "time_variable")

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x1", "x2"],
        "time_variable": ["t"],
    }

    sym, vtype = _first_variable_symbol("x1x2", symb_dict)
    assert (sym == "x1") and (vtype == "space_variables")

    sym, vtype = _first_variable_symbol("x1t", symb_dict)
    assert (sym == "x1") and (vtype == "space_variables")

    sym, vtype = _first_variable_symbol("tx2", symb_dict)
    assert (sym == "t") and (vtype == "time_variable")

    symb_dict = {
        "components": ["u"],
        "space_variables": ["x1", "x2"],
        "phase_variables": ["v1", "v2"],
        "time_variable": ["t"],
    }

    sym, vtype = _first_variable_symbol("v1x2", symb_dict)
    assert (sym == "v1") and (vtype == "phase_variables")

    sym, vtype = _first_variable_symbol("x1v2", symb_dict)
    assert (sym == "x1") and (vtype == "space_variables")

    sym, vtype = _first_variable_symbol("tv2", symb_dict)
    assert (sym == "t") and (vtype == "time_variable")
