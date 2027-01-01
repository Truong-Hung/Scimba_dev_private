import numpy as np

from scimba_common.plots._utils.utilities import (
    _is_dict_int_int,
    _is_dict_str_int,
    _is_list_float,
    _is_list_sequence_float,
    _is_sequence_float,
    _is_sequence_int,
    _is_sequence_int_or_dict_int_int,
    _is_sequence_int_or_dict_str_int,
    _is_sequence_list_float,
    _is_sequence_list_sequence_float,
    _is_sequence_nparray,
    _is_sequence_sequence_int,
    _is_sequence_str,
    _is_sequence_str_or_none,
)


def test_is_List_Sequence_float():
    assert _is_list_sequence_float([[1.0, 2.0], [3.0, 4.0]])
    assert not _is_list_sequence_float([[1.0, "2.0"], [3.0, 4.0]])
    assert not _is_list_sequence_float("string")
    assert not _is_list_sequence_float([1.0, 2.0, 3.0])


def test_is_Sequence_List_Sequence_float():
    assert _is_sequence_list_sequence_float(
        [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
    )
    assert not _is_sequence_list_sequence_float(
        [[[1.0, "2.0"], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
    )
    assert not _is_sequence_list_sequence_float("string")
    assert not _is_sequence_list_sequence_float([[1.0, 2.0], [3.0, 4.0]])


def test_is_dict_int_int():
    assert _is_dict_int_int({})
    assert _is_dict_int_int({0: 0, 1: 1})
    assert not _is_dict_int_int({"0": 0})
    assert not _is_dict_int_int({0: "0"})


def test_is_dict_str_int():
    assert _is_dict_str_int({})
    assert not _is_dict_str_int({0: 0, 1: 1})
    assert _is_dict_str_int({"0": 0})
    assert not _is_dict_str_int({0: "0"})


def test_is_sequence_int_or_dict_int_int():
    assert _is_sequence_int_or_dict_int_int([])
    assert _is_sequence_int_or_dict_int_int([0])
    assert _is_sequence_int_or_dict_int_int([{}])
    assert _is_sequence_int_or_dict_int_int([{0: 0}])
    assert _is_sequence_int_or_dict_int_int([0, {0: 0}])
    assert not _is_sequence_int_or_dict_int_int(([],))


def test_is_sequence_int_or_dict_str_int():
    assert _is_sequence_int_or_dict_str_int([])
    assert _is_sequence_int_or_dict_str_int([0])
    assert _is_sequence_int_or_dict_str_int([{}])
    assert _is_sequence_int_or_dict_str_int([{"0": 0}])
    assert _is_sequence_int_or_dict_str_int([0, {"0": 0}])
    assert not _is_sequence_int_or_dict_str_int(([],))


def test_is_sequence_int():
    assert _is_sequence_int([1, 2, 3]) is True
    assert not _is_sequence_int([1.0, 2.0, 3.0])
    assert not _is_sequence_int("string")
    assert not _is_sequence_int([1, "2", 3])


def test_is_sequence_sequence_int():
    assert _is_sequence_sequence_int([[]])
    assert _is_sequence_sequence_int(([],))
    assert _is_sequence_sequence_int((tuple(),))
    assert _is_sequence_sequence_int([tuple()])
    assert _is_sequence_sequence_int(tuple())
    assert _is_sequence_sequence_int([[0, 1], [1, 2]])
    assert not _is_sequence_sequence_int(((tuple(),),))


def test_is_Sequence_float():
    assert _is_sequence_float([1.0, 2.0, 3.0]) is True
    assert not _is_sequence_float([1, 2, 3])
    assert not _is_sequence_float("string")
    assert not _is_sequence_float([1.0, "2.0", 3.0])


def test_is_List_float():
    assert _is_list_float([1.0, 2.0, 3.0])
    assert not _is_list_float([1, 2, 3])
    assert not _is_list_float("string")
    assert not _is_list_float([1.0, "2.0", 3.0])


def test_is_Sequence_List_float():
    assert _is_sequence_list_float([[1.0, 2.0], [3.0, 4.0]])
    assert not _is_sequence_list_float([[1.0, "2.0"], [3.0, 4.0]])
    assert not _is_sequence_list_float("string")
    assert not _is_sequence_list_float([1.0, 2.0, 3.0])


def test_is_Sequence_str_with_list_of_strings():
    assert _is_sequence_str(["apple", "banana", "cherry"])
    assert _is_sequence_str(("apple", "banana", "cherry"))
    assert _is_sequence_str([])
    assert _is_sequence_str(())
    assert not _is_sequence_str(["apple", 123, "cherry"])
    assert _is_sequence_str("just a string")
    assert not _is_sequence_str(123)
    assert not _is_sequence_str(None)
    assert not _is_sequence_str([["apple"], ["banana"]])
    assert _is_sequence_str(["apple"])
    assert _is_sequence_str(("apple",))


def test_is_Sequence_str_or_None():
    assert _is_sequence_str_or_none([])
    assert _is_sequence_str_or_none(["test"])
    assert _is_sequence_str_or_none([None])
    assert _is_sequence_str_or_none(["test", None, "test2"])
    assert not _is_sequence_str_or_none("test")
    assert not _is_sequence_str_or_none(None)


def test_is_Sequence_nparray():
    assert _is_sequence_nparray([])
    assert _is_sequence_nparray([np.array([])])
    assert _is_sequence_nparray([np.array([]), np.array([])])
    assert not _is_sequence_nparray(["test"])
    assert not _is_sequence_nparray("test")
