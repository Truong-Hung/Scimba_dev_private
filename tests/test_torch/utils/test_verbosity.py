from scimba_torch.utils.verbosity import (
    SCIMBA_IS_VERBOSE,
    get_verbosity,
    print_torch_setting,
    set_verbosity,
)


def test_get_verbosity():
    assert get_verbosity() is SCIMBA_IS_VERBOSE


def test_set_verbosity():
    set_verbosity(True)
    assert get_verbosity()
    set_verbosity(False)
    assert not get_verbosity()


def test_print_torch_setting():
    print_torch_setting()
