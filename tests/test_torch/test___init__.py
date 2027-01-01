import scimba_torch
from scimba_torch.utils.verbosity import SCIMBA_IS_VERBOSE


def test_get_verbosity():
    assert scimba_torch.get_verbosity() is SCIMBA_IS_VERBOSE


def test_set_verbosity():
    scimba_torch.set_verbosity(True)
    assert scimba_torch.get_verbosity()
    scimba_torch.set_verbosity(False)
    assert not scimba_torch.get_verbosity()


def test_print_torch_setting():
    scimba_torch.print_torch_setting()
