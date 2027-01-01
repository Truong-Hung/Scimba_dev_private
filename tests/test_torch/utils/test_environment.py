from scimba_torch.utils.environment import (
    get_static_terminal_width,
    is_google_colab,
    is_jupyter_notebook,
    is_static_width_environment,
)


def test_is_google_colab():
    assert not is_google_colab()


def test_is_jupyter_notebook():
    assert not is_jupyter_notebook()


def test_is_static_width_environment():
    assert isinstance(is_static_width_environment(), bool)


def test_get_static_terminal_width():
    assert isinstance(get_static_terminal_width(), int)
    assert get_static_terminal_width() >= 0
