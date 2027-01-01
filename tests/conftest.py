import pytest


@pytest.fixture(autouse=True)
def set_matplotlib_backend():
    """Set non-interactive backend to avoid opening windows during tests."""
    import matplotlib

    matplotlib.use("Agg")
