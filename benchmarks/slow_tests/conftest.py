"""Whole-method runs moved out of the test pipeline (each took more than 10 s).

They are not tests: the files have no ``test_`` prefix and the functions start
with ``bench_``, so a plain ``pytest`` does not collect them. Run them with

    pytest benchmarks/slow_tests -o python_files="*.py" -o python_functions="bench_*"

They reuse the helpers and fixtures of the test files they came from, imported
from ``tests/`` (put on the path below).
"""

import pathlib
import sys

import pytest

_TESTS = pathlib.Path(__file__).resolve().parents[2] / "tests"
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))


@pytest.fixture(autouse=True)
def set_matplotlib_backend():
    """Non-interactive backend, as in the test suite."""
    import matplotlib

    matplotlib.use("Agg")
