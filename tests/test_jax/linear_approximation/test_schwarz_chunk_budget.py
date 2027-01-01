"""The default chunk budget of the Schwarz set-up follows the available memory."""

import sys
import types

import pytest

from scimba_jax.linear_approximation.solvers.schwarz import schwarz as sch

GB = 1 << 30


def _memory(monkeypatch, available):
    monkeypatch.setattr(sch, "available_memory", lambda: available)
    monkeypatch.delenv(sch.CHUNK_ENV, raising=False)


def test_a_quarter_of_the_available_memory_over_the_transients(monkeypatch):
    _memory(monkeypatch, 16 * GB)
    assert sch.chunk_bytes() == 1 * GB


def test_never_above_the_ceiling(monkeypatch):
    _memory(monkeypatch, 128 * GB)
    assert sch.chunk_bytes() == sch.CHUNK_BYTES_MAX == 2 * GB


def test_never_below_the_floor(monkeypatch):
    _memory(monkeypatch, 1 * GB)
    assert sch.chunk_bytes() == sch.CHUNK_BYTES == 512 << 20


def test_unreadable_memory_gives_the_floor(monkeypatch):
    _memory(monkeypatch, None)
    assert sch.chunk_bytes() == sch.CHUNK_BYTES


def test_the_environment_variable_overrides_the_budget(monkeypatch):
    _memory(monkeypatch, 64 * GB)
    monkeypatch.setenv(sch.CHUNK_ENV, "1024")
    assert sch.chunk_bytes() == 1 * GB
    # An explicit value is not raised to the floor.
    monkeypatch.setenv(sch.CHUNK_ENV, "100")
    assert sch.chunk_bytes() == 100 << 20


def test_psutil_is_used_when_installed_and_proc_otherwise(monkeypatch):
    fake = types.SimpleNamespace(
        virtual_memory=lambda: types.SimpleNamespace(available=8 * GB)
    )
    monkeypatch.setitem(sys.modules, "psutil", fake)
    assert sch.available_memory() == 8 * GB
    # Not installed: the import fails and the Linux file (or None) answers.
    monkeypatch.setitem(sys.modules, "psutil", None)
    result = sch.available_memory()
    assert result is None or result > 0


@pytest.mark.parametrize("width", [1000, 4000])
def test_the_chunk_size_is_the_budget_over_a_real_block(monkeypatch, width):
    _memory(monkeypatch, 16 * GB)
    patchset = types.SimpleNamespace(width=width)
    expected = max(1, (1 * GB) // (8 * width**2))
    assert sch.Schwarz()._chunk_size(patchset) == expected
    assert sch.Schwarz(chunk=3)._chunk_size(patchset) == 3
    monkeypatch.setenv(sch.CHUNK_ENV, "512")
    assert sch.Schwarz()._chunk_size(patchset) == max(1, (512 << 20) // (8 * width**2))
