"""Tests of the extensions and crops."""

import jax
import pytest

import scimba
from scimba_jax.neural_operator.layers.grid_based.padding import (
    PADDING_MODES,
    Cropping,
    Padding,
)

jax.config.update("jax_enable_x64", True)

KEY = scimba.random.key(0)


@pytest.mark.parametrize("mode", sorted(PADDING_MODES))
def test_cropping_undoes_padding(mode):
    """The basic contract: cropping gives back exactly the original field."""
    u = scimba.random.normal(KEY, (8, 8, 3))
    padded = Padding(2, (2, 3), mode)(u)
    assert padded.shape == (8 + 4, 8 + 6, 3)  # the channels are unchanged
    assert scimba.xp.allclose(Cropping(2, (2, 3))(padded), u)


def test_each_mode_extends_as_announced():
    """The six extensions, on a case small enough to read by eye."""
    u = scimba.xp.arange(1.0, 5.0).reshape(4, 1)
    expected = {
        "zeros": [0, 0, 1, 2, 3, 4, 0, 0],
        "even": [2, 1, 1, 2, 3, 4, 4, 3],
        "mirror": [3, 2, 1, 2, 3, 4, 3, 2],
        "odd": [-1, 0, 1, 2, 3, 4, 5, 6],
        "periodic": [3, 4, 1, 2, 3, 4, 1, 2],
        "edge": [1, 1, 1, 2, 3, 4, 4, 4],
    }
    for mode, values in expected.items():
        obtained = Padding(1, 2, mode)(u)[:, 0]
        assert scimba.xp.allclose(obtained, scimba.xp.array(values, dtype=float)), mode


def test_an_even_extension_tames_a_non_periodic_field():
    """Why these layers exist, measured.

    A ramp is far from periodic: seen by an FFT, it jumps from 1 to 0 at the
    seam, and its spectrum decays slowly. Extending it EVENLY makes the field
    continuous at the seam, and the energy in the high frequencies drops.
    This is what makes a truncation to the low modes acceptable.
    """
    n = 64
    ramp = scimba.xp.linspace(0.0, 1.0, n)[:, None]

    def high_frequency_fraction(field):
        spectrum = scimba.xp.abs(scimba.xp.fft.rfft(field[:, 0])) ** 2
        return float(spectrum[len(spectrum) // 2 :].sum() / spectrum[1:].sum())

    raw = high_frequency_fraction(ramp)
    extended = high_frequency_fraction(Padding(1, n // 2, "even")(ramp))
    assert extended < raw / 10.0


def test_widths_can_differ_per_axis_and_per_side():
    """One integer, one per axis, or a (before, after) pair per axis."""
    u = scimba.xp.zeros((4, 6, 2))
    assert Padding(2, 1)(u).shape == (6, 8, 2)
    assert Padding(2, (1, 2))(u).shape == (6, 10, 2)
    assert Padding(2, ((1, 0), (0, 3)))(u).shape == (5, 9, 2)


def test_layers_batch_under_vmap():
    """Written for one sample, they batch."""
    padding = Padding(2, 2, "even")
    assert scimba.vmap(padding)(scimba.xp.zeros((5, 8, 8, 3))).shape == (5, 12, 12, 3)


def test_bad_arguments_are_refused():
    """A misspelt mode and a width of the wrong length."""
    with pytest.raises(ValueError, match="unknown extension"):
        Padding(2, 1, "mirroir")
    with pytest.raises(ValueError, match="expected 2 widths"):
        Padding(2, (1, 2, 3))
