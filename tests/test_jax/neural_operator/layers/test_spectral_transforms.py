"""Tests of the discrete spectral transforms."""

import jax
import pytest

import scimba
from scimba_jax.neural_operator.layers.grid_based.spectral_transforms import (
    CosineTransform,
    FourierTransform,
    InverseCosineTransform,
    InverseFourierTransform,
    InverseSineTransform,
    SineTransform,
    discrete_sine_transform,
)

jax.config.update("jax_enable_x64", True)

KEY = scimba.random.key(0)

N = 8


def _pairs(shape=(N, N)):
    return (
        (FourierTransform(2), InverseFourierTransform(2, shape), "fourier"),
        (CosineTransform(2), InverseCosineTransform(2, shape), "cosinus"),
        (SineTransform(2), InverseSineTransform(2, shape), "sinus"),
    )


@pytest.mark.parametrize("forward, inverse, name", _pairs())
def test_round_trip_is_the_identity(forward, inverse, name):
    """Without truncation, the inverse returns exactly the input."""
    u = scimba.random.normal(KEY, (N, N, 3))
    assert scimba.xp.allclose(inverse(forward(u)), u, atol=1e-12)


@pytest.mark.parametrize("forward, inverse, name", _pairs())
def test_a_band_limited_field_survives_truncation(forward, inverse, name):
    """Truncating loses nothing if the field has only low modes.

    The hardest test one can run on a truncation: we BUILD a band-limited
    field by zeroing the high modes, and the truncated round trip must then
    be exact.
    """
    keep = 3
    u = scimba.random.normal(KEY, (N, N, 2))
    spectrum = forward(u)
    # zero everything except the `keep` lowest frequencies of each axis
    truncating = type(forward)(2, n_modes=keep)
    padding = type(inverse)(2, (N, N), n_modes=keep)
    band_limited = padding(truncating(u))

    again = padding(truncating(band_limited))
    assert scimba.xp.allclose(again, band_limited, atol=1e-12)
    assert spectrum.shape != truncating(u).shape  # the truncation does change something


def test_fourier_recognises_its_own_eigenfunction():
    """A pure Fourier mode must give ONE single nonzero coefficient."""
    x = scimba.xp.arange(N) / N
    u = scimba.xp.cos(2.0 * scimba.xp.pi * 2.0 * x)[:, None]  # mode 2
    spectrum = scimba.xp.abs(FourierTransform(1)(u))[:, 0]
    assert scimba.xp.argmax(spectrum) == 2
    assert spectrum[2] > 1e3 * scimba.xp.max(scimba.xp.delete(spectrum, 2))


def test_sine_recognises_its_own_eigenfunction():
    """sin(pi j k / (n+1)) is an eigenvector of the DST-I: a single mode."""
    j = scimba.xp.arange(1, N + 1)
    u = scimba.xp.sin(scimba.xp.pi * j * 3 / (N + 1))[:, None]  # mode 3 (index 2)
    spectrum = scimba.xp.abs(SineTransform(1)(u))[:, 0]
    assert scimba.xp.argmax(spectrum) == 2
    assert spectrum[2] > 1e6 * scimba.xp.max(scimba.xp.delete(spectrum, 2))


def test_cosine_recognises_its_own_eigenfunction():
    """cos(pi (j + 1/2) k / n) is an eigenvector of the DCT-II."""
    j = scimba.xp.arange(N)
    u = scimba.xp.cos(scimba.xp.pi * (j + 0.5) * 3 / N)[:, None]
    spectrum = scimba.xp.abs(CosineTransform(1)(u))[:, 0]
    assert scimba.xp.argmax(spectrum) == 3
    assert spectrum[3] > 1e6 * scimba.xp.max(scimba.xp.delete(spectrum, 3))


def test_the_sine_transform_matches_the_exact_matrix():
    """The DST-I computed by odd extension IS the orthonormal matrix."""
    n = 7
    indices = scimba.xp.arange(1, n + 1)
    matrix = scimba.xp.sqrt(2.0 / (n + 1)) * scimba.xp.sin(
        scimba.xp.pi * scimba.xp.outer(indices, indices) / (n + 1)
    )
    u = scimba.random.normal(KEY, (n,))
    assert scimba.xp.allclose(
        discrete_sine_transform(u, axis=0), matrix @ u, atol=1e-12
    )
    # symmetric and orthogonal, hence involutive
    assert scimba.xp.allclose(matrix @ matrix, scimba.xp.eye(n), atol=1e-12)


def test_transforming_one_axis_only():
    """`axes` is used by the factorised FNO, which transforms axis by axis."""
    u = scimba.random.normal(KEY, (N, N, 2))
    forward = FourierTransform(2, axes=(0,))
    spectrum = forward(u)
    assert spectrum.shape == (N // 2 + 1, N, 2)  # only axis 0 is transformed
    back = InverseFourierTransform(2, (N, N), axes=(0,))(spectrum)
    assert scimba.xp.allclose(back, u, atol=1e-12)


def test_layers_batch_under_vmap():
    """Written for one sample, they batch under vmap."""
    forward = CosineTransform(2)
    batch = scimba.random.normal(KEY, (5, N, N, 2))
    assert scimba.vmap(forward)(batch).shape == (5, N, N, 2)


def test_wrong_axes_and_modes_are_refused():
    """Two input errors that must raise at construction."""
    with pytest.raises(ValueError, match="outside the 2 spatial axes"):
        FourierTransform(2, axes=(0, 5))
    with pytest.raises(ValueError, match="expected 2 mode values"):
        FourierTransform(2, n_modes=(3, 3, 3))
