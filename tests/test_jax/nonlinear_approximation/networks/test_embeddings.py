"""The networks' input embeddings: shapes, the property each one buys, the factory."""

import numpy as np
import pytest

import scimba
from scimba_jax.nonlinear_approximation.networks.embeddings import (
    BoxEmbedding,
    ComposedEmbedding,
    FourierEmbedding,
    IdentityEmbedding,
    NeumannEmbeddingOnSquare,
    PeriodicEmbedding,
    embedding_factory,
    get_axes,
)

KEY = scimba.random.key(0)


def test_get_axes_splits_embedded_from_the_rest():
    assert get_axes(None, 3) == ((0, 1, 2), ())
    assert get_axes((2,), 3) == ((2,), (0, 1))
    assert get_axes((0, 2), 3) == ((0, 2), (1,))


def test_identity_returns_its_input():
    x = scimba.xp.array([0.3, -1.0])
    emb = IdentityEmbedding(2)
    assert emb.out_size == 2 and np.array_equal(emb(x), x)


def test_periodic_embedding_is_periodic_and_has_the_announced_size():
    periods = scimba.xp.array([1.0, 2.0])
    emb = PeriodicEmbedding(KEY, 2, periods, axes=None, n_periodic_features=2)
    assert emb.out_size == 2 * 2 * 2
    x = scimba.xp.array([0.31, 0.77])
    assert np.allclose(emb(x), emb(x + periods), atol=1e-12)
    assert not np.allclose(emb(x), emb(x + 0.5 * periods))
    # only axis 1 embedded: axis 0 is passed through, out = 1 + 2
    partial = PeriodicEmbedding(KEY, 2, periods[1:], axes=(1,))
    assert partial.out_size == 3
    out = partial(x)
    assert float(out[0]) == pytest.approx(float(x[0]))
    assert np.allclose(out, partial(x + scimba.xp.array([0.0, 2.0])), atol=1e-12)


def test_fourier_embedding_keeps_the_input_and_adds_cos_sin_pairs():
    emb = FourierEmbedding(KEY, 2, 5, 1.0, None)
    x = scimba.xp.array([0.2, 0.9])
    out = emb(x)
    assert emb.out_size == 2 + 2 * 5 and out.shape == (12,)
    assert np.allclose(out[:2], x)
    # sines and cosines of INDEPENDENT frequency draws (two keys), all bounded
    features = out[2:]
    assert bool(scimba.xp.all(scimba.xp.abs(features) <= 1.0))
    assert not np.allclose(features[:5] ** 2 + features[5:] ** 2, 1.0)
    # two keys, two frequency draws: the embedding is a pytree with array leaves
    other = FourierEmbedding(scimba.random.key(1), 2, 5, 1.0, None)

    assert not np.allclose(other(x), out)
    assert len(scimba.tree_util.tree_leaves(emb)) >= 1


def test_neumann_embedding_has_zero_normal_derivative_on_the_square():
    bounds = scimba.xp.array([[0.0, 1.0], [0.0, 2.0]])
    emb = NeumannEmbeddingOnSquare(KEY, 2, bounds, None)
    jac = scimba.jacfwd(emb)
    for x in (scimba.xp.array([0.0, 0.7]), scimba.xp.array([1.0, 0.7])):
        assert np.allclose(jac(x)[:, 0], 0.0, atol=1e-12)  # d/dx0 on x0 faces
    for x in (scimba.xp.array([0.4, 0.0]), scimba.xp.array([0.4, 2.0])):
        assert np.allclose(jac(x)[:, 1], 0.0, atol=1e-12)
    assert not np.allclose(jac(scimba.xp.array([0.4, 0.7])), 0.0)


def test_the_factory_builds_every_kind_and_composes_them():
    assert isinstance(embedding_factory(KEY, None, 2), IdentityEmbedding)
    fourier = embedding_factory(KEY, "fourier", 2, n_fourier_features=3)
    assert isinstance(fourier, FourierEmbedding) and fourier.out_size == 8
    periodic = embedding_factory(KEY, "periodic", 2, periods=scimba.xp.ones(2))
    assert isinstance(periodic, PeriodicEmbedding)
    composed = embedding_factory(
        KEY, ("periodic", "fourier"), 2, periods=scimba.xp.ones(2), n_fourier_features=3
    )
    assert isinstance(composed, ComposedEmbedding)
    out = composed(scimba.xp.array([0.1, 0.4]))
    assert out.shape == (composed.out_size,)
    with pytest.raises(ValueError, match="n_fourier_features"):
        embedding_factory(KEY, "fourier", 2)
    with pytest.raises(ValueError, match="periods"):
        embedding_factory(KEY, "periodic", 2)
    with pytest.raises(ValueError, match="Unsupported"):
        embedding_factory(KEY, "spherical", 2)


def test_box_embedding_maps_the_box_onto_the_unit_cube_and_keeps_other_axes():
    """Corners of the embedded axes go to -1 and 1; a non-embedded axis is
    passed through in place; the factory builds it; equal settings compare
    equal (one compilation for two networks built alike)."""
    emb = BoxEmbedding(KEY, 3, ((-2.0, 2.0), (0.0, 12.0)), axes=(0, 2))
    lo, hi = scimba.xp.array([-2.0, 5.0, 0.0]), scimba.xp.array([2.0, 5.0, 12.0])
    np.testing.assert_allclose(emb(lo), [-1.0, 5.0, -1.0], atol=1e-15)
    np.testing.assert_allclose(emb(hi), [1.0, 5.0, 1.0], atol=1e-15)
    built = embedding_factory(
        KEY, "box", 3, domain_bounds=((-2.0, 2.0), (0.0, 12.0)), embedding_axes=(0, 2)
    )
    assert built == emb and built.out_size == 3
    with pytest.raises(ValueError, match="one row per"):
        BoxEmbedding(KEY, 3, ((0.0, 1.0),))
    with pytest.raises(ValueError, match="empty"):
        BoxEmbedding(KEY, 1, ((1.0, 1.0),))
    with pytest.raises(ValueError, match="domain_bounds"):
        embedding_factory(KEY, "box", 2)
