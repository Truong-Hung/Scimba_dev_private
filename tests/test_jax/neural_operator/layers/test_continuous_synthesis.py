"""Tests des syntheses spectrales continues."""

import jax
import pytest

import scimba
from scimba_jax.neural_operator.layers.continuous.spectral_synthesis import (
    ContinuousCosineSynthesis,
    ContinuousFourierSynthesis,
    ContinuousSineSynthesis,
)
from scimba_jax.neural_operator.layers.grid_based.spectral_transforms import (
    CosineTransform,
    FourierTransform,
    InverseCosineTransform,
    InverseFourierTransform,
    InverseSineTransform,
    SineTransform,
)

jax.config.update("jax_enable_x64", True)

KEY = scimba.random.key(0)

SHAPE = (8, 8)
BOUNDS = [(0.0, 1.0), (0.0, 1.0)]


def _families(n_modes=None):
    return (
        (
            FourierTransform(2, n_modes=n_modes),
            InverseFourierTransform(2, SHAPE, n_modes=n_modes),
            ContinuousFourierSynthesis(2, SHAPE, BOUNDS, n_modes=n_modes),
            "fourier",
        ),
        (
            CosineTransform(2, n_modes=n_modes),
            InverseCosineTransform(2, SHAPE, n_modes=n_modes),
            ContinuousCosineSynthesis(2, SHAPE, BOUNDS, n_modes=n_modes),
            "cosinus",
        ),
        (
            SineTransform(2, n_modes=n_modes),
            InverseSineTransform(2, SHAPE, n_modes=n_modes),
            ContinuousSineSynthesis(2, SHAPE, BOUNDS, n_modes=n_modes),
            "sinus",
        ),
    )


@pytest.mark.parametrize("forward, inverse, synthesis, name", _families())
def test_synthesis_at_the_nodes_is_the_discrete_inverse(
    forward, inverse, synthesis, name
):
    """LE contrat : sinon on n'evaluerait pas ce qu'on a entraine."""
    u = scimba.random.normal(KEY, (*SHAPE, 2))
    coefficients = forward(u)
    points = synthesis.nodes().reshape(-1, 2)
    obtained = scimba.vmap(lambda p: synthesis(coefficients, p))(points)
    assert scimba.xp.allclose(
        obtained.reshape(*SHAPE, 2), inverse(coefficients), atol=1e-12
    )


@pytest.mark.parametrize("forward, inverse, synthesis, name", _families(n_modes=3))
def test_the_contract_holds_under_truncation_too(forward, inverse, synthesis, name):
    """Tronquer les coefficients ne doit pas desaccorder les deux chemins."""
    u = scimba.random.normal(KEY, (*SHAPE, 2))
    coefficients = forward(u)
    points = synthesis.nodes().reshape(-1, 2)
    obtained = scimba.vmap(lambda p: synthesis(coefficients, p))(points)
    assert scimba.xp.allclose(
        obtained.reshape(*SHAPE, 2), inverse(coefficients), atol=1e-12
    )


def test_the_synthesis_is_differentiable_in_x():
    """C'est toute la raison d'etre : un residu d'EDP devient calculable.

    Verifie contre la derivee analytique d'un mode de Fourier pur.
    """
    shape = (16,)
    synthesis = ContinuousFourierSynthesis(1, shape, [(0.0, 1.0)])
    mode = 3
    field = scimba.xp.cos(
        2.0 * scimba.xp.pi * mode * scimba.xp.arange(shape[0]) / shape[0]
    )[:, None]
    coefficients = FourierTransform(1)(field)

    point = scimba.xp.array([0.137])
    gradient = scimba.jacobian(lambda p: synthesis(coefficients, p))(point)[0, 0]
    expected = (
        -2.0 * scimba.xp.pi * mode * scimba.xp.sin(2.0 * scimba.xp.pi * mode * point[0])
    )
    assert scimba.xp.allclose(gradient, expected, atol=1e-10)


def test_the_three_families_do_not_share_their_nodes():
    """Un piege : se tromper de convention decale le champ sans rien lever."""
    fourier = ContinuousFourierSynthesis(1, (4,), [(0.0, 1.0)]).nodes()[:, 0]
    cosine = ContinuousCosineSynthesis(1, (4,), [(0.0, 1.0)]).nodes()[:, 0]
    sine = ContinuousSineSynthesis(1, (4,), [(0.0, 1.0)]).nodes()[:, 0]
    assert scimba.xp.allclose(fourier, scimba.xp.array([0.0, 0.25, 0.5, 0.75]))
    assert scimba.xp.allclose(cosine, scimba.xp.array([0.125, 0.375, 0.625, 0.875]))
    assert scimba.xp.allclose(sine, scimba.xp.array([0.2, 0.4, 0.6, 0.8]))


def test_evaluation_at_scattered_points():
    """Elle repond n'importe ou, pas seulement sur une grille."""
    synthesis = ContinuousFourierSynthesis(2, SHAPE, BOUNDS)
    coefficients = FourierTransform(2)(scimba.random.normal(KEY, (*SHAPE, 3)))
    points = scimba.random.uniform(KEY, (17, 2))
    assert scimba.vmap(lambda p: synthesis(coefficients, p))(points).shape == (17, 3)


def test_a_mismatched_shape_is_refused():
    """shape et bounds doivent decrire le meme nombre d'axes que dim."""
    with pytest.raises(ValueError, match="decrire 2 axes"):
        ContinuousFourierSynthesis(2, (8,), BOUNDS)


# ── La moitie DIRECTE : l'analyse, pour l'encodeur ───────────────────────────

from scimba_jax.neural_operator.layers.continuous.spectral_synthesis import (  # noqa: E402
    ContinuousCosineAnalysis,
    ContinuousFourierAnalysis,
    ContinuousSineAnalysis,
)


def _analyses():
    return (
        (FourierTransform(2), ContinuousFourierAnalysis(2, SHAPE, BOUNDS), "fourier"),
        (CosineTransform(2), ContinuousCosineAnalysis(2, SHAPE, BOUNDS), "cosinus"),
        (SineTransform(2), ContinuousSineAnalysis(2, SHAPE, BOUNDS), "sinus"),
    )


@pytest.mark.parametrize("forward, analysis, name", _analyses())
def test_analysis_at_the_nodes_is_the_discrete_transform(forward, analysis, name):
    """Le contrat symetrique de celui de la synthese.

    Avec des poids unitaires aux noeuds, la quadrature EST la somme discrete.
    """
    u = scimba.random.normal(KEY, (*SHAPE, 2))
    points = analysis.nodes().reshape(-1, 2)
    obtained = analysis(u.reshape(-1, 2), points)
    assert scimba.xp.allclose(obtained, forward(u), atol=1e-12)


def test_analysis_then_synthesis_is_the_identity_at_the_nodes():
    """Encoder puis decoder rend le champ, ce qui boucle les deux moities."""
    analysis = ContinuousFourierAnalysis(2, SHAPE, BOUNDS)
    synthesis = ContinuousFourierSynthesis(2, SHAPE, BOUNDS)
    u = scimba.random.normal(KEY, (*SHAPE, 2))
    points = analysis.nodes().reshape(-1, 2)
    coefficients = analysis(u.reshape(-1, 2), points)
    obtained = scimba.vmap(lambda p: synthesis(coefficients, p))(points)
    assert scimba.xp.allclose(obtained.reshape(*SHAPE, 2), u, atol=1e-12)


def test_the_quadrature_weights_are_used():
    """Sinon l'argument ne servirait a rien sur un maillage non uniforme."""
    analysis = ContinuousCosineAnalysis(2, SHAPE, BOUNDS)
    points = analysis.nodes().reshape(-1, 2)
    values = scimba.random.normal(KEY, (points.shape[0], 1))
    uniform = analysis(values, points)
    weighted = analysis(
        values, points, weights=scimba.xp.linspace(0.5, 1.5, points.shape[0])
    )
    assert not scimba.xp.allclose(uniform, weighted)


def test_analysis_accepts_scattered_points():
    """Le point de la version continue : elle n'exige pas la grille."""
    analysis = ContinuousFourierAnalysis(2, SHAPE, BOUNDS, n_modes=3)
    points = scimba.random.uniform(KEY, (23, 2))
    values = scimba.random.normal(KEY, (23, 2))
    assert analysis(values, points).shape == (5, 3, 2)  # 2*3-1 puis 3
