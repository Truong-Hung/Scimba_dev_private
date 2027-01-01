"""Slow runs moved from tests/test_jax/linear_approximation/test_multigrid_vector_element.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_multigrid_vector_element import (
    DIM,
    _cycle_rate,
    _potential,
    _vector_space,
    hierarchies,
    rediscretised,
)

import scimba
from scimba_jax.linear_approximation.basis.derham import discrete_gradient
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import HiptmairSmoother
from scimba_jax.linear_approximation.transfer.vector_element import (
    VectorElementTransfer,
)


@pytest.mark.parametrize("family", ["rt", "nedelec"])
@pytest.mark.parametrize("n_coarse", [2])
def bench_the_vector_prolongation_is_exact(family, n_coarse):
    """Un champ grossier EST dans l'espace fin, donc le prolonger ne l'approche pas.

    C'est ce qui distingue ce transfert d'une interpolation : il n'y a rien à
    interpoler, et un écart au-delà de l'arrondi voudrait dire que les deux
    niveaux ne sont pas emboîtés.
    """
    coarse = _vector_space(n_coarse, family)
    fine = _vector_space(2 * n_coarse, family)
    transfer = VectorElementTransfer(coarse, fine)

    dofs = scimba.xp.asarray(np.random.default_rng(1).normal(size=coarse.dofsl.shape))
    prolonged = transfer.prolong(dofs)
    points = scimba.xp.asarray(
        np.random.default_rng(7).uniform(0.03, 0.97, size=(200, DIM))
    )
    before = scimba.vmap(lambda p: coarse.local_evaluate_pure(coarse, dofs, p))(points)
    after = scimba.vmap(lambda p: fine.local_evaluate_pure(fine, prolonged, p))(points)
    assert (
        float(scimba.xp.abs(before - after).max() / scimba.xp.abs(before).max()) < 1e-12
    )


def bench_a_rediscretised_coarse_operator_converges_like_galerkin(
    rediscretised, hierarchies
):
    """Rediscretising the coarse level does NOT break the vector cycle.

    This test used to assert the opposite -- a factor 2.7 (8x8) to 10.5
    (16x16) PER CYCLE, blamed on "rediscretising does not commute with the
    transfer". The cause was elsewhere: the cycle restricted a residual that
    was not zero on the coarse CONSTRAINED faces, the coarse identity rows
    returned it as a correction, and the prolongation (``P = 0.25`` from a
    coarse boundary face onto its fine interior neighbours) injected it into
    the fine interior. Since ``MG._cycle`` zeroes the residual on the fine
    constrained dofs before restricting AND the coarse right-hand side on the
    coarse ones (2026-09-24), the coarse problem lives on the functions that
    vanish on the boundary, and both coarse operators give the same rate:
    0.328 / 0.328 at 8x8, 0.319 / 0.319 at 16x16 (Galerkin / rediscretised).
    """
    smoother = HiptmairSmoother(_potential, omega=0.25, omega_aux=1.0)
    rate_rediscretised = _cycle_rate(
        MG(rediscretised, smoother, nu_pre=2, nu_post=2), rediscretised.finest.n_dofs
    )
    galerkin = hierarchies[2]
    rate_galerkin = _cycle_rate(
        MG(galerkin, smoother, nu_pre=2, nu_post=2), galerkin.finest.n_dofs
    )
    assert rate_rediscretised < 0.5
    assert abs(rate_rediscretised - rate_galerkin) < 0.05


@pytest.mark.parametrize("family,expect_rot", [("rt", True), ("nedelec", False)])
@pytest.mark.parametrize("n_cells", [2])
def bench_the_discrete_gradient_is_the_incidence_matrix(family, expect_rot, n_cells):
    """``G`` n'a que des ``0`` et des ``±1``, deux par colonne, et rien de vide.

    ⚠ C'est le test qui attrape les deux bugs d'échantillonnage que ce fichier a
    coûtés, et aucun contrôle de résidu ne les attrapait. Un moindre carré
    sous-déterminé a un résidu NUL par construction ; et un tirage uniforme
    global, sur un maillage fin, laisse certaines fonctions de base sans point
    dans leur support -- ``G`` sortait alors avec un continuum de valeurs au
    lieu de ``±1`` et des colonnes entièrement vides. Les valeurs et le compte
    d'entrées le disent, le résidu non.
    """
    space = _vector_space(n_cells, family)
    matrix, rotate = discrete_gradient(_potential(space.mesh), space)

    assert rotate is expect_rot
    nonzero = np.abs(matrix) > 1e-10
    found = np.unique(np.round(matrix[nonzero], 8))
    assert np.allclose(found, np.array([-1.0, 1.0])), f"valeurs trouvees : {found}"
    per_column = nonzero.sum(axis=0)
    assert per_column.min() >= 2
    assert per_column.max() <= 4
