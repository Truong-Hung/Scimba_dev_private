"""`solve_small`: the closed-form solve of a cell map's Jacobian vs `linalg.solve`."""

import jax
import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.meshes.mesh import solve_small

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("dim", [2, 3, 4])
def test_it_is_the_general_solve_to_rounding(dim):
    rng = np.random.default_rng(dim)
    matrix = scimba.xp.asarray(rng.normal(size=(dim, dim)) + 3.0 * np.eye(dim))
    rhs = scimba.xp.asarray(rng.normal(size=dim))
    assert np.allclose(
        solve_small(matrix, rhs),
        scimba.xp.linalg.solve(matrix, rhs),
        rtol=0,
        atol=1e-13,
    )


def test_it_differentiates_through_the_matrix():
    """What the basis gradient needs: ``d(J^-1 r)/dJ`` exact, no custom rule."""
    matrix = scimba.xp.array([[2.0, 0.5], [-0.3, 1.5]])
    rhs = scimba.xp.array([1.0, -2.0])
    ours = scimba.jacfwd(solve_small)(matrix, rhs)
    ref = scimba.jacfwd(scimba.xp.linalg.solve)(matrix, rhs)
    assert np.allclose(ours, ref, atol=1e-13)


def test_it_vmaps_and_jits():
    matrices = scimba.xp.stack([scimba.xp.eye(2) * (k + 1) for k in range(4)])
    rhs = scimba.xp.ones((4, 2))
    out = scimba.jit(scimba.vmap(solve_small))(matrices, rhs)
    assert np.allclose(out, 1.0 / scimba.xp.arange(1, 5)[:, None])
