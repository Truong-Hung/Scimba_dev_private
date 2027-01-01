"""Preconditioners of a batch of parametric solves, built from each solved scheme.

``coloured_jacobi(..., per_solve=True)`` probes the diagonal of the operator
being solved (each parameter of ``solve_pure_batch`` its own);
``ScaledInverse`` reads its factor off the solved scheme (a Stokes Schur
``nu M_p^-1`` per viscosity).
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.schur import DiagonalInverse, ScaledInverse
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

pytestmark = pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX only")

SPACE = lagrange_space(
    cartesian_mesh(n_cells=(6, 6), quad_order=3), 1, by_logical=False
)


class Halves(ScimbaPytree):
    """``mu_0`` on the left half, ``mu_1`` on the right one."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return scimba.xp.where(x[0] < 0.5, self.mu[0], self.mu[1]) * scimba.xp.eye(2)


def _one(x):
    return scimba.xp.ones(())


def _zero1(x):
    return scimba.xp.zeros(1)


def build(_shared, mu):
    model = AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(dim=2, A=Halves(mu), f=_one), dirichlet=_zero1
    )
    return EllipticFEscheme(model, SPACE)


def _left_conductivity(scheme):
    return scheme.pde.weak_forms["main"].A.mu[0]


def test_scaled_inverse_reads_its_factor_off_the_scheme():
    inverse = ScaledInverse(DiagonalInverse(scimba.xp.full(3, 2.0)), _left_conductivity)
    with pytest.raises(ValueError, match="relinearise"):
        inverse.apply(scimba.xp.ones(3))
    with pytest.raises(ValueError, match="give it"):
        inverse.relinearised(None)

    @scimba.jit
    def batch(mus):
        def one(mu):
            return inverse.relinearised(None, None, build(None, mu)).apply(
                scimba.xp.ones(3)
            )

        return scimba.vmap(one)(mus)

    out = np.asarray(batch(scimba.xp.asarray([[3.0, 1.0], [5.0, 1.0]])))
    np.testing.assert_allclose(out, [[1.5] * 3, [2.5] * 3])
