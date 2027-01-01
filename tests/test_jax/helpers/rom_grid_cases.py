"""A 2D moving bump on nested Q1 grids, for the convolutional and graph manifolds (M3).

``-eps lap u + u = g(|x - mu|/w)`` on the unit square, homogeneous Dirichlet,
``mu in [0.3, 0.7]^2`` the position of the bump. Module-level functions: stable
identities. ``space(n)`` is the Q1 space of ``n x n`` cells.
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.newton import NewtonSolver
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.rom.problem import ParametricProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree

EPS, WIDTH = 5e-3, 0.15
LOW, HIGH = [0.3, 0.3], [0.7, 0.7]


def space(n):
    """The Q1 space of ``n x n`` cells."""
    mesh = cartesian_mesh(n_cells=(n, n), quad_order=3)
    return VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)


def zero(x):
    return scimba.xp.zeros(1)


class Bump(ScimbaPytree):
    """``exp(-|x - mu|^2 / w^2)``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d = x - self.mu
        return scimba.xp.exp(-scimba.xp.sum(d * d) / WIDTH**2)


def diffusion(x, u):
    return EPS * scimba.xp.eye(2)


def reaction(x, u):
    return scimba.xp.ones(())


def build_bump(variables, mu):
    form = NLEllipticWeakForm(dim=2, A=diffusion, c=reaction, f=Bump(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def bump(n=16):
    """The parametric problem on ``n x n`` cells."""
    return ParametricProblem(
        build_bump,
        shared=space(n),
        solver=NewtonSolver(max_iter=20, tol=1e-12),
        matrix_free=False,
    )


def uniform(seed, n):
    """``n`` parameters in the box, ``(n, 2)``."""
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(LOW, HIGH, (n, 2)))
