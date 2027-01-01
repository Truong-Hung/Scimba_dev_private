"""The elliptic test problems of the manifold phase (M1).

- moving pulse 1D: ``-eps u'' + u = g((x - mu_0) / w)`` on the unit segment,
  ``g`` a Gaussian, homogeneous Dirichlet; ``mu = (mu_0,)`` the position of the
  pulse. The solution translates with ``mu``: the Kolmogorov width of the
  family decays slowly, the case a quadratic manifold is made for.
- nonlinear variant: ``-div((1 + 0.5 u^2) eps grad u) + u = g``.

Module-level functions: stable identities. The FE space is the ``shared``
data of the problem (its size is the only thing that changes between two FOM
sizes).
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

EPS, WIDTH = 2e-3, 0.06
LOW, HIGH = [0.25], [0.75]


def space(n_cells):
    """A P1 FE space on the unit segment."""
    mesh = cartesian_mesh(n_cells=(n_cells,), quad_order=3)
    return VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)


def zero(x):
    return scimba.xp.zeros(1)


class Pulse(ScimbaPytree):
    """``exp(-((x - mu_0) / w)^2)``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d = (x[0] - self.mu[0]) / WIDTH
        return scimba.xp.exp(-d * d)


def diffusion(x, u):
    return EPS * scimba.xp.eye(1)


def nl_diffusion(x, u):
    return EPS * (1.0 + 0.5 * u[0] * u[0]) * scimba.xp.eye(1)


def reaction(x, u):
    return scimba.xp.ones(())


def build_pulse(variables, mu):
    form = NLEllipticWeakForm(dim=1, A=diffusion, c=reaction, f=Pulse(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def build_nl_pulse(variables, mu):
    form = NLEllipticWeakForm(dim=1, A=nl_diffusion, c=reaction, f=Pulse(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def pulse(n_cells=200, nonlinear=False):
    """The parametric problem of an FOM of ``n_cells`` cells."""
    return ParametricProblem(
        build_nl_pulse if nonlinear else build_pulse,
        shared=space(n_cells),
        solver=NewtonSolver(max_iter=20, tol=1e-12),
        matrix_free=False,
    )


def uniform(seed, n):
    """``n`` parameters in the box, ``(n, 1)``."""
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(LOW, HIGH, (n, 1)))


def grid(n):
    """``n`` equispaced parameters (training), ``(n, 1)``."""
    return scimba.xp.asarray(np.linspace(LOW[0], HIGH[0], n)[:, None])
