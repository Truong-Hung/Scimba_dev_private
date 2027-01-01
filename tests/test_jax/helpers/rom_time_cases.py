"""The time-dependent test problems shared by the T1 tests.

Module-level functions: stable identities.

- heat 2D (linear): ``u_t - div(kappa grad u) = s g(x)``, homogeneous Dirichlet;
  ``mu = (kappa, s)``;
- nonlinear diffusion 2D: ``u_t - div((1 + mu_0 u^2) grad u) = 10 mu_1 g(x)``;
- viscous Burgers 1D: ``u_t + u u_x - nu u_xx = 0``; ``mu = (a, nu)``,
  ``u_0 = a sin(pi x)``.

The FE spaces are the ``shared`` data of the problems (their size is the only
thing that changes between two FOM sizes).
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.rom.time_snapshots import TimeProblem
from scimba_jax.utils.scimba_pytree import ScimbaPytree


def space(n_cells, dim=2):
    """A Q1 / P1 FE space on the unit cube with ``n_cells`` per direction."""
    mesh = cartesian_mesh(n_cells=(n_cells,) * dim, quad_order=3)
    return VariablesFE(basis=lagrange_basis(mesh, 1, by_logical=False), nb_variables=1)


def nodes(variables):
    """The coordinates of the DOFs, ``(N, dim)``."""
    return np.asarray(
        variables.boundary_dof_positions(np.arange(variables.n_nodes_total))
    )


def zero(x):
    return scimba.xp.zeros(1)


class Source(ScimbaPytree):
    """``10 s exp(-|x - 0.6|^2 / 0.1)`` (``s = mu[1]``)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d = x - 0.6
        return 10.0 * self.mu[1] * scimba.xp.exp(-(d @ d) / 0.1)


class Kappa(ScimbaPytree):
    """``kappa I`` (``kappa = mu[0]``)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        return self.mu[0] * scimba.xp.eye(2)


class Conductivity(ScimbaPytree):
    """``(1 + mu_0 u^2) I``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u):
        return (1.0 + self.mu[0] * u[0] * u[0]) * scimba.xp.eye(2)


class Viscosity(ScimbaPytree):
    """``nu I`` in 1D (``nu = mu[1]``)."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x, u):
        return self.mu[1] * scimba.xp.eye(1)


def velocity(x, u):
    """The Burgers transport ``b = u``."""
    return u


def build_heat(variables, mu, t):
    form = EllipticWeakForm(dim=2, A=Kappa(mu), f=Source(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def build_heat_free(variables, mu, t):
    """The heat equation without source (for DMD: a linear autonomous system)."""
    form = EllipticWeakForm(dim=2, A=Kappa(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def build_heat_stationary(variables, mu):
    """The heat scheme without time (a stationary ``ParametricProblem`` build)."""
    return build_heat(variables, mu, 0.0)


def build_nl_diffusion(variables, mu, t):
    form = NLEllipticWeakForm(dim=2, A=Conductivity(mu), f=Source(mu))
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def build_burgers(variables, mu, t):
    form = NLEllipticWeakForm(dim=1, A=Viscosity(mu), b=velocity)
    return EllipticFEscheme(
        AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=zero), variables
    )


def initial_bump(variables, mu):
    """``sin(pi x) sin(pi y)`` (in 2D)."""
    x = nodes(variables)
    return scimba.xp.asarray(np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1]))


def initial_asymmetric(variables, mu):
    """``(1 + 0.5 x) sin(pi x) sin(pi y)``: not symmetric in ``x <-> y``."""
    x = nodes(variables)
    return scimba.xp.asarray(
        (1.0 + 0.5 * x[:, 0]) * np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1])
    )


def initial_burgers(variables, mu):
    """``a sin(pi x)``."""
    x = nodes(variables)
    return mu[0] * scimba.xp.asarray(np.sin(np.pi * x[:, 0]))


def heat(n_cells):
    return TimeProblem(build_heat, initial_asymmetric, space(n_cells))


def heat_free(n_cells):
    return TimeProblem(build_heat_free, initial_asymmetric, space(n_cells))


def nl_diffusion(n_cells):
    return TimeProblem(build_nl_diffusion, initial_bump, space(n_cells))


def burgers(n_cells):
    return TimeProblem(build_burgers, initial_burgers, space(n_cells, dim=1))


def uniform(seed, low, high, n):
    rng = np.random.default_rng(seed)
    return scimba.xp.asarray(rng.uniform(low, high, (n, len(low))))
