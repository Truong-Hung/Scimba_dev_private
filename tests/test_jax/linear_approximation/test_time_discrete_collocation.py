"""Unit and solve tests for `TimeDiscreteCollocationScheme`.

Kept in the same spirit as `test_time_dependent_fe.py`: tiny kernel bases,
few centers, a handful of time steps, so the whole file runs in a few
seconds, while still covering:

- Constructor validation shared with `TimeDiscreteFEscheme`/
  `TimeDiscreteDGscheme` (IMEX rejection) -- see `ButcherTableau` and
  `TimeDiscreteCollocationScheme.__init__`.
- `initialize()` fits the initial condition onto the kernel coefficients (no
  `CollocationVariables.project`, unlike FE/DG -- this is itself a
  collocation solve, see `TimeDiscreteCollocationScheme.initialize`).
- The implicit-Euler and explicit-Euler (stage `a_ii == 0`) code paths of
  `_solve_stage`'s synthesized `_RKStageResidual`, checked against the heat
  equation's known exact solution.
- A regression test for the `ConcretizationTypeError` bug fixed by caching
  boundary domains in `VolumetricDomain._get_all_bc_domains` (see its
  docstring): the first stage solved from inside `solve()`'s `scimba.lax.scan`
  trace used to crash because `EllipticCollocationScheme` rebuilds a fresh
  physical model every stage, which re-triggered `Segment1D.full_bc_domain`'s
  `.item()` call from inside the trace.
- A regression test for a `TypeError` on any coupled (`basis_type="vec"`,
  `output_dim > 1`) collocation system: both `EllipticCollocationScheme.
  local_variables` and this module's own `_as_collocation_param_function`
  built the trial variable via `ParamVecFunction(..., dims=...)`, but
  `ParamVecFunction.__init__` (unlike `ParamScalarFunction`/
  `ParamFieldFunction`) actually names that parameter `dim` (singular) --
  every existing collocation test/example only ever used a scalar/field
  basis, so nothing exercised the "vec" branch of either call site before
  this test (and ``examples_jax/kernel/time_dependent/
  2d_wave_equation_system.py``) did.
"""

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.time_discrete_collocation_scheme import (  # noqa: E501
    TimeDiscreteCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianResidual
from scimba_jax.time_discrete.butcher_tableau import (
    build_imex_euler_tableau,
    build_implicit_euler_tableau,
)

DIM = 1


def make_variables(n_points, sigma_factor=3.0):
    spacing = 1.0 / (n_points - 1)
    x_centers = scimba.xp.linspace(0.0, 1.0, n_points).reshape(-1, 1)
    basis = KernelBasis(
        dim=DIM,
        output_dim=1,
        kernel_function=GaussianKernel(sigma=sigma_factor * spacing),
        centers=x_centers,
        basis_type="scalar",
    )
    return CollocationVariables(basis=basis, nb_variables=1), x_centers


def relative_l2_vs_exact(variables, exact_fn, n_eval=200):
    """Relative L2 error of `variables.dofsl` against `exact_fn`, by trapezoid rule."""
    xs = scimba.xp.linspace(0.0, 1.0, n_eval)
    u_h = scimba.vmap(lambda x: variables.evaluate(x[None]))(xs)[:, 0]
    u_ex = scimba.vmap(exact_fn)(xs)
    err = scimba.xp.sqrt(scimba.xp.trapezoid((u_h - u_ex) ** 2, xs))
    norm = scimba.xp.sqrt(scimba.xp.trapezoid(u_ex**2, xs))
    return float(err / norm)


# ── Heat equation: du/dt - u_xx = 0, u(0,t) = u(1,t) = 0, u0 = sin(pi x) ────
# Exact solution: u(x, t) = exp(-pi^2 t) sin(pi x).


def u0_heat(x, mu=None):
    return scimba.xp.sin(scimba.xp.pi * x)


def _heat_scheme(butcher_tableau, dt, n_points=12, sigma_factor=3.0):
    variables, x_centers = make_variables(n_points, sigma_factor)
    domain = Segment1D(scimba.xp.array([[0.0, 1.0]]), is_main_domain=True)
    x_centers_bc = scimba.xp.array([[0.0], [1.0]])
    return TimeDiscreteCollocationScheme(
        spatial_residual_factory=lambda t: LaplacianResidual(
            domain=domain, f_rhs=lambda x, mu: scimba.xp.zeros(())
        ),
        variables=variables,
        collocation_points=x_centers,
        bc_collocation_points=x_centers_bc,
        main_domain=domain,
        butcher_tableau=butcher_tableau,
        dt=dt,
        dirichlet_factory=lambda t: (lambda x, n, mu: scimba.xp.zeros(1)),
    )


def test_imex_tableau_rejected():
    with pytest.raises(AssertionError):
        _heat_scheme(build_imex_euler_tableau(), dt=0.01)


def test_initialize_fits_initial_condition():
    scheme = _heat_scheme(build_implicit_euler_tableau(), dt=0.01)
    dofsl_init = scheme.initialize(u0_heat)
    assert dofsl_init is scheme.variables.dofsl
    assert not scimba.xp.allclose(dofsl_init, 0.0)
    assert relative_l2_vs_exact(scheme.variables, lambda x: u0_heat(x)) < 1e-2


# ── Coupled ("vec", output_dim=2) system: two decoupled heat equations ─────
# du1/dt = D1 u1_xx, du2/dt = D2 u2_xx, both zero Dirichlet, on one shared
# basis/coefficient array -- the DG/FEM "one out_dim=2 space" pattern,
# exercising the ParamVecFunction(dim=...) code path regression-tested above.

D1, D2 = 1.0, 0.5
