"""Slow checks moved out of unit tests (over 10 s cold)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_fourier_toroidal_fem import (
    TWO_PI,
    _solve_dg,
    _solve_disk_dg,
    _solve_disk_fem,
    _space,
    _TorusDiffusion,
)

import scimba
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
)
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.time_discrete.butcher_tableau import build_pareschi_russo_tableau


@pytest.mark.parametrize("solve", [_solve_disk_fem, _solve_disk_dg])
def bench_the_torus_poisson_error_on_an_unstructured_disk(solve):
    """O-grid disk (20 curved cells) x modes, FEM and SIPG.

    Measured at level 2: FEM 1.4e-4, DG 1.3e-4 (level 1, 5 cells: 2.0e-3; the
    ratio ~15 is a convergence study, kept out of the tests).
    """
    assert solve(2) < 2e-4


def bench_a_declared_linear_operator_gives_the_same_trajectory_on_a_tensor_space():
    """Section x Fourier modes: ``linear_operator=True`` equals the assembled path.

    The sum-factorised space used to default to ``"jvp"``, which silently
    ignored the declaration; with ``"blocks"`` everywhere the stored operator
    is used, and the stage residual built from it must be the true one.
    """
    variables = _space(2, modes=(0, 1), n_phi=5)

    def trajectory(**kwargs):
        scheme = TimeDiscreteFEscheme(
            spatial_weak_form_factory=_TorusDiffusion(),
            variables=variables,
            butcher_tableau=build_pareschi_russo_tableau(),
            dt=1e-2,
            solver=LinearKrylov(tol=1e-13),
            **kwargs,
        )

        def initial(x):
            blob = scimba.xp.exp(-20.0 * ((x[0] - 1.5) ** 2 + (x[1] - 0.5) ** 2))
            return blob * (1.0 + scimba.xp.cos(x[2]))

        dofsl = scheme.initialize(initial)
        return scheme.solve(dofsl, t0=0.0, nt=3, keep_history=False)[0]

    reference = trajectory()
    declared = trajectory(linear_operator=True)
    error = np.linalg.norm(declared - reference) / np.linalg.norm(reference)
    assert error < 1e-10


def bench_the_torus_poisson_error_in_dg_too():
    """P2 Taylor x modes, SIPG: the same manufactured solution (the rate under
    refinement is a convergence study, kept out of the tests)."""
    assert _solve_dg(4) < 5e-3  # bound not probed at this size


def bench_a_section_polynomial_times_modes_is_projected_exactly():
    """``g(R, Z) (1 + cos(phi) + sin(2 phi))``, ``g`` in Q2: exact (1 cell)."""
    variables = _space(1)

    def f(x):
        # batched, as `project` calls it: (n, 3) -> (n, 1)
        r, z, phi = x[:, 0], x[:, 1], x[:, 2]
        g = r**2 - r * z + 0.5 * z**2
        modes = 1.0 + scimba.xp.cos(phi) + scimba.xp.sin(2 * phi)
        return (g * modes)[:, None]

    variables.project(f)
    rng = np.random.default_rng(0)
    points = np.stack(
        [rng.uniform(1, 2, 20), rng.uniform(0, 1, 20), rng.uniform(0, TWO_PI, 20)], -1
    )
    got = np.asarray(variables.evaluate(scimba.xp.asarray(points)))[:, 0]
    want = np.asarray(f(scimba.xp.asarray(points)))[:, 0]
    np.testing.assert_allclose(got, want, atol=1e-10)
