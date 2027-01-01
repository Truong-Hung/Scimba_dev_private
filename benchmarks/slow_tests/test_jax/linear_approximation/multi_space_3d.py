# ruff: noqa: F821
"""Convergence studies moved from tests/test_jax/linear_approximation/test_multi_space_3d.py (rates under refinement)."""

import pytest
import test_jax.linear_approximation.test_multi_space_3d as _src

globals().update(
    {
        k: v
        for k, v in vars(_src).items()
        if not k.startswith("__") and not k.startswith("test_")
    }
)


def bench_stokes_taylor_hood_rates():
    """Measured (velocity, pressure): 1.98e-1 / 2.00e-1, 2.87e-2 / 5.88e-2,
    3.68e-3 / 8.40e-3 at 2, 4, 8 cells; rates 2.79 / 1.77 then 2.96 / 2.81.
    Thresholds 2.5 and 1.5. The saddle solve is MINRES (the scheme's default),
    the pressure compared up to its mean."""
    errors = []
    for n in LEVELS:
        mesh = _mesh(n, 4)
        model = AbstractPhysicalWeakModel(dim=DIM)
        model.add_weak_form("main", StokesWeakForm(dim=DIM, f=_stokes_source))
        model.add_boundary_condition("0/boundary", Dirichlet(lambda x: xp.zeros(DIM)))
        scheme = EllipticSaddleScheme(
            model, [_lagrange(mesh, 2, DIM), _lagrange(mesh, 1)]
        )
        scheme = EllipticSaddleScheme.solve(
            scheme, tol=1e-11, max_iter=1, max_iter_linear=20000
        )
        velocity, pressure = scheme.variables_list
        errors.append(
            (
                _relative_l2(velocity, _stokes_velocity, n),
                _relative_l2(pressure, _stokes_pressure, n, centre=True),
            )
        )
    rate_u, rate_p = _rates(errors)
    assert rate_u > 2.5, errors
    assert rate_p > 1.5, errors


@pytest.mark.parametrize("order", [0, 1])
def bench_mixed_poisson_rates(order):
    """Measured rates (flux, potential) 2 -> 4 -> 8: k = 0 0.97 / 0.89 then
    1.00 / 0.98; k = 1 2.03 / 2.00 then 2.01 / 2.00. Threshold ``k + 1 - 0.25``
    (smallest margin 0.14)."""
    errors = []
    for n in LEVELS:
        mesh = _mesh(n, order + 3)
        model = AbstractPhysicalWeakModel(dim=DIM)
        model.add_weak_form("main", _MixedPoisson())
        scheme = EllipticSaddleScheme(
            model,
            [
                _vector("rt", order, mesh),
                _lagrange(mesh, order, dof_map=DiscontinuousDofMap),
            ],
        )
        flux, potential = _solve_dense(scheme)
        errors.append(
            (_relative_l2(flux, _flux, n), _relative_l2(potential, _potential, n))
        )
    assert (_rates(errors) > order + 1 - 0.25).all(), errors


@pytest.mark.parametrize("order", [0, 1])
def bench_maxwell_with_a_multiplier_rates(order):
    """Measured E errors 2 -> 4 -> 8: k = 0 0.265, 0.083, 0.032 (rates 1.68,
    1.35: from above toward 1); k = 1 0.033, 0.0048 (2.75). The multiplier
    vanishes up to quadrature: max |p_h| 1.7e-6 (k = 0) and 1.5e-8 (k = 1) at
    4 cells. Threshold ``k + 1 - 0.25`` on E, 1e-4 on p."""
    errors, multiplier = [], None
    for n in LEVELS:
        mesh = _mesh(n, order + 3)
        model = AbstractPhysicalWeakModel(dim=DIM)
        model.add_weak_form("main", _MaxwellMultiplier())
        model.add_boundary_condition("0/boundary", Dirichlet(lambda x: xp.zeros(DIM)))
        model.add_boundary_condition("1/boundary", Dirichlet(lambda x: xp.zeros(1)))
        scheme = EllipticSaddleScheme(
            model, [_vector("nedelec", order, mesh), _lagrange(mesh, order + 1)]
        )
        field, potential = _solve_dense(scheme)
        errors.append(_relative_l2(field, _electric, n))
        points = xp.asarray(np.random.default_rng(0).uniform(0.05, 0.95, (200, DIM)))
        multiplier = float(np.abs(np.asarray(potential.evaluate(points))).max())
    assert np.log2(errors[0] / errors[1]) > order + 1 - 0.25, errors
    assert multiplier < 1e-4
