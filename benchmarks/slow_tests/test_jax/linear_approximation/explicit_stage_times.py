"""Slow runs moved from tests/test_jax/linear_approximation/test_explicit_stage_times.py (each took more than 10 s)."""

import pytest
from test_jax.linear_approximation.test_explicit_stage_times import (
    LaplacianWeakForm,
    TimeDiscreteFEscheme,
    _galerkin_scheme,
    _max_error,
    _max_error_of,
    _mesh,
    _u_exact,
    build_explicit_euler_tableau,
    np,
    scimba,
)


@pytest.mark.parametrize("kind", ["fem", "dg"])
def bench_explicit_euler_reads_the_dirichlet_datum_at_the_new_time(kind):
    """``u = (1 + x) t`` is reproduced: no one-step lag of ``g(t)``."""
    dt, nt = 2e-3, 5  # inside the stability limit of 4 P1 cells
    scheme = _galerkin_scheme(kind, dt)
    dofsl0 = scheme.initialize(_u_exact(0.0))
    scheme.solve(dofsl0, t0=0.0, nt=nt, keep_history=False)
    assert _max_error(scheme.variables, nt * dt) < 1e-10


from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space


def bench_explicit_euler_is_first_order_with_a_time_dependent_datum():
    """``u = (1 + x) sin(3 t)``: halving ``dt`` halves the error at ``T``."""

    def exact(t):
        return lambda x: scimba.xp.reshape(
            (1.0 + x[..., 0]) * scimba.xp.sin(3.0 * t), (1,)
        )

    class _Source:
        def __call__(self, t):
            return LaplacianWeakForm(
                dim=1, f=lambda x: 3.0 * (1.0 + x[..., 0]) * scimba.xp.cos(3.0 * t)
            )

    errors = []
    for nt in (25, 50, 100):
        dt = 0.05 / nt * 10  # T = 0.5
        mesh = _mesh(4)
        scheme = TimeDiscreteFEscheme(
            spatial_weak_form_factory=_Source(),
            variables=lagrange_space(mesh, 1, by_logical=False),
            butcher_tableau=build_explicit_euler_tableau(),
            dt=dt,
            dirichlet_factory=exact,
            mass_lumping=True,
        )
        scheme.solve(scheme.initialize(exact(0.0)), t0=0.0, nt=nt, keep_history=False)
        errors.append(_max_error_of(scheme.variables, exact(0.5)))
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(rates > 0.85), (errors, rates)
