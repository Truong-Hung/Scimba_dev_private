"""Slow runs moved from tests/test_jax/linear_approximation/test_parametric_preconditioners.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_parametric_preconditioners import build

import scimba
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import (
    SolveColouredJacobi,
    coloured_jacobi,
)


def bench_per_solve_jacobi_is_the_diagonal_of_each_scheme():
    mus = scimba.xp.asarray([[1.0, 1.0], [0.01, 1.0], [1.0, 100.0]])
    preconditioner = coloured_jacobi(build(None, mus[0]), per_solve=True)
    assert isinstance(preconditioner, SolveColouredJacobi)
    jvp = type(build(None, mus[0]))._make_jvp_base_fn()
    for mu in mus:
        scheme = build(None, mu)
        zeros = scheme._initial_dofs()
        apply = preconditioner.build(
            scheme, zeros, None, lambda x, v, _s=scheme: jvp(_s, x, v)
        )
        expected = coloured_jacobi(scheme).inverse
        np.testing.assert_allclose(
            np.asarray(apply(scimba.xp.ones(zeros.size))),
            np.asarray(expected),
            rtol=1e-13,
        )
    frozen = LinearKrylov(
        tol=1e-12, preconditioner=coloured_jacobi(build(None, mus[0]))
    )
    each = LinearKrylov(tol=1e-12, preconditioner=preconditioner)
    counts = {}
    for name, solver in (("frozen", frozen), ("each", each)):
        dofs, report = EllipticFEscheme.solve_pure_batch(
            build, None, mus, solver=solver
        )
        assert bool(np.all(np.asarray(report.converged)))
        counts[name] = np.asarray(report.n_linear)
        if name == "frozen":
            reference = np.asarray(dofs)
    print(
        f"\n[per-solve Jacobi] CG iterations frozen {counts['frozen']}, "
        f"each {counts['each']}"
    )
    np.testing.assert_allclose(np.asarray(dofs), reference, rtol=1e-8, atol=1e-12)
    assert counts["each"].sum() < counts["frozen"].sum()
