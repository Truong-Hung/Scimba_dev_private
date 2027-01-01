"""``newton_krylov_relinearised`` reports the residual of the iterate it returns.

Each jitted step returns ``||F(u_k)||``, the norm BEFORE its update; the loop
used to stop on it and return ``u_{k+1}``: one step more than needed, and a
reported residual that belonged to the previous iterate.
"""

import numpy as np
from test_jax.linear_approximation.test_multigrid import _nonlinear_scheme

import scimba
from scimba_jax.linear_approximation.solvers.multigrid import (
    MG,
    newton_krylov_relinearised,
)
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)


def _setup():
    hierarchy = build_hierarchy_structured(_nonlinear_scheme, (6, 6), 2)
    scheme = hierarchy.finest.scheme
    return scheme, MG(hierarchy, DampedJacobiSmoother(omega=0.6))


def _residual_norm(scheme, dofsl):
    assembly = type(scheme)._make_assembly_fn()
    return float(scimba.xp.linalg.norm(assembly(scheme, dofsl)))


def test_an_already_converged_start_takes_no_step():
    scheme, mg = _setup()
    start = scheme._initial_dofs()
    dofsl, n_newton, n_krylov, norm = newton_krylov_relinearised(
        scheme, start, mg, tol=1e30, max_iter=5
    )
    assert n_newton == 0 and n_krylov == 0
    assert np.array_equal(np.asarray(dofsl), np.asarray(start))
    assert abs(norm - _residual_norm(scheme, start)) < 1e-12 * max(1.0, norm)


def test_the_reported_norm_is_the_returned_iterate_s():
    scheme, mg = _setup()
    dofsl, n_newton, _, norm = newton_krylov_relinearised(
        scheme, scheme._initial_dofs(), mg, tol=1e-6, max_iter=20
    )
    assert norm <= 1e-6 and n_newton >= 1
    assert abs(norm - _residual_norm(scheme, dofsl)) <= 1e-6 * norm + 1e-15
