"""Slow runs moved from tests/test_jax/linear_approximation/test_fast_diagonalisation_smoother.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
from test_jax.linear_approximation.test_fast_diagonalisation_smoother import (
    _hierarchy,
    _scheme,
    xp,
)

from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearSolve


def bench_the_solution_is_the_direct_one():
    """MG-CG to rounding against the direct solve (mapped, quintic)."""
    hierarchy = _hierarchy("bs5", 2, 8, 2, "sector")
    fine = hierarchy.finest
    direct = EllipticFEscheme.solve(
        _scheme("bs5", 2, 8, "sector"), solver=LinearSolve()
    )
    b = (
        -type(fine.scheme)
        ._make_assembly_fn()(fine.scheme, fine.scheme._initial_dofs())
        .reshape(-1)
    )
    mg = MG(hierarchy)
    u, _, _ = cg_lax(
        fine.matvec, b, tol=1e-14 * float(xp.linalg.norm(b)), precond=mg.build()
    )
    expected = np.asarray(direct.variables.dofsl).reshape(-1)
    gap = np.max(np.abs(np.asarray(u) - expected)) / np.max(np.abs(expected))
    assert gap < 1e-10, gap
