"""Slow runs moved from tests/test_jax/linear_approximation/test_gk_products_options.py (each took more than 10 s)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_gk_products_options import (
    VariablesPatchSpace,
    _disk_exact,
    _disk_torus,
    _frame_exact,
    _frame_section,
    _jumps,
    _l2,
    _product_container,
    _solve,
    np,
    torch_vmap_over_maps,
    xp,
)

from scimba_jax.linear_approximation.solvers import smoothers
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.solvers.schwarz import GDSWCoarse
from scimba_jax.linear_approximation.transfer import (
    build_hierarchy_structured,
    transfer_between,
)


def bench_the_disk_torus_prolongation_reproduces_the_coarse_field():
    """2 then 4 cells per sector side; measured gap 5.8e-16."""
    coarse, fine = _disk_torus(2), _disk_torus(4)
    transfer = transfer_between(coarse, fine)
    rng = np.random.default_rng(0)
    g = xp.asarray(rng.standard_normal(coarse.n_dofs))
    g_fine = transfer.prolong(g)
    gap = 0.0
    for p, (c_part, f_part) in enumerate(zip(coarse.split(g), fine.split(g_fine))):
        v_c, v_f = coarse.schemes[p].variables, fine.schemes[p].variables
        x = v_c.mesh.mapping.local_mapping(xp.asarray(rng.random((40, 3))))
        v_c.dofsl = c_part.reshape(v_c.dofsl.shape)
        v_f.dofsl = f_part.reshape(v_f.dofsl.shape)
        a, b = np.asarray(v_c.evaluate(x)), np.asarray(v_f.evaluate(x))
        gap = max(gap, np.abs(a - b).max() / np.abs(a).max())
    assert gap < 1e-13, gap


@torch_vmap_over_maps
def bench_a_frame_section_times_fourier_modes_solves_as_the_generic_e():
    """The masterless frame ``E`` times the modes (left inverse of the
    product by small solves) against the generic builder's ``E`` on the same
    space: the same discrete solution (measured 1.3e-13 relative), and a C^1
    field across the element interfaces (gradient jump 3.9e-15)."""
    block, spaces, sides, framed, generic = _frame_section()
    by_frame = _product_container(block, spaces, sides, framed, _frame_exact)
    assert by_frame.apply_extraction.masters is None
    assert by_frame.apply_extraction.has_left_inverse
    by_builder = _product_container(block, spaces, sides, generic, _frame_exact)
    by_frame.solve(solver=LinearSolve())
    by_builder.solve(solver=LinearSolve())
    a = np.concatenate(
        [np.asarray(s.variables.dofsl).reshape(-1) for s in by_frame.schemes]
    )
    b = np.concatenate(
        [np.asarray(s.variables.dofsl).reshape(-1) for s in by_builder.schemes]
    )
    gap = np.abs(a - b).max() / np.abs(b).max()
    patches = [VariablesPatchSpace(v) for v in spaces]
    jump = _jumps(by_frame, block, patches, n_points=15)
    assert gap < 1e-10, gap
    assert jump < 1e-11, jump


@torch_vmap_over_maps
@pytest.mark.parametrize("coarse, cap", [(None, 30), (GDSWCoarse, 30)])
def bench_schwarz_through_the_frame_product(coarse, cap):
    """Schwarz-CG on the four product patches (overlap 1): the direct solution.

    Measured 14 (one level) and 16 (GDSW, its constant read off the gather
    rows: the frame weights are traced inside the solve) iterations.
    """
    block, spaces, sides, framed, _ = _frame_section()
    container = _product_container(block, spaces, sides, framed, _frame_exact)
    n_iter = _solve(container, coarse, 1e-10)
    flat = np.asarray(container.gather_global())
    direct = _product_container(block, spaces, sides, framed, _frame_exact)
    direct.solve(solver=LinearSolve())
    expected = np.asarray(direct.gather_global())
    assert np.abs(flat - expected).max() < 1e-8 * np.abs(expected).max()
    assert n_iter <= cap, n_iter


@torch_vmap_over_maps
def bench_the_disk_torus_solve_is_accurate():
    """2 cells per sector side, Schwarz-CG to 1e-11, one level with an error
    bound: measured L2 error 3.2e-2 (2.2e-3 at 4 cells, rate 3.87 like S9's
    disk; over the torus, the 2 pi of the measure included). The rate under
    refinement is a convergence study, kept out of the tests.
    """
    container = _disk_torus(2)
    _solve(container)
    error = _l2(container, _disk_exact)
    assert error < 4.5e-2, error


@torch_vmap_over_maps
def bench_multigrid_through_the_disk_product():
    """MG-CG V(2,2) damped Jacobi to 1e-8 on 2 levels (2 then 4 cells per sector
    side). Measured 15 / 18 on 2 / 3 levels (the C^0 pole on the 2D disk gives
    19 / 36: the C^1 pole and the modes do not degrade it); the level study is
    a benchmark, the test keeps 2 levels with a bound.
    """
    hierarchy = build_hierarchy_structured(lambda n: _disk_torus(n[0]), (4,), 2)
    fine = hierarchy.finest
    b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
    smoother = smoothers.DampedJacobiSmoother(omega=2.0 / 3.0)
    precond = MG(hierarchy, smoother, nu_pre=2, nu_post=2).build()
    u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=precond, max_iter=200)
    residual = float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b))
    assert residual < 1e-7, residual
    assert int(n_iter) <= 20, n_iter
