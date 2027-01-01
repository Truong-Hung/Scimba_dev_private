"""Slow runs moved from tests/test_jax/linear_approximation/test_weighted_extraction_paths.py (each took more than 10 s)."""

import numpy as np
import pytest
from test_jax.linear_approximation import test_patch_fast_diagonalisation as pfd_test
from test_jax.linear_approximation.test_weighted_extraction_paths import (
    _frame_level,
    _frame_problem,
    np,
    pfd_test,
    pytest,
    xp,
)

from scimba_jax.linear_approximation.solvers.newton import LinearSolve


@pytest.mark.parametrize("n", [1, 2])
def bench_the_refined_frame_contains_the_coarse_one(n):
    """2 x 2 warped elements, children by bisection: the refined frame's
    factors (``(1/2)^p B`` at the coarse vertices, ``tau^p``, ``rho^p`` on
    the edges, the identity at the owners' new vertices) pass the edge
    checks of plan 2.6, and ``P = R_f P_loc E_c`` reproduces the coarse
    field: measured 6e-16 relative at random points, 8e-16 for the quintic
    frame (n = 2: the refinement rules are written per order p)."""
    from scimba_jax.linear_approximation.transfer import transfer_between

    problem = _frame_problem(2, n)
    coarse, fine = _frame_level(problem, 1), _frame_level(problem, 2)
    assert fine.extraction.masters is None  # a frame: the left inverse by solves
    transfer = transfer_between(coarse, fine)
    rng = np.random.default_rng(0)
    g = xp.asarray(rng.standard_normal(coarse.n_dofs))
    g_fine = transfer.prolong(g)
    gap = 0.0
    for p, (c_part, f_part) in enumerate(zip(coarse.split(g), fine.split(g_fine))):
        v_c, v_f = coarse.schemes[p].variables, fine.schemes[p].variables
        x = v_c.mesh.mapping.local_mapping(xp.asarray(rng.random((40, 2))))
        v_c.dofsl = c_part.reshape(v_c.dofsl.shape)
        v_f.dofsl = f_part.reshape(v_f.dofsl.shape)
        a, b = np.asarray(v_c.evaluate(x)), np.asarray(v_f.evaluate(x))
        gap = max(gap, np.abs(a - b).max() / np.abs(a).max())
    assert gap < 1e-13, gap


@pytest.mark.parametrize("kind", ["hb1", "bs"])
def bench_the_container_robin_mass_is_the_cut_trace_mass(kind):
    """The four C^1 sectors as subdomains (no overlap): each cuts the two
    radial interfaces ``1 < r < 2`` (length 1 each), so the Robin mass of
    the space's constant (``constant_mode``, read through ``E``) is 2,
    the interface faces' masses computed on each cell's own patch and
    spread through its rows of ``E``."""
    from scimba_jax.linear_approximation.solvers.schwarz import Subdomains
    from scimba_jax.linear_approximation.solvers.schwarz.coarse import constant_mode
    from scimba_jax.linear_approximation.solvers.schwarz.neumann import (
        local_problems,
    )
    from scimba_jax.linear_approximation.solvers.schwarz.patches import PatchSet

    container = pfd_test._annulus(kind, 2)
    rule = Subdomains(overlap=0)
    patchset = PatchSet(rule(container), container.n_dofs, cover=False)
    cells = rule.cells(container)
    robin = np.asarray(local_problems(container, cells, patchset, 1.0))
    neumann = np.asarray(local_problems(container, cells, patchset, 0.0))
    mode = np.asarray(constant_mode(container)).reshape(-1)
    for i in range(patchset.n_patches):
        dofs = patchset.idx[i][patchset.mask[i] > 0]
        c = mode[dofs]
        mass = (robin - neumann)[i][: len(dofs), : len(dofs)]
        assert abs(c @ mass @ c - 2.0) < 1e-10, (kind, i, c @ mass @ c)


def bench_multigrid_through_the_frame_extraction():
    """V(2,2) MG-CG to 1e-8 on 2 levels (1 then 2 cells per element).

    Measured on 2 / 3 / 4 levels: damped Jacobi 14 / 17 / 18, Jacobi-Chebyshev
    14 / 17 / 19, the default 13 / 15 / 16; Galerkin and rediscretised coarse
    levels give the same counts (the levels share the element maps). The level
    study is a benchmark; the test keeps 2 levels with a bound.
    """
    from scimba_jax.linear_approximation.solvers import smoothers
    from scimba_jax.linear_approximation.solvers.krylov import cg_lax
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.transfer import build_hierarchy_structured

    problem = _frame_problem(2)
    counts = []
    for n_levels in (2,):
        hierarchy = build_hierarchy_structured(
            lambda k: _frame_level(problem, k[0]), (2 ** (n_levels - 1),), n_levels
        )
        fine = hierarchy.finest
        b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
        smoother = smoothers.DampedJacobiSmoother(omega=2.0 / 3.0)
        precond = MG(hierarchy, smoother, nu_pre=2, nu_post=2).build()
        u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=precond)
        residual = float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b))
        assert residual < 1e-7, residual
        counts.append(int(n_iter))
    assert counts[0] <= 17, counts  # measured 14


@pytest.mark.parametrize("dirichlet", [False, True])
def bench_multigrid_through_a_quintic_frame_extraction(dirichlet):
    """n = 2 (quintic HB, frames with one factor per axis), natural
    conditions or Dirichlet data, 2 levels (the level study is a benchmark),
    V(2,2) MG-CG to 1e-8 with the cell-closure Chebyshev: measured 18 / 20
    on 2 / 3 levels (22 on 4) either way. Point smoothers do not suit it
    (damped Jacobi diverges, Jacobi-Chebyshev 150 then above 300
    iterations). The Dirichlet case compiled in more than 5 GB before the
    datum's jets went through Taylor arithmetic (hermite_bezier, fem NOTES)."""
    from scimba_jax.linear_approximation.solvers import smoothers
    from scimba_jax.linear_approximation.solvers.krylov import cg_lax
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.transfer import build_hierarchy_structured

    problem = _frame_problem(2, 2, dirichlet=dirichlet)
    counts = []
    for n_levels in (2,):
        hierarchy = build_hierarchy_structured(
            lambda k: _frame_level(problem, k[0]), (2 ** (n_levels - 1),), n_levels
        )
        fine = hierarchy.finest
        b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
        smoother = smoothers.cell_patch_chebyshev()
        precond = MG(hierarchy, smoother, nu_pre=2, nu_post=2).build()
        u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=precond, max_iter=100)
        residual = float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b))
        assert residual < 1e-7, residual
        counts.append(int(n_iter))
    assert counts[0] <= 22, counts  # measured 18


@pytest.mark.parametrize("kind", ["hb1", "bs"])
def bench_oras_on_a_weighted_extraction_gives_the_direct_solution(kind):
    """ORAS (``p = 10``) on the four sectors, overlap 2, BiCGStab to 1e-10:
    the direct solution (RAS and ORAS counts in the schwarz NOTES)."""
    from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
    from scimba_jax.linear_approximation.solvers.schwarz import Schwarz, Subdomains

    container = pfd_test._annulus(kind, 4)
    _, report = container.solve(
        solver=LinearKrylov(
            tol=1e-10,
            cg_solver="bicgstab",
            preconditioner=Schwarz(
                patches=Subdomains(overlap=2), combine="restricted", transmission=10.0
            ),
        ),
        return_report=True,
    )
    direct = pfd_test._annulus(kind, 4)
    direct.solve(solver=LinearSolve())
    expected = np.asarray(direct.gather_global())
    flat = np.asarray(container.gather_global())
    assert np.abs(flat - expected).max() < 1e-8 * np.abs(expected).max()
