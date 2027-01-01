import numpy as np
import pytest
from test_jax.linear_approximation.test_patch_fast_diagonalisation import (
    _FACTORIES,
    _annulus,
    _cells,
    _compilations,
    _mg_cg,
    _patchwise,
    _torus,
    xp,
)

import scimba
from scimba_jax.linear_approximation.solvers import patch_fast_diagonalisation as pfd
from scimba_jax.linear_approximation.solvers import smoothers
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.transfer.hierarchy import (
    BlockMatvec,
    level_from_scheme,
)


@pytest.mark.parametrize("case, levels, cap", [("bs", 2, 5), ("hb1", 2, 6)])
def bench_mg_counts_drop_against_the_cell_closures(case, levels, cap):
    """MG-CG V(2,2) to 1e-8, 2 levels (2 to 4 cells per sector side).

    Measured (solvers NOTES, 3 levels) patchwise / cell closures:
    B-splines 4 / 12, HB 4 / 16 (and 4 / 13, 6 / 18 at 32 cells, 5 levels).
    Caps and the factor 2 kept at 2 levels: bound not probed at this size.
    The growth over levels is a study kept out of the tests.
    """
    count = _mg_cg(case, levels, smoothers.default_smoother(_FACTORIES[case](2)))
    assert count <= cap, count
    if case == "bs":
        assert _mg_cg(case, levels, _cells()) >= 2 * count


def bench_the_polar_disk_converges():
    """The polar disk with a C^1 pole (HB isoparametric sectors), 2 levels.

    The polar patch's model is poor next to the pole (the fast
    diagonalisation spans [0.10, 3.2] of its interior at 16 cells), the
    damping keeps the sweep a contraction: measured 14 (12 with the
    additive combination; Jacobi-Chebyshev 17, cell closures 17; at 32
    cells 41 against 57 and 81). Jacobi-Chebyshev is the faster solve at
    8, 16 and 32 cells (2.2 / 12 / 93 ms against 6.5 / 32 / 243 ms, solvers
    NOTES), so the default takes it on a container with a pole.
    (Counts measured on 3 levels; caps kept at 2 levels, bound not probed
    at this size.)
    """
    disk = _FACTORIES["disk"](2)
    default = smoothers.default_smoother(disk)
    assert isinstance(default, smoothers.ChebyshevSmoother) and default.inner is None
    assert _mg_cg("disk", 2, default) <= 20
    assert _mg_cg("disk", 2, _patchwise()) <= 18
    # the annulus keeps the patchwise smoother
    assert smoothers.default_smoother(_FACTORIES["bs"](2)).inner is not None


def bench_a_section_times_a_periodic_spline_in_phi():
    """3D tensor B-splines on the product patches, one level (4 phi cells).

    The factor axis is solved in the periodic spline's global coordinates
    (``F^T M F``): the seam needs no closure. The smoother is set up on the
    container, is symmetric and preconditions CG to 1e-8. (Measured with
    multigrid on 2 to 3 levels: 4 iterations against 13-14 for the cell
    closures; that comparison is a benchmark.)
    """
    container = _torus(2)
    level = level_from_scheme(container)
    plan = pfd.build_plan(container)
    assert plan is not None
    state = smoothers.FastDiagonalisationSmoother().setup(
        container, level.dofsl_lin, matvec=level.matvec
    )
    assert state.make_apply is pfd.make_apply
    rng = np.random.default_rng(0)
    x, y, b = (xp.asarray(rng.standard_normal(level.n_dofs)) for _ in range(3))
    left, right = float(xp.dot(state.apply(x), y)), float(xp.dot(x, state.apply(y)))
    assert abs(left - right) < 1e-10 * abs(left)
    u, _, _ = cg_lax(level.matvec, b, tol=1e-8, precond=state.apply, max_iter=400)
    residual = float(xp.linalg.norm(level.matvec(u) - b) / xp.linalg.norm(b))
    assert residual < 1e-7, residual  # bound not probed at one level


def bench_the_setup_batches():
    """The setup traced under vmap over a coefficient of one patch: equal to
    the loop, and no compilation for new values (CLAUDE.md batch rule).
    """
    if scimba.get_backend() != "jax":
        pytest.skip("compilations are counted on JAX")
    container = _annulus("bs", 2)
    level = level_from_scheme(container)
    flat, per_group = level.matvec.blocks
    shape = level.matvec.shape
    r = xp.asarray(np.random.default_rng(1).standard_normal(level.n_dofs))
    pfd.build_plan(container)  # topology, eager

    def smoothed(scale):
        weights = xp.ones(len(container.schemes)).at[0].set(scale)
        blocks = tuple(
            b * weights[np.asarray(members)].reshape((-1,) + (1,) * (b.ndim - 1))
            for b, members in zip(per_group, container.group_members)
        )
        matvec = BlockMatvec(container, (flat, blocks), shape)
        data, sizes = pfd.patch_fd_state(container, matvec)
        return pfd.make_apply(data, sizes)(r)

    batched = scimba.jit(scimba.vmap(smoothed))
    out = np.asarray(batched(xp.asarray([1.0, 3.0])))
    for b, scale in enumerate([1.0, 3.0]):
        alone = np.asarray(smoothed(xp.asarray(scale)))
        np.testing.assert_allclose(out[b], alone, rtol=1e-9, atol=1e-12)
    assert np.abs(out[0] - out[1]).max() > 1e-3 * np.abs(out[0]).max()
    _, count = _compilations(lambda: batched(xp.asarray([2.0, 0.5])))
    assert count == 0, count


def bench_the_smoother_is_set_up_patch_by_patch_on_a_container():
    """B-splines, 8 cells per sector side: every patch interior has a model.

    252 of 396 DOFs are patch interiors; the rest (two strips per interface
    and the Dirichlet circles) are closure blocks, the singletons of the
    Dirichlet DOFs in their own width class.
    """
    container = _annulus("bs", 8)
    level = level_from_scheme(container)
    plan = pfd.build_plan(container)
    assert plan is not None and len(plan.groups) == 1
    assert plan.n_interior == 252, plan.n_interior
    # singletons, then the four strips (2 layers of 9 free DOFs each)
    assert [t[0].shape for t in plan.closure] == [(72, 1), (4, 18)]
    state = smoothers.FastDiagonalisationSmoother().setup(
        container, level.dofsl_lin, matvec=level.matvec
    )
    assert state.make_apply is pfd.make_apply
    # the symmetric product is symmetric
    n = level.n_dofs
    apply = state.apply
    rng = np.random.default_rng(0)
    x, y = (xp.asarray(rng.standard_normal(n)) for _ in range(2))
    left, right = float(xp.dot(apply(x), y)), float(xp.dot(x, apply(y)))
    assert abs(left - right) < 1e-10 * abs(left)
