"""``BlockGaussSeidelPreconditioner`` sweeps: it is a Gauss-Seidel, not a Jacobi.

Its ``build_data`` used to return the block diagonal alone, so the smoother
built on it (``PreconditionerSmoother``) was a block Jacobi with no sweep. The
action now carries the cell colouring: ``smooth`` is a forward block
Gauss-Seidel sweep, ``post_smooth`` the backward one (its adjoint), and as a
preconditioner ``M^-1`` is forward then backward from zero (symmetric).

Checked against a dense, cell-by-cell Gauss-Seidel in the colour order.
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_block_jacobi_container as box

import scimba
from scimba_jax.linear_approximation.galerkin.galerkin import jitted_solve
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import (
    BlockGaussSeidelPreconditioner,
    BlockJacobiPreconditioner,
    _cell_colour_masks,
)
from scimba_jax.linear_approximation.solvers.smoothers import (
    PreconditionerSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)

BLOCK = 4  # Q1 cell


def _operator(scheme):
    dofsl = scheme._initial_dofs()
    jvp = type(scheme)._make_jvp_base_fn()
    n = int(scimba.xp.size(dofsl))

    def matvec(v):
        return jvp(scheme, dofsl, v.reshape(dofsl.shape)).reshape(-1)

    return dofsl, matvec, box._dense(scimba.jit(matvec), n)


@pytest.fixture(scope="module")
def small():
    """A 4 x 2 cell SIPG Laplacian: scheme, matvec, dense matrix, cell order."""
    scheme = box._single(np.array([2]))
    dofsl, matvec, dense = _operator(scheme)
    n = dense.shape[0]
    masks = np.asarray(_cell_colour_masks(scheme, n))
    # Cells in the order a sweep visits them: colour by colour.
    cells = [[c for c in range(n // BLOCK) if mask[c * BLOCK] > 0] for mask in masks]
    return scheme, dofsl, matvec, dense, cells


def _reference_sweep(dense, u, b, cells, reverse=False):
    """One dense cell-by-cell block Gauss-Seidel sweep, colours in order."""
    order = [c for colour in cells for c in colour]
    if reverse:
        order = order[::-1]
    u = u.copy()
    for c in order:
        rows = slice(c * BLOCK, (c + 1) * BLOCK)
        r = b[rows] - dense[rows] @ u
        u[rows] += np.linalg.solve(dense[rows, rows], r)
    return u


def _smoother_state(scheme, dofsl, matvec, uniform_mesh=False):
    smoother = PreconditionerSmoother(
        BlockGaussSeidelPreconditioner(uniform_mesh=uniform_mesh, linear_pde=True)
    )
    return smoother, smoother.setup(scheme, dofsl, None, matvec)


def test_the_colours_have_no_coupled_cell_pair(small):
    """Cells of one colour share no face: the independence a sweep relies on."""
    _, _, _, dense, cells = small
    assert len(cells) > 1
    for colour in cells:
        for a in colour:
            for c in colour:
                if a != c:
                    block = dense[
                        a * BLOCK : (a + 1) * BLOCK, c * BLOCK : (c + 1) * BLOCK
                    ]
                    assert np.abs(block).max() == 0.0


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "backward"])
def test_one_sweep_is_a_dense_block_gauss_seidel_sweep(small, reverse):
    scheme, dofsl, matvec, dense, cells = small
    n = dense.shape[0]
    rng = np.random.default_rng(0)
    b, u = rng.normal(size=n), rng.normal(size=n)
    smoother, state = _smoother_state(scheme, dofsl, matvec)
    step = smoother.post_smooth if reverse else smoother.smooth
    got = np.asarray(step(state, scimba.xp.asarray(u), scimba.xp.asarray(b), 1, matvec))
    expected = _reference_sweep(dense, u, b, cells, reverse)
    assert np.abs(got - expected).max() < 1e-12
    # Not the block Jacobi it used to be.
    jacobi = u.copy()
    for c in range(n // BLOCK):
        rows = slice(c * BLOCK, (c + 1) * BLOCK)
        jacobi[rows] += np.linalg.solve(dense[rows, rows], (b - dense @ u)[rows])
    assert np.abs(got - jacobi).max() > 1e-3
    two = np.asarray(step(state, scimba.xp.asarray(u), scimba.xp.asarray(b), 2, matvec))
    again = _reference_sweep(dense, expected, b, cells, reverse)
    assert np.abs(two - again).max() < 1e-12


def test_post_smoothing_is_the_a_adjoint_of_pre_smoothing(small):
    """``E_post = A^-1 E_pre^T A``: the V-cycle built on them is symmetric."""
    scheme, dofsl, matvec, dense, cells = small
    n = dense.shape[0]
    smoother, state = _smoother_state(scheme, dofsl, matvec)
    zero = scimba.xp.zeros(n)

    def propagation(step):
        # b = 0: the sweep acts on the error as u -> E u.
        apply = scimba.jit(lambda e: step(state, e, zero, 1, matvec))
        return box._dense(apply, n)

    pre, post = propagation(smoother.smooth), propagation(smoother.post_smooth)
    adjoint = np.linalg.solve(dense, pre.T @ dense)
    assert np.abs(post - adjoint).max() < 1e-10


def _cg_iterations(preconditioner):
    scheme = box._single(np.array([4]))
    solver = LinearKrylov(tol=1e-8, max_iter_linear=300, preconditioner=preconditioner)
    cls = type(scheme)
    run = jitted_solve(
        solver,
        cls._make_assembly_fn(),
        None,
        cls._make_jvp_base_fn(),
        cls._make_linearize_fn(),
    )
    _, report = run(scheme, scheme._initial_dofs())
    assert bool(report.converged)
    return int(report.n_linear)


def _mg_cg_iterations(smoother):
    hierarchy = build_hierarchy_structured(box._single, 4, 2)
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2, cycle="V")
    scheme = hierarchy.finest.scheme
    solver = LinearKrylov(
        tol=1e-8,
        max_iter_linear=100,
        preconditioner=mg,
        operator_source="preconditioner",
    )
    cls = type(scheme)
    run = jitted_solve(
        solver,
        cls._make_assembly_fn(),
        None,
        cls._make_jvp_base_fn(),
        cls._make_linearize_fn(),
    )
    _, report = run(scheme, scheme._initial_dofs())
    return int(report.n_linear)


def test_the_gauss_seidel_smoother_in_a_cycle_is_not_worse_than_jacobi():
    jacobi = _mg_cg_iterations(
        PreconditionerSmoother(
            BlockJacobiPreconditioner(uniform_mesh=False, linear_pde=True), omega=0.8
        )
    )
    gs = _mg_cg_iterations(
        PreconditionerSmoother(
            BlockGaussSeidelPreconditioner(uniform_mesh=False, linear_pde=True)
        )
    )
    print(f"\n[MG-CG V(2,2), SIPG Q1 8 x 4 cells] block Jacobi {jacobi}, block GS {gs}")
    assert gs <= jacobi


def test_the_sweeps_batch_like_the_loop(small):
    """Vmappable: the colours are concrete, the iterate and rhs are batched."""
    scheme, dofsl, matvec, dense, cells = small
    n = dense.shape[0]
    smoother, state = _smoother_state(scheme, dofsl, matvec)
    rng = np.random.default_rng(3)
    b, u = rng.normal(size=(3, n)), rng.normal(size=(3, n))
    batched = scimba.jit(
        scimba.vmap(lambda ui, bi: smoother.smooth(state, ui, bi, 1, matvec))
    )(scimba.xp.asarray(u), scimba.xp.asarray(b))
    for i in range(3):
        expected = _reference_sweep(dense, u[i], b[i], cells)
        assert np.abs(np.asarray(batched[i]) - expected).max() < 1e-12
