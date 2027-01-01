"""What makes a smoother a smoother, checked outside any multigrid cycle.

A smoother is not a solver and must not be judged like one: on the 1-D Laplacian
it barely touches the smoothest mode, and that is correct behaviour -- the
coarse grid is what removes it. So the test is a **contrast**, not a threshold:
the high-frequency error must collapse while the low-frequency one survives. A
smoother that failed this and were tested only inside a cycle would show up as
"multigrid converges slowly", with nothing pointing here.

The operator is a bare tridiagonal Laplacian rather than a scheme: the sweep,
the damping and the two regimes are properties of this module, and testing them
through an assembled discretisation would only add ways to fail elsewhere. The
coloured diagonal on a real scheme is exercised at T5, where a cycle exists.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.solvers.preconditioners import ColouredJacobi
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.smoothers import (
    AbstractSmoother,
    ChebyshevSmoother,
    PreconditionerSmoother,
)


def _jacobi(diagonal, omega=2.0 / 3.0, **kwargs):
    """Damped Jacobi from a given diagonal."""
    inverse = ColouredJacobi(1.0 / scimba.xp.asarray(diagonal))
    return PreconditionerSmoother(inverse, omega=omega, **kwargs)


def _laplacian(n):
    """``-u''`` by finite differences on ``n`` interior points, and its matvec."""
    mat = (
        np.diag(2.0 * np.ones(n))
        - np.diag(np.ones(n - 1), 1)
        - np.diag(np.ones(n - 1), -1)
    )
    mat = scimba.xp.asarray(mat)
    return mat, (lambda v: mat @ v), scimba.xp.diag(mat)


def _mode(n, k):
    """The k-th eigenvector of the 1-D Laplacian, ``sin(k pi x)``."""
    x = scimba.xp.arange(1, n + 1) / (n + 1)
    return scimba.xp.sin(k * scimba.xp.pi * x)


def test_high_frequency_collapses_and_low_frequency_survives():
    # The defining contrast. With omega = 2/3 the top of the spectrum is damped
    # by |1 - 2/3 * lambda/2| <= 1/3 per sweep, so five sweeps leave under 1%;
    # the smoothest mode has lambda ~ 0 and is essentially untouched.
    n = 63
    _, matvec, diag = _laplacian(n)
    smoother = _jacobi(diag, omega=2.0 / 3.0)
    state = smoother.setup(None, None, matvec=matvec)
    zero = scimba.xp.zeros(n)

    high = smoother.smooth(state, _mode(n, n), zero, 5, matvec)
    low = smoother.smooth(state, _mode(n, 1), zero, 5, matvec)

    high_factor = float(
        scimba.xp.linalg.norm(high) / scimba.xp.linalg.norm(_mode(n, n))
    )
    low_factor = float(scimba.xp.linalg.norm(low) / scimba.xp.linalg.norm(_mode(n, 1)))
    assert high_factor < 0.01
    assert low_factor > 0.9
    assert high_factor < low_factor / 50


def test_more_sweeps_damp_more():
    # Monotone in nu: a sweep that sometimes amplifies would still pass a single
    # before/after check on a lucky mode.
    n = 31
    _, matvec, diag = _laplacian(n)
    smoother = _jacobi(diag, omega=2.0 / 3.0)
    state = smoother.setup(None, None, matvec=matvec)
    start = _mode(n, n - 1)
    norms = [
        float(
            scimba.xp.linalg.norm(
                smoother.smooth(state, start, scimba.xp.zeros(n), nu, matvec)
            )
        )
        for nu in (0, 1, 2, 4, 8)
    ]
    assert norms == sorted(norms, reverse=True)


def test_zero_sweeps_change_nothing():
    n = 15
    _, matvec, diag = _laplacian(n)
    smoother = _jacobi(diag)
    state = smoother.setup(None, None, matvec=matvec)
    start = _mode(n, 3)
    assert np.allclose(
        smoother.smooth(state, start, scimba.xp.zeros(n), 0, matvec), start
    )


def test_the_exact_solution_is_a_fixed_point():
    # u* solves J u = b, so b - J u* = 0 and every further sweep is the
    # identity. A smoother that drifted here would poison a converged cycle.
    n = 15
    mat, matvec, diag = _laplacian(n)
    smoother = _jacobi(diag, omega=2.0 / 3.0)
    state = smoother.setup(None, None, matvec=matvec)
    b = scimba.xp.asarray(np.random.default_rng(0).normal(size=n))
    u_star = scimba.xp.linalg.solve(mat, b)
    assert np.allclose(smoother.smooth(state, u_star, b, 7, matvec), u_star, atol=1e-12)


def test_the_nonlinear_regime_uses_the_residual_and_not_a_jacobian():
    # FAS: the same sweep, driven by F(u) instead of J v. On a genuinely
    # nonlinear F the fixed point must still be the root, which is what makes
    # one signature enough for both regimes.
    n = 8
    diag = 3.0 * scimba.xp.ones(n)
    target = scimba.xp.asarray(np.random.default_rng(1).uniform(0.5, 1.5, size=n))

    def residual(u):  # F(u) = u^3 + 2u, monotone, F(u*) = b has one root
        return u**3 + 2.0 * u

    smoother = _jacobi(diag, omega=0.5, nonlinear=True)
    state = smoother.setup(None, None, residual_fn=residual)
    b = residual(target)
    # ⚠ Regime NON LINEAIRE : l'operateur du niveau est le residu, pas un
    # jacobien -- c'est precisement ce que ce test verifie.
    got = smoother.smooth(state, scimba.xp.zeros(n), b, 200, residual)
    assert np.allclose(got, target, atol=1e-6)


def test_a_linear_smoother_refuses_to_run_without_a_matvec():
    _, _, diag = _laplacian(4)
    with pytest.raises(ValueError, match="matvec"):
        _jacobi(diag).setup(None, None)


def test_a_nonlinear_smoother_refuses_to_run_without_a_residual():
    _, matvec, diag = _laplacian(4)
    with pytest.raises(ValueError, match="residual_fn"):
        _jacobi(diag, nonlinear=True).setup(None, None, matvec=matvec)


def test_an_unlearned_smoother_has_no_dynamic_leaf():
    # Same rule as the transfers: static by default, and the diagonal is data.
    _, _, diag = _laplacian(8)
    assert scimba.tree_util.tree_leaves(_jacobi(diag)) == []


def test_a_smoother_survives_a_pytree_round_trip():
    n = 15
    _, matvec, diag = _laplacian(n)
    smoother = _jacobi(diag, omega=2.0 / 3.0)
    leaves, treedef = scimba.tree_util.tree_flatten(smoother)
    rebuilt = scimba.tree_util.tree_unflatten(treedef, leaves)
    start = _mode(n, 7)
    state, rebuilt_state = (
        smoother.setup(None, None, matvec=matvec),
        rebuilt.setup(None, None, matvec=matvec),
    )
    assert np.allclose(
        rebuilt.smooth(rebuilt_state, start, scimba.xp.zeros(n), 3, matvec),
        smoother.smooth(state, start, scimba.xp.zeros(n), 3, matvec),
    )


def test_the_sweep_is_jittable():
    # It will be called inside a cycle, which is one jitted function.
    n = 31
    _, matvec, diag = _laplacian(n)
    smoother = _jacobi(diag, omega=2.0 / 3.0)
    state = smoother.setup(None, None, matvec=matvec)
    run = scimba.jit(lambda u: smoother.smooth(state, u, scimba.xp.zeros(n), 4, matvec))
    assert np.allclose(
        run(_mode(n, 5)),
        smoother.smooth(state, _mode(n, 5), scimba.xp.zeros(n), 4, matvec),
    )


def test_the_wrapper_accepts_any_preconditioner():
    # PreconditionerSmoother is the adapter that makes the existing DG
    # preconditioners available; anything exposing `build` must fit.
    n = 15
    _, matvec, diag = _laplacian(n)

    class Identity:
        def build(self, scheme_pytree, dofsl, residual_fn=None, jvp_fn=None):
            return lambda r: r

    smoother = PreconditionerSmoother(Identity(), omega=0.1)
    state = smoother.setup(None, None, matvec=matvec)
    start = _mode(n, n)
    after = smoother.smooth(state, start, scimba.xp.zeros(n), 5, matvec)
    assert float(scimba.xp.linalg.norm(after)) < float(scimba.xp.linalg.norm(start))
    assert isinstance(smoother, AbstractSmoother)


# ── Chebyshev: a polynomial fitted to the spectrum ────────────────────────────


def test_chebyshev_estimates_the_top_of_the_spectrum():
    # The power iteration must find lambda_max(D^-1 A) -- 2 - O(h^2) for the 1-D
    # Laplacian -- and the safety factor must inflate it rather than shrink it:
    # a Chebyshev polynomial AMPLIFIES what its interval does not cover.
    n = 63
    mat, matvec, diag = _laplacian(n)
    smoother = ChebyshevSmoother(diagonal=diag)
    state = smoother.setup(None, scimba.xp.zeros(n), matvec=matvec)
    exact = float(
        scimba.xp.max(scimba.xp.linalg.eigvalsh(scimba.xp.diag(1.0 / diag) @ mat))
    )
    _, lambda_max = state.extra
    assert lambda_max >= exact, f"{lambda_max} must cover {exact}"
    assert lambda_max < 1.3 * exact, f"{lambda_max} is a poor estimate of {exact}"


def test_chebyshev_damps_the_high_end_harder_than_damped_jacobi():
    # Same number of matvecs, better polynomial: 0.043 against 0.111 at nu = 2.
    # That is the entire claim of a Chebyshev smoother.
    n = 63
    _, matvec, diag = _laplacian(n)
    cheby = ChebyshevSmoother(diagonal=diag)
    jacobi = _jacobi(diag, omega=2.0 / 3.0)
    state_c = cheby.setup(None, scimba.xp.zeros(n), matvec=matvec)
    state_j = jacobi.setup(None, None, matvec=matvec)

    start, zero = _mode(n, n), scimba.xp.zeros(n)
    after_c = scimba.xp.linalg.norm(cheby.smooth(state_c, start, zero, 2, matvec))
    after_j = scimba.xp.linalg.norm(jacobi.smooth(state_j, start, zero, 2, matvec))
    assert float(after_c) < 0.5 * float(after_j)


def test_chebyshev_leaves_the_smooth_end_alone():
    # Still a smoother, not a solver: the coarse grid keeps its job.
    n = 63
    _, matvec, diag = _laplacian(n)
    smoother = ChebyshevSmoother(diagonal=diag)
    state = smoother.setup(None, scimba.xp.zeros(n), matvec=matvec)
    start = _mode(n, 1)
    after = smoother.smooth(state, start, scimba.xp.zeros(n), 2, matvec)
    assert float(scimba.xp.linalg.norm(after) / scimba.xp.linalg.norm(start)) > 0.9


def test_chebyshev_keeps_the_exact_solution():
    n = 31
    mat, matvec, diag = _laplacian(n)
    smoother = ChebyshevSmoother(diagonal=diag)
    state = smoother.setup(None, scimba.xp.zeros(n), matvec=matvec)
    b = scimba.xp.asarray(np.random.default_rng(0).normal(size=n))
    u_star = scimba.xp.linalg.solve(mat, b)
    assert np.allclose(smoother.smooth(state, u_star, b, 4, matvec), u_star, atol=1e-10)


def test_chebyshev_bounds_belong_to_the_level_not_to_the_smoother():
    # The T6 trap, in the one smoother that carries a measurement: two levels
    # set up from the SAME smoother must get their own spectral bounds.
    _, matvec_a, diag_a = _laplacian(15)
    _, matvec_b, diag_b = _laplacian(63)
    smoother = ChebyshevSmoother(diagonal=diag_a)
    before = scimba.tree_util.tree_leaves(smoother)
    state_a = smoother.setup(None, scimba.xp.zeros(15), matvec=matvec_a)
    smoother_b = ChebyshevSmoother(diagonal=diag_b)
    state_b = smoother_b.setup(None, scimba.xp.zeros(63), matvec=matvec_b)
    assert state_a.extra != state_b.extra
    # and nothing was cached on the objects themselves.
    # ⚠ Disait `tree_leaves(smoother) == []`, ce qui ne tenait que par le
    # `static()` de `diagonal` : la diagonale du niveau est un tableau de
    # flottants, elle est un CHILD (en aux_data elle devenait une constante de
    # compilation, une par niveau). Ce qui doit rester vrai est que `setup`
    # n'ajoute RIEN sur l'objet -- les bornes spectrales vivent dans l'etat.
    after = scimba.tree_util.tree_leaves(smoother)
    assert [id(x) for x in after] == [id(x) for x in before]


def test_chebyshev_refuses_the_nonlinear_regime():
    with pytest.raises(NotImplementedError, match="polynomial"):
        ChebyshevSmoother(nonlinear=True)


def test_chebyshev_is_jittable():
    n = 31
    _, matvec, diag = _laplacian(n)
    smoother = ChebyshevSmoother(diagonal=diag)
    state = smoother.setup(None, scimba.xp.zeros(n), matvec=matvec)
    run = scimba.jit(lambda u: smoother.smooth(state, u, scimba.xp.zeros(n), 3, matvec))
    assert np.allclose(
        run(_mode(n, 5)),
        smoother.smooth(state, _mode(n, 5), scimba.xp.zeros(n), 3, matvec),
    )


# ── Schwarz: overlapping blocks, extracted by probing ─────────────────────────
#
# Still on the bare Laplacian, and the tridiagonal pattern is exactly what makes
# it a fair test bed here: the smoother is told what couples what (`coupling`),
# it derives its blocks from a rule, and it must recover the submatrices without
# ever seeing the matrix. What it does on a real discretisation -- where the
# blocks span a SIPG face or a Nitsche interface -- is measured in
# `test_multigrid_dg.py`, which is where the rates belong.


class _Stub:
    """The least a scheme must answer for a smoother to size itself."""

    def __init__(self, n_dofs):
        self.n_dofs = n_dofs

    def _initial_dofs(self):
        return scimba.xp.zeros(self.n_dofs)


def _tridiagonal_coupling(scheme):
    """``(rows, cols)`` of a tridiagonal operator on ``scheme``'s DOFs."""
    n = scheme.n_dofs
    dofs = np.arange(n)
    rows = np.concatenate([dofs, dofs[:-1], dofs[1:]])
    cols = np.concatenate([dofs, dofs[1:], dofs[:-1]])
    return rows, cols


def _intervals(width, overlap):
    """A rule: overlapping runs of ``width`` DOFs, sliding by ``width - overlap``."""

    def rule(scheme):
        step = width - overlap
        starts = range(0, max(scheme.n_dofs - overlap, 1), step)
        return tuple(
            np.arange(start, min(start + width, scheme.n_dofs)) for start in starts
        )

    return rule


def test_schwarz_recovers_the_submatrices_without_seeing_the_matrix():
    # The claim everything else rests on. The smoother is handed a matvec and a
    # coupling pattern, nothing more; each extracted block must be the exact
    # submatrix. A probe colouring too coarse leaks one block into another and
    # fails here, quietly converging everywhere else.
    n = 24
    mat, matvec, _ = _laplacian(n)
    smoother = Schwarz(patches=_intervals(6, 2), coupling=_tridiagonal_coupling)
    patches, blocks = smoother.local_blocks(_Stub(n), matvec)
    for block in range(patches.n_patches):
        keep = patches.mask[block] > 0
        rows = patches.idx[block][keep]
        exact = np.asarray(mat)[np.ix_(rows, rows)]
        got = np.asarray(blocks[block])[np.ix_(keep, keep)]
        assert np.allclose(got, exact, atol=1e-12), block


def test_one_block_over_everything_is_a_direct_solve():
    # The degenerate case that pins the arithmetic down: with a single block
    # covering the whole space, M^-1 = A^-1 and ONE sweep must land on the exact
    # solution from any start. Scatter, gather, padding and damping all have to
    # be right for this to hold.
    n = 12
    mat, matvec, _ = _laplacian(n)
    smoother = Schwarz(
        patches=lambda s: (np.arange(s.n_dofs),), coupling=_tridiagonal_coupling
    )
    state = smoother.setup(_Stub(n), None, matvec=matvec)
    b = scimba.xp.asarray(np.random.default_rng(0).normal(size=n))
    exact = scimba.xp.linalg.solve(mat, b)
    assert np.allclose(
        smoother.smooth(state, scimba.xp.ones(n), b, 1, matvec), exact, atol=1e-10
    )


def test_schwarz_damps_the_high_frequency_and_spares_the_smooth_one():
    # It is a smoother, not a solver: the coarse grid keeps its job. With blocks
    # this small the smooth mode has to survive.
    n = 48
    _, matvec, _ = _laplacian(n)
    smoother = Schwarz(patches=_intervals(4, 2), coupling=_tridiagonal_coupling)
    state = smoother.setup(_Stub(n), None, matvec=matvec)
    zero = scimba.xp.zeros(n)

    high = smoother.smooth(state, _mode(n, n), zero, 2, matvec)
    low = smoother.smooth(state, _mode(n, 1), zero, 2, matvec)
    # Measured, two sweeps of 4-wide blocks overlapping by 2: 0.151 against
    # 0.954. The contrast is the claim, not the absolute figure -- what survives
    # a sweep at the top of the spectrum lives on the block boundaries, so it
    # depends on the blocks and not on the smoother being good or bad.
    high_factor = float(
        scimba.xp.linalg.norm(high) / scimba.xp.linalg.norm(_mode(n, n))
    )
    low_factor = float(scimba.xp.linalg.norm(low) / scimba.xp.linalg.norm(_mode(n, 1)))
    assert high_factor < 0.25
    assert low_factor > 0.9
    assert high_factor < low_factor / 4.0


def test_the_blocks_belong_to_the_level_and_not_to_the_smoother():
    # The T6 trap again, and the reason `blocks` is a RULE. ONE smoother object
    # is set up on two sizes, as a hierarchy does; if it held index arrays, the
    # second setup would either raise or silently address the wrong DOFs.
    smoother = Schwarz(patches=_intervals(6, 2), coupling=_tridiagonal_coupling)
    _, matvec_small, _ = _laplacian(12)
    _, matvec_big, _ = _laplacian(48)
    small = smoother.setup(_Stub(12), None, matvec=matvec_small)
    big = smoother.setup(_Stub(48), None, matvec=matvec_big)

    # a multiplicative sweep: its data are grouped by colour (``SweepGroups``)
    assert len(small.data.groups) >= 1 and len(big.data.groups) >= 1
    assert float(scimba.xp.linalg.norm(small.apply(scimba.xp.ones(12)))) > 0
    assert float(scimba.xp.linalg.norm(big.apply(scimba.xp.ones(48)))) > 0
    assert scimba.tree_util.tree_leaves(smoother) == []


@pytest.mark.parametrize("damping", [2.0 / 3.0, 0.5])
def test_schwarz_covers_the_dofs_its_rule_forgot_with_its_own_damping(damping):
    """The uncovered DOFs are Jacobi entries, and damped as such.

    Two things at once, because they are the same mechanism. A rule that misses
    DOFs would otherwise give an ``M^-1`` ignoring part of the space, and the
    cycle would stall on exactly those rows; they become singleton blocks. And a
    singleton is NOT an exact block -- it is a Jacobi entry -- so it carries its
    own damping. Measured on a Nitsche container with the interface-only rule:
    sharing the exact blocks' ``omega = 1`` diverges (1.87), and forcing the
    compromise ``2/3`` on everything is no better than plain Jacobi per matvec.
    """
    n = 10
    mat, matvec, _ = _laplacian(n)
    smoother = Schwarz(
        patches=lambda s: (np.arange(4),),
        coupling=_tridiagonal_coupling,
        diagonal_damping=damping,
    )
    state = smoother.setup(_Stub(n), None, matvec=matvec)
    applied = np.asarray(state.apply(scimba.xp.eye(n)[-1]))
    assert applied[-1] == pytest.approx(damping / np.asarray(mat)[-1, -1])


def test_the_covered_blocks_keep_their_full_weight():
    # The other half: a block the rule DID declare is inverted exactly and must
    # not be touched by the diagonal damping, whatever it is set to.
    n = 10
    mat, matvec, _ = _laplacian(n)
    smoother = Schwarz(
        patches=lambda s: (np.arange(4),),
        coupling=_tridiagonal_coupling,
        diagonal_damping=0.1,
    )
    state = smoother.setup(_Stub(n), None, matvec=matvec)
    exact = np.linalg.inv(np.asarray(mat)[:4, :4])
    applied = np.asarray(state.apply(scimba.xp.eye(n)[0]))[:4]
    assert np.allclose(applied, exact[:, 0], atol=1e-12)


def test_the_nonlinear_schwarz_sweep_is_the_linear_one_on_a_linear_operator():
    # The FAS sweep (blocks from J, update on b - F(u)) reduces to the linear
    # sweep when F is linear: same blocks, same residual.
    n = 24
    _, matvec, _ = _laplacian(n)
    b = scimba.xp.sin(scimba.xp.arange(n, dtype=float))
    runs = []
    for nonlinear in (False, True):
        smoother = Schwarz(
            patches=_intervals(6, 2),
            coupling=_tridiagonal_coupling,
            omega=0.7,
            nonlinear=nonlinear,
        )
        state = smoother.setup(_Stub(n), None, matvec=matvec)
        runs.append(smoother.smooth(state, _mode(n, 5), b, 2, matvec))
    assert np.allclose(runs[0], runs[1], atol=1e-14)


def test_schwarz_refuses_to_run_without_a_matvec():
    with pytest.raises(ValueError, match="matvec"):
        Schwarz(patches=_intervals(4, 2)).setup(_Stub(8), None)


def test_the_schwarz_sweep_is_jittable():
    n = 24
    _, matvec, _ = _laplacian(n)
    smoother = Schwarz(patches=_intervals(6, 2), coupling=_tridiagonal_coupling)
    state = smoother.setup(_Stub(n), None, matvec=matvec)
    run = scimba.jit(lambda u: smoother.smooth(state, u, scimba.xp.zeros(n), 3, matvec))
    assert np.allclose(
        run(_mode(n, 5)),
        smoother.smooth(state, _mode(n, 5), scimba.xp.zeros(n), 3, matvec),
    )


# ── the sweeps and their residual, from one traced operator ───────────────────


@pytest.mark.parametrize("nu", [1, 3])
def test_the_fused_residual_is_the_one_the_sweeps_end_on(nu):
    """What the compile-time saving must not change: the numbers.

    ``smooth_and_residual`` exists so that a V-cycle traces the level's residual
    twice instead of three times -- a third of a multigrid's compilation, which
    on a patch container is tens of seconds. It is worth nothing if it does not
    return exactly what the unfused pair returns, and the failure mode is
    silent: a residual taken one sweep too early still converges, more slowly,
    and looks like a bad smoother.
    """
    n = 31
    _, matvec, diag = _laplacian(n)
    b = scimba.xp.asarray(np.random.default_rng(0).normal(size=n))
    u0 = scimba.xp.asarray(np.random.default_rng(1).normal(size=n))

    for smoother in (
        _jacobi(diag, omega=2.0 / 3.0),
        _jacobi(diag, omega=2.0 / 3.0, fuse_residual=False),
    ):
        state = smoother.setup(None, None, matvec=matvec)
        fused_u, fused_r = smoother.smooth_and_residual(state, u0, b, nu, matvec)
        plain = smoother.smooth(state, u0, b, nu, matvec)
        assert np.allclose(fused_u, plain, atol=1e-13)
        assert np.allclose(fused_r, b - matvec(plain), atol=1e-13)


@pytest.mark.parametrize("nu", [1, 2])
def test_the_fused_residual_of_a_multiplicative_sweep(nu):
    # Same contract on the smoother that overrides `smooth`: its colour sweep
    # already recomputes the residual at every colour, so the fused form is one
    # visit more and nothing is thrown away.
    n = 24
    _, matvec, _ = _laplacian(n)
    b = scimba.xp.asarray(np.random.default_rng(2).normal(size=n))
    u0 = scimba.xp.asarray(np.random.default_rng(3).normal(size=n))
    smoother = Schwarz(patches=_intervals(6, 2), coupling=_tridiagonal_coupling)
    state = smoother.setup(_Stub(n), None, matvec=matvec)

    fused_u, fused_r = smoother.smooth_and_residual(state, u0, b, nu, matvec)
    plain = smoother.smooth(state, u0, b, nu, matvec)
    assert np.allclose(fused_u, plain, atol=1e-12)
    assert np.allclose(fused_r, b - matvec(plain), atol=1e-12)


@pytest.mark.parametrize("nu", [1, 4])
def test_the_fused_chebyshev_is_the_same_polynomial(nu):
    # Its recursion already carries the residual, so the fused form is one step
    # further and throws away a direction -- the iterate must not move by that.
    n = 31
    _, matvec, diag = _laplacian(n)
    b = scimba.xp.asarray(np.random.default_rng(6).normal(size=n))
    u0 = scimba.xp.asarray(np.random.default_rng(7).normal(size=n))
    smoother = ChebyshevSmoother(diagonal=diag)
    state = smoother.setup(None, scimba.xp.zeros(n), matvec=matvec)

    fused_u, fused_r = smoother.smooth_and_residual(state, u0, b, nu, matvec)
    plain = smoother.smooth(state, u0, b, nu, matvec)
    assert np.allclose(fused_u, plain, atol=1e-12)
    assert np.allclose(fused_r, b - matvec(plain), atol=1e-12)


def test_a_smoother_that_overrides_the_sweep_is_not_fused_behind_its_back():
    # The guard rail of the fused path: it is written for the sweep of
    # AbstractSmoother, and a subclass with its own iteration (block
    # Gauss-Seidel, here) must fall back rather than be smoothed with someone
    # else's. Checked on the numbers, not on a flag.
    n = 31
    _, matvec, diag = _laplacian(n)
    b = scimba.xp.asarray(np.random.default_rng(4).normal(size=n))
    u0 = scimba.xp.asarray(np.random.default_rng(5).normal(size=n))
    smoother = ChebyshevSmoother(diagonal=diag, fuse_residual=False)
    state = smoother.setup(None, scimba.xp.zeros(n), matvec=matvec)

    fused_u, fused_r = smoother.smooth_and_residual(state, u0, b, 2, matvec)
    plain = smoother.smooth(state, u0, b, 2, matvec)
    assert np.allclose(fused_u, plain, atol=1e-13)
    assert np.allclose(fused_r, b - matvec(plain), atol=1e-13)
