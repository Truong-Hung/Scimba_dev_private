"""Schur-reduced Crank-Nicolson with dissipative eliminated unknowns.

* without dissipation the stepper is the same, bit for bit, whatever it is given;
* a scalar 2 x 2 system against the exact Crank-Nicolson step;
* the energy loses ``2 dt (m, M_w D m)`` over each step (``m`` the midpoint);
* ``(I + delta D)^-1`` by the inner operator equals the dense inverse.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.derham import SparseIncidence
from scimba_jax.linear_approximation.basis.mode_operator import ModeOperator
from scimba_jax.linear_approximation.solvers.mode_solvers import (
    DiagonalInverse,
    SparseDirect,
    solve_mode,
)
from scimba_jax.time_discrete.schur_crank_nicolson import (
    FactoredDissipation,
    SchurCrankNicolson,
    inner_report,
)

xp = scimba.xp


def _map(matrix):
    """A dense matrix as a one-mode, one-field map."""
    matrix = np.atleast_2d(np.asarray(matrix, dtype=float))
    rows, cols = np.nonzero(np.ones_like(matrix))
    incidence = SparseIncidence(matrix[rows, cols], rows, cols, matrix.shape)
    return ModeOperator([(0, 0, incidence, np.ones((1, 1, 1)))], [matrix.shape[0]],
                        [matrix.shape[1]], 1)  # fmt: skip


def _spd(rng, n, shift=1.0):
    a = rng.standard_normal((n, n))
    return a @ a.T / n + shift * np.eye(n)


@pytest.fixture(scope="module")
def system():
    """``M u' = F w``, ``w' = K u - D w``, ``F = -K^T M_w``, ``D = G A^-1 G^T M_w``."""
    rng = np.random.default_rng(3)
    n_u, n_w, n_y = 6, 5, 4
    m, m_w, a = _spd(rng, n_u), _spd(rng, n_w), _spd(rng, n_y)
    k = rng.standard_normal((n_w, n_u))
    g = 0.7 * rng.standard_normal((n_w, n_y))
    free = np.ones(n_u)
    free[0] = 0.0
    return dict(m=m, m_w=m_w, a=a, k=k, g=g, free=free, rng=rng)


def _stepper(s, dt, dissipative=True, **options):
    m_w = _map(s["m_w"])
    force = -(_map(s["k"]).T @ m_w)
    d = None
    if dissipative:
        d = FactoredDissipation(_map(s["g"]), _map(s["a"]), _map(s["g"]).T @ m_w,
                                **options)  # fmt: skip
    return SchurCrankNicolson(_map(s["m"]), [_map(s["k"])], [force], dt, s["free"],
                              [d])  # fmt: skip


def _step(stepper, u, w):
    rhs = stepper.rhs(0, u, [w])
    new, report = solve_mode(stepper.operator, 0, rhs, None, "fgmres:30", 1e-13, 50)
    assert report.residual < 1e-11
    return new, stepper.finish(0, u, new, [w])[0]


def test_without_dissipation_nothing_changes(system):
    """``dissipations=[None]`` is the path of today: same objects, same numbers."""
    s = system
    a = _stepper(s, 0.3, dissipative=False)
    b = SchurCrankNicolson(a.mass, a.rates, a.forces, 0.3, s["free"])
    assert not a.dissipative and a.dissipations is None
    u = xp.asarray(s["free"] * s["rng"].standard_normal(6))
    w = xp.asarray(s["rng"].standard_normal(5))
    np.testing.assert_array_equal(a.rhs(0, u, [w]), b.rhs(0, u, [w]))
    np.testing.assert_array_equal(a.operator.apply(0, u), b.operator.apply(0, u))
    np.testing.assert_array_equal(
        a.finish(0, u, 2 * u, [w])[0], b.finish(0, u, 2 * u, [w])[0]
    )
    assert abs(a.operator.matrix(0) - b.operator.matrix(0)).max() == 0.0


def test_a_scalar_system_matches_the_exact_crank_nicolson():
    """``u' = -a w``, ``w' = a u - d w``: one step equals
    ``(I - delta A)^-1 (I + delta A)`` applied to ``(u, w)``."""
    a, d, dt = 2.0, 0.4, 0.7
    mat = np.array([[0.0, -a], [a, -d]])
    delta = 0.5 * dt
    exact = np.linalg.solve(np.eye(2) - delta * mat, (np.eye(2) + delta * mat))
    # D = G A^-1 H with G = d, A = 1, H = 1
    dissipation = FactoredDissipation(_map(d), _map(1.0), _map(1.0))
    stepper = SchurCrankNicolson(
        _map(1.0), [_map(a)], [_map(-a)], dt, None, [dissipation]
    )
    u, w = xp.asarray([0.8]), xp.asarray([-0.3])
    rhs = stepper.rhs(0, u, [w])
    new = rhs / stepper.operator.apply(0, xp.ones(1))
    (w_new,) = stepper.finish(0, u, new, [w])
    expected = exact @ np.array([0.8, -0.3])
    np.testing.assert_allclose([float(new[0]), float(w_new[0])], expected, rtol=1e-12)


def test_the_shifted_inverse_is_exact(system):
    s = system
    d = _stepper(s, 0.3).dissipations[0]
    delta = 0.15
    dense = s["g"] @ np.linalg.solve(s["a"], s["g"].T @ s["m_w"])
    r = s["rng"].standard_normal(5)
    exact = np.linalg.solve(np.eye(5) + delta * dense, r)
    np.testing.assert_allclose(d.shifted_inverse(0, xp.asarray(r), delta), exact,
                               rtol=1e-8)  # fmt: skip
    np.testing.assert_allclose(d.apply(0, xp.asarray(r)), dense @ r, rtol=1e-8)
    # a direct preconditioner of the inner operator: one iteration
    inner = SparseDirect(d.shifted(delta).matrix(0))
    n_iter, residual = inner_report(d.with_preconditioner(inner), 0, xp.asarray(r),
                                    xp.asarray(delta))  # fmt: skip
    assert int(n_iter) <= 1 and float(residual) < 1e-10


def test_the_energy_loses_the_dissipated_work(system):
    """``(u, M u) + (w, M_w w)`` changes by ``-2 dt (m, M_w D m)`` over each step,
    at the tolerance of the solves; the operator is the dense Schur complement."""
    s = system
    dt = 0.4
    stepper = _stepper(s, dt)
    m, m_w = s["m"], s["m_w"]
    delta = 0.5 * dt
    dense_d = s["g"] @ np.linalg.solve(s["a"], s["g"].T @ m_w)
    x = np.linalg.solve(np.eye(5) + delta * dense_d, s["k"])
    schur = m + delta**2 * s["k"].T @ m_w @ x
    v = s["free"] * s["rng"].standard_normal(6)
    np.testing.assert_allclose(
        np.asarray(stepper.operator.apply(0, xp.asarray(v))) * s["free"],
        s["free"] * (schur @ v), rtol=1e-8,
    )  # fmt: skip
    assert np.allclose(stepper.ideal_operator.matrix(0).toarray()[1:, 1:],
                       (m + delta**2 * s["k"].T @ m_w @ s["k"])[1:, 1:])  # fmt: skip
    with pytest.raises(NotImplementedError, match="ideal_operator"):
        stepper.operator.matrix(0)
    u = xp.asarray(v)
    w = xp.asarray(s["rng"].standard_normal(5))

    def energy(u, w):
        return float(u @ (m @ u) + w @ (m_w @ w))

    lost = 0.0
    start = energy(u, w)
    for _ in range(5):
        new, w_new = _step(stepper, u, w)
        lost += float(stepper.dissipated(0, [_map(m_w)], [w], [w_new]))
        u, w = new, w_new
    assert lost > 1e-2 * start
    assert abs(energy(u, w) - start + lost) < 1e-9 * start


def test_the_dissipation_applies_to_every_mode_under_vmap(system):
    """``apply`` with a ``DiagonalInverse`` of ``A`` (a map per mode): the same
    values on a traced mode as the dense product."""
    import jax

    s = system
    d = _stepper(s, 0.3).dissipations[0]
    jacobi = DiagonalInverse(d.inner, 1)
    d = FactoredDissipation(d.left, d.inner, d.right, mass_preconditioner=jacobi)
    dense = s["g"] @ np.linalg.solve(s["a"], s["g"].T @ s["m_w"])
    r = s["rng"].standard_normal((1, 5))
    out = jax.jit(jax.vmap(d.apply))(xp.arange(1), xp.asarray(r))
    np.testing.assert_allclose(out[0], dense @ r[0], rtol=1e-8)


def test_the_coupled_matrix_has_the_reduced_operator_as_schur_complement(system):
    """``[[S_i, -delta F], [-delta W K, W (I + delta D)]]``: with a diagonal ``A`` the
    lumping is exact, and the leading part of its inverse is ``S^-1``."""
    from scimba_jax.linear_approximation.solvers.mode_solvers import LeadingPart
    from scimba_jax.time_discrete.schur_crank_nicolson import coupled_matrix

    s = dict(system)
    s["a"] = np.diag(np.diag(s["a"]))
    stepper = _stepper(s, 0.4)
    matrix = coupled_matrix(stepper, 0, 0, _map(s["m_w"]))
    assert matrix.shape == (11, 11)
    r = s["free"] * s["rng"].standard_normal(6)
    inverse = LeadingPart(SparseDirect(matrix), 6, 11)
    x = inverse(xp.asarray(r))
    np.testing.assert_allclose(
        np.asarray(stepper.operator.apply(0, x)), r, rtol=1e-8, atol=1e-10
    )


def test_cayley_arnoldi_finds_the_eigenvalues_of_the_dense_operator(system):
    """Arnoldi on the step map gives the ``lambda`` of ``M u' = F w``, ``w' = K u -
    D w`` whose ``g = (1 + delta lambda) / (1 - delta lambda)`` are the largest, as a
    dense eigensolve of the continuous operator (an unstable one included)."""
    from scimba_jax.time_discrete.schur_crank_nicolson import cayley_eigenvalues

    s = dict(system)
    s["free"] = np.ones(6)
    m, m_w, a, k, g = s["m"], s["m_w"], s["a"], s["k"], s["g"]
    force = 0.3 * k.T @ m_w  # the sign of -K^T M_w reversed: unstable modes
    d = g @ np.linalg.solve(a, g.T @ m_w)
    dissipation = FactoredDissipation(_map(g), _map(a), _map(g).T @ _map(m_w))
    dt = 0.6
    stepper = SchurCrankNicolson(
        _map(m), [_map(k)], [_map(force)], dt, None, [dissipation]
    )

    def solve(rhs):
        x, report = solve_mode(stepper.operator, 0, rhs, None, "fgmres:30", 1e-13, 60)
        return x

    lam, gain, _ = cayley_eigenvalues(stepper, 0, solve, k=3)
    generator = np.block([[np.zeros((6, 6)), np.linalg.solve(m, force)], [k, -d]])
    exact = np.linalg.eigvals(generator)
    delta = 0.5 * dt
    exact_gain = (1 + delta * exact) / (1 - delta * exact)
    top = exact[np.argsort(-np.abs(exact_gain))][:3]
    assert np.max(exact.real) > 0.0
    np.testing.assert_allclose(np.sort_complex(lam), np.sort_complex(top), rtol=1e-6)
