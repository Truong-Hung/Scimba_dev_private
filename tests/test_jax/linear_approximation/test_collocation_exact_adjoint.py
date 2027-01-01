"""The exact least-squares adjoint with a ``theta``-dependent right-hand side.

``F(theta, u) = A(theta) u - b(theta)``, overdetermined, so the residual at
the optimum is not zero and the curvature term (Term 2) of the exact
adjoint is live. Term 2 is the VJP of ``theta -> J(theta) mu`` at ``r*``. It
was computed as the VJP of ``theta -> F(theta, mu)``, which adds
``(d_theta F(theta, 0))^T r* = -(d_theta b)^T r*``: wrong whenever the data
depend on ``theta``. Checked against central finite differences.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.collocation.collocation_solve import (
    GaussNewton,
    LinearLeastSquares,
    newton_solve,
)

M_ROWS, N_COLS = 6, 3


def _operator(theta):
    i = scimba.xp.arange(M_ROWS)[:, None]
    j = scimba.xp.arange(N_COLS)[None, :]
    return 1.0 / (1.0 + i + j) + theta[0] * scimba.xp.sin(1.0 + i * j) * 0.3


def _data(theta):
    i = scimba.xp.arange(M_ROWS)
    return scimba.xp.cos(i * theta[1]) + theta[0] * i * 0.1


def _assembly(sp, u):
    return _operator(sp["theta"]) @ u.reshape(-1) - _data(sp["theta"])


def _jacobian(sp, u):
    return _operator(sp["theta"])


@pytest.mark.parametrize(
    "solver", [LinearLeastSquares, lambda: GaussNewton(max_iter=3)]
)
def test_exact_adjoint_matches_finite_differences(solver):
    weights = scimba.xp.asarray([1.0, -2.0, 0.5])

    def loss(theta):
        u, _ = newton_solve(
            {"theta": theta},
            _assembly,
            _jacobian,
            scimba.xp.zeros(N_COLS),
            solver=solver(),
            gauss_newton_adjoint=False,
        )
        return scimba.xp.sum(weights * u.reshape(-1)) + scimba.xp.sum(u**2)

    theta = scimba.xp.asarray([0.7, 0.4])
    residual = _assembly({"theta": theta}, scimba.xp.zeros(N_COLS))
    assert float(scimba.xp.linalg.norm(residual)) > 0.1  # a non-exact fit
    grad = np.asarray(scimba.grad(loss)(theta))
    eps = 1e-6
    fd = np.array(
        [
            (
                float(loss(scimba.at(theta)[k].add(eps)))
                - float(loss(scimba.at(theta)[k].add(-eps)))
            )
            / (2 * eps)
            for k in range(2)
        ]
    )
    np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-8)
