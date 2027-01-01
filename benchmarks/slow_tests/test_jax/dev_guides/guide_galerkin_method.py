"""Rates and theta variants of the Galerkin dev guide cut from the pipeline; run by hand."""

import numpy as np
import pytest
from test_jax.dev_guides.test_guide_galerkin_method import (
    DIM,
    AbstractPhysicalWeakModel,
    EllipticDGscheme,
    LaplacianWeakForm,
    ThetaIPFlux,
    l2,
    l2_error,
    make_scheme,
    xp,
)


def bench_rate_iipg_p2():
    iipg = [l2(ThetaIPFlux(24.0, 0.0), n, 2) for n in (4, 8)]
    r_iipg = np.log2(iipg[0] / iipg[1])
    assert r_iipg > 1.8, (iipg, r_iipg)  # at least p


@pytest.mark.parametrize("theta", [1.0, 0.0])
def bench_consistency_every_theta_reproduces_a_polynomial_solution(theta):
    def exact(x):
        return x[..., 0:1] * (1 - x[..., 0:1]) * x[..., 1:2] * (1 - x[..., 1:2])

    def f(x):
        return 2.0 * (x[0] * (1 - x[0]) + x[1] * (1 - x[1])) * xp.ones(1)

    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=DIM, f=f), dirichlet=lambda x: xp.zeros(1)
    )
    scheme = make_scheme(ThetaIPFlux(24.0, theta), 3, 2, model)
    solved = EllipticDGscheme.solve(scheme, max_iter=2, matrix_free=False)
    assert float(l2_error(solved, exact)) < 1e-10
