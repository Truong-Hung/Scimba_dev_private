import numpy as np
import pytest
from test_jax.linear_approximation.test_spline_derham_patch import (
    PAIRS,
    _complex,
    _counts,
    _mesh,
    _scheme,
    _u_field,
    _u_scalar,
    xp,
)

import scimba
from scimba_jax.linear_approximation.basis.derham import (
    discrete_derivative,
    local_discrete_derivative,
    spline_derham_incidence,
)
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.transfer.hierarchy import transfer_between_spaces


@pytest.mark.parametrize("p", [2, 3])  # p = 5: benchmark material
def bench_complex_is_exact_on_a_curved_graded_patch(p):
    """The dense oracle equals the analytic incidence (entries 0, +-1) and d d = 0.

    Measured gap to the analytic incidence ~1e-14 (3 x 2 cells; the test runs 2 x 2).
    """
    r = p - 1
    mesh = _mesh((2, 2), p)
    spaces = _complex(mesh, p, r, "d")
    counts = _counts(mesh, p, r)
    for source, target in PAIRS:
        analytic, _ = spline_derham_incidence(source, target, counts)
        # the cell-local sparse fit, any degree (twice overdetermined per cell)
        local, _ = local_discrete_derivative(spaces[source], spaces[target])
        # the fit of the degree-5 rows is ill-conditioned on graded cells: 2e-8
        tolerance = 1e-9 if p < 5 else 1e-6
        assert np.abs(local.todense() - analytic.toarray()).max() < tolerance
        if p == 2:  # the global dense oracle (p = 3 is the same path)
            matrix, _ = discrete_derivative(spaces[source], spaces[target])
            assert np.abs(matrix - analytic.toarray()).max() < 1e-9, (source, target)
    d_grad = spline_derham_incidence("h1", "hcurl", counts)[0]
    d_curl = spline_derham_incidence("hcurl", "l2", counts)[0]
    d_rot = spline_derham_incidence("h1", "hdiv", counts)[0]
    d_div = spline_derham_incidence("hdiv", "l2", counts)[0]
    assert abs(d_curl @ d_grad).max() == 0 and abs(d_div @ d_rot).max() == 0


def bench_the_b_normalised_complex_is_exact_too():
    """B-splines in the reduced factors: ``D`` is diagonally rescaled, still exact."""
    p, r = 2, 1
    mesh = _mesh((2, 2), p)
    spaces = _complex(mesh, p, r, "b")
    grad, _ = discrete_derivative(spaces["h1"], spaces["hcurl"])
    curl, _ = discrete_derivative(spaces["hcurl"], spaces["l2"])
    rot, _ = discrete_derivative(spaces["h1"], spaces["hdiv"])
    div, _ = discrete_derivative(spaces["hdiv"], spaces["l2"])
    assert np.abs(curl @ grad).max() < 1e-9 and np.abs(div @ rot).max() < 1e-9


@pytest.mark.parametrize("p", [2])  # p = 3: same path, benchmark material
def bench_the_transfer_is_exact_and_commutes_with_d(p):
    """A coarse field IS a fine field (measured 2e-15), restrict(prolong) = id, and
    ``P D = D P`` to round-off (measured 4e-16), every member, graded + curved."""
    r = p - 1
    coarse_mesh, fine_mesh = _mesh((2, 2), p), _mesh((4, 4), p)
    coarse, fine = _complex(coarse_mesh, p, r, "d"), _complex(fine_mesh, p, r, "d")
    transfers = {k: transfer_between_spaces(coarse[k], fine[k]) for k in coarse}
    assert {type(t).__name__ for t in transfers.values()} == {"SplineDerhamTransfer"}
    rng = np.random.default_rng(0)
    points = xp.asarray(rng.uniform(0.03, 0.97, size=(40, 2)))
    for kind, transfer in transfers.items():
        c = xp.asarray(rng.normal(size=coarse[kind].dofsl.shape))
        f = transfer.prolong(c)
        before = scimba.vmap(
            lambda q: coarse[kind].local_evaluate_pure(coarse[kind], c, q)
        )(points)
        after = scimba.vmap(lambda q: fine[kind].local_evaluate_pure(fine[kind], f, q))(
            points
        )
        assert float(xp.abs(before - after).max() / xp.abs(before).max()) < 1e-12, kind
        assert float(xp.abs(transfer.restrict_primal(f) - c).max()) < 1e-12, kind
    counts_c, counts_f = _counts(coarse_mesh, p, r), _counts(fine_mesh, p, r)
    for source, target in PAIRS:
        d_c = spline_derham_incidence(source, target, counts_c)[0]
        d_f = spline_derham_incidence(source, target, counts_f)[0]
        x = rng.normal(size=coarse[source].dofsl.shape)
        left = np.asarray(transfers[target].prolong(xp.asarray(d_c @ x[:, 0])[:, None]))
        right = d_f @ np.asarray(transfers[source].prolong(xp.asarray(x)))
        assert np.abs(left - right).max() < 1e-12, (source, target)


@pytest.mark.parametrize(
    "kind,p,levels,expected",
    [
        ("h1", 2, (4, 8), 2.3),  # bound lowered from 2.6, not probed at 4 -> 8
        ("hcurl", 2, (3, 6), 1.9),  # bound not probed at 3 -> 6
        ("hdiv", 2, (3, 6), 1.9),  # bound not probed at 3 -> 6
    ],
)
def bench_the_hodge_problems_converge_at_theory_on_the_curved_graded_patch(
    kind, p, levels, expected
):
    """Poisson (p + 1), curl-curl + mass and grad-div + mass (p) in L2.

    Measured last rate (grading 8, shear 0.3): h1 p = 2 3.12 and p = 3 3.80
    (4 -> 8 -> 16 cells); hcurl p = 2 2.11 and hdiv p = 2 2.09 (4 -> 8; two
    levels only, each vector solve is mostly compilation); at 4 -> 8 -> 16
    the vector rates are 2.06 / 2.03 (p = 2) and 2.98 / 2.92 (p = 3). The test
    runs 3 -> 6 for the vector spaces (rate under refinement: a convergence
    study, kept out of the tests).
    """
    exact = _u_scalar if kind == "h1" else _u_field
    wrap = (
        (lambda x, mu=None: exact(x)[None])
        if kind == "h1"
        else (lambda x, mu=None: exact(x))
    )
    errors = []
    for n in levels:
        solved = EllipticFEscheme.solve(_scheme(kind, p, _mesh((n, n), p)), max_iter=1)
        errors.append(float(l2_error(solved, wrap, True)))
    rates = [np.log(a / b) / np.log(2) for a, b in zip(errors, errors[1:])]
    assert rates[-1] > expected, (errors, rates)
