"""Slow runs moved from tests/test_jax/linear_approximation/test_analysis_suitable_spaces.py (each took more than 10 s)."""

import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1
from test_jax.linear_approximation import test_singular_points as sp
from test_jax.linear_approximation.test_analysis_suitable_spaces import (
    _REFERENCE,
    _classes,
    _space_at_the_vertex,
    g1,
    np,
    sp,
)
from test_jax.mapping.test_analysis_suitable import star

from scimba_jax.mapping.analysis_suitable import make_analysis_suitable


@pytest.mark.parametrize("nu, kind", [(3, "coons"), (5, "coons"), (5, "bubble")])
def bench_the_c1_space_of_the_analysis_suitable_star(nu, kind):
    """The input is refused (every interface ``general``); after the
    construction every interface is analysis-suitable, the vertex carries
    ``nu + 3`` DOFs (C^1) and 6 (C^2), and the gradient jumps 5e-15 to
    4e-14 (random DOFs, 1000 points on the interfaces) with C^2 at the
    vertex. The dimensions are the bilinear star's for the Coons stars;
    the perturbed one has 2 more (110 / 108): one of its interfaces came
    out with ``alpha_b`` proportional to ``alpha_a`` (lower-degree gluing
    data, a larger C^1 space across it, Collin, Sangalli and Takacs)."""
    macro = star(nu, kind)
    block = g1._block(macro, 2, 4)
    assert _classes(block) == {"general"}
    with pytest.raises(ValueError, match="without locking"):
        sp._glued(block, vertex="c2")
    out, report = make_analysis_suitable(macro)
    assert report.status == "converged"
    block = g1._block(out, 2, 4)
    assert _classes(block) == {"analysis_suitable"}
    (n_c1, rank_c1), (n_c2, rank_c2) = (
        _space_at_the_vertex(block, mode) for mode in ("c1", "c2")
    )
    assert (rank_c1, rank_c2) == (nu + 3, 6)
    assert n_c1 - n_c2 == nu - 3
    reference = _REFERENCE[nu]
    if kind == "coons":
        assert (n_c1, n_c2) == reference
    else:
        assert n_c1 >= reference[0], n_c1
    spaces, patches, extraction, _ = sp._glued(block, vertex="c2")
    grad, _ = g1._jumps(block, spaces, patches, extraction)
    assert grad < 1e-11, grad


def bench_a_plate_converges_on_the_analysis_suitable_star():
    """Simply supported plate on the pentagon, its inner control points
    perturbed then made analysis-suitable, C^2 at the vertex: measured L2
    1.27e-3, 3.87e-5, 1.28e-6 for 2 / 4 / 8 cells (rates 5.04, 4.92; the test
    runs 2 / 4 cells; the bilinear star gives 4.4 to 5.2). With C^0 at the
    vertex the error is
    above 1, as on the bilinear star. At 8 cells the extraction keeps
    rounding fill (1e-14) in a unit row, which the Dirichlet lifting must
    not read as a weighted row."""
    out, _ = make_analysis_suitable(star(5, "bubble"))
    errors = [
        sp._errors(out, n, "plate", sp._pentagon_plate, vertex="c2")[0] for n in (2, 4)
    ]
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert rates.min() > 3.8, (errors, rates)
    c0 = sp._errors(out, 2, "plate", sp._pentagon_plate, vertex="c0")[0]
    assert c0 > 1e2 * errors[0], (c0, errors)


def bench_poisson_converges_at_order_four_on_the_analysis_suitable_star():
    """Valence 5, Coons star made analysis-suitable, 2 / 4 / 8 cells per
    patch, C^2 at the vertex. Measured L2 3.2e-3, 1.4e-4, 8.6e-6 (rates
    4.49, 4.05), H1 4.8e-2, 4.8e-3, 5.9e-4 (3.32, 3.02); valence 3: L2 rates
    4.05, 3.98. The test runs 2 cells only, bound = measured x 1.4 (the rates
    are a convergence study, kept out of the tests)."""
    out, _ = make_analysis_suitable(star(5, "coons"))
    l2, h1 = sp._errors(out, 2, "poisson", g1._exact, vertex="c2")
    assert l2 < 4.5e-3 and h1 < 6.7e-2, (l2, h1)
