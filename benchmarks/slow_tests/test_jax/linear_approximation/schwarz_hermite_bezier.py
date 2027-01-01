"""Slow checks moved out of unit tests (over 10 s cold)."""

from test_jax.linear_approximation.test_schwarz_hermite_bezier import _scheme, _solve

from scimba_jax.linear_approximation.solvers.schwarz import (
    GDSWCoarse,
    GeometricCoarse,
    Subdomains,
)


def bench_the_two_level_count_is_bounded_under_refinement():
    """4 x 4 cells per subdomain, 2^2 / 4^2 / 8^2 subdomains (8^2 to 32^2 cells).

    Measured (CG to 1e-10): one level 17 / 21 / 31, geometric (one coarse
    cell per subdomain) 16 / 16 / 15, GDSW 16 / 18 / 19.
    """
    one, geometric, gdsw = [], [], []
    for n, parts in ((8, 2), (16, 4), (32, 8)):
        rule = Subdomains(parts=(parts, parts), overlap=1)
        one.append(_solve(n, parts)[1])
        geometric.append(_solve(n, parts, coarse=GeometricCoarse(_scheme(parts)))[1])
        gdsw.append(_solve(n, parts, coarse=GDSWCoarse(rule))[1])
    assert one[-1] > one[0] + 5
    assert max(geometric) <= geometric[0] + 2
    assert max(gdsw) <= gdsw[0] + 4
