"""Slow checks moved out of unit tests (over 10 s cold)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_spline_auxiliary_space import (
    _FORMS,
    _curved,
    _one_patch,
    xp,
)

from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.spline_auxiliary_space import (
    spline_auxiliary_space,
)
from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme


from test_jax.linear_approximation.test_spline_auxiliary_space import (_asp_set_up, _compiles, _field_t_junction, _h1_strips_solve, _nested_t_junction, jax)  # noqa: F401

@pytest.mark.parametrize("kind", ["hcurl", "hdiv"])
def bench_the_preconditioner_is_symmetric_and_flat_in_h(kind):
    """Curved graded patch (a domain with corners), p = 2, 8 and 16 cells.

    Measured PCG iterations 8 / 8 for both members (the ``(H1_0)^2``
    auxiliary space of before: 12 / 16 and 12 / 15).
    """

    def layout(n):
        return _one_patch(_curved, np.zeros(1), n, 4.0)

    counts = []
    for n, levels in ((8, 2), (16, 3)):
        seq = SplineDeRham(layout(n), 2)
        container = seq.container(kind, _FORMS[kind])
        level = level_from_scheme(container)
        asp = spline_auxiliary_space(layout, 2, kind, n, levels, container)
        apply = asp.build()
        rng = np.random.default_rng(2)
        u, v = (xp.asarray(rng.normal(size=level.n_dofs)) for _ in range(2))
        uv, vu = float(u @ apply(v)), float(v @ apply(u))
        assert abs(uv - vu) < 1e-10 * abs(uv)
        assert float(u @ apply(u)) > 0.0
        b = u * asp.free
        _, n_iter, _ = cg_lax(
            level.matvec, b, tol=1e-8 * float(xp.linalg.norm(b)), precond=apply
        )
        counts.append(int(n_iter))
    assert counts[1] <= counts[0] + 1 and counts[1] <= 10, counts


def bench_on_a_nested_segment_the_auxiliary_space_counts_are_the_matching_ones():
    """PCG (1e-8) of ``curl curl + 1`` on the warped T-junction, p = 2,
    coarsest 2 cells: nested segments 7 / 8 / 8 at n = 4 / 8 / 16 (2 / 3 / 4
    levels), the matching mesh 7 / 8 / 8; H(div) the same; p = 3 nested
    8 / 8 / 8 (H(curl)), 7 / 8 / 8 (H(div)) against 7 / 8 / 8. H1 multigrid
    (Chebyshev) 4 / 4 / 4 both (p = 2). Here H(curl), n = 4 / 8."""
    from test_jax.linear_approximation.test_spline_derham_multipatch import _macro

    from scimba_jax.linear_approximation.solvers.krylov import cg_lax
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    layout = _nested_t_junction(_macro("tjunction"))
    counts = []
    for n, levels in ((4, 2), (8, 3)):
        seq = SplineDeRham(layout(n), 2)
        container = seq.container("hcurl", _FORMS["hcurl"])
        level = level_from_scheme(container)
        apply = spline_auxiliary_space(layout, 2, "hcurl", n, levels, container).build()
        free = np.ones(level.n_dofs)
        free[seq.boundary_dofs("hcurl")] = 0.0
        b = xp.asarray(np.random.default_rng(4).normal(size=level.n_dofs) * free)
        _, its, _ = cg_lax(
            level.matvec, b, tol=1e-8 * float(xp.linalg.norm(b)), precond=apply
        )
        counts.append(int(its))
    assert counts[1] <= counts[0] + 1 and max(counts) <= 10, counts


@pytest.mark.parametrize("run", [_h1_strips_solve, _asp_set_up])
def bench_the_set_up_and_solve_compile_as_many_programs_at_two_refinements(run):
    """H1 multigrid (strips, set-up and solve) or ASP set-up, fine 4 then 8 (2 levels).

    Cold compile caches for each (after one run at fine 2 for the process's
    one-time programs). The set-up kernels evaluate their batches in chunks
    of ``MAXIMUM`` points (``padded_call``, the smallest bucket): every batch
    has one shape and both refinements compile the same programs. Per extra
    level: the Galerkin projection (1) and, in the ASP's Chebyshev cycles,
    the power iterations (2) (``notes/spline_auxiliary_space.md``).
    """
    layout = _field_t_junction((2, 3, 5), graded=False)
    run(layout, 2)
    counts = {}
    for n in (4, 8):
        jax.clear_caches()
        with _compiles() as names:
            run(layout, n)
        counts[n] = len(names)
    assert counts[4] == counts[8], counts
