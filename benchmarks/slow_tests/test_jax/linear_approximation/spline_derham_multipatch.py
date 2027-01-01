# ruff: noqa: F821
"""Convergence studies and slow runs moved from tests/test_jax/linear_approximation/test_spline_derham_multipatch.py (rates under refinement, runs over 5 s)."""

import numpy as np
import pytest
import test_jax.linear_approximation.test_spline_derham_multipatch as _src
from test_jax.linear_approximation.test_spline_derham_multipatch import (
    _MASS,
    _MG_BOUNDS,
    GRADING,
    _compiled_names,
    _field_values,
    _layout,
    _mg_iterations,
    xp,
)

import scimba
from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.solvers.newton import LinearSolve

globals().update(
    {
        k: v
        for k, v in vars(_src).items()
        if not k.startswith("__") and not k.startswith("test_")
    }
)


@pytest.mark.parametrize("p,expected", [(2, (2.3, 1.5))])
def bench_the_projections_converge(p, expected):
    """``Pi_0`` at ``p + 1``, ``Pi_2`` (H(div)) at ``p``, O-grid, 2 -> 4 (the
    p = 3 / 5 rates and the 4 -> 8 rate are a convergence study, kept out of
    the tests; bounds below not probed at 2 -> 4).

    Measured last rates: p = 2 3.6 / 2.2, p = 3 4.6 / 3.5 (p = 5: 6.6 / 5.7).
    """
    errors = {"h1": [], "hdiv": []}
    for n in (2, 4):
        seq = SplineDeRham(_layout("ogrid", n, 1.0), p)
        for kind, f, exact in (
            ("h1", lambda x: _scalar_exact(x.T)[0], _scalar_exact),
            ("hdiv", _flux, _flux_exact),
        ):
            container = seq.container(kind, _l2_form(kind), essential=False)
            container._store_dofs(xp.asarray(seq.projection(kind, f))[:, None])
            errors[kind].append(float(l2_error(container, exact, True)))
    for kind, bound in zip(("h1", "hdiv"), expected):
        e = errors[kind]
        assert np.log2(e[-2] / e[-1]) > bound, (kind, e)


@pytest.mark.parametrize(
    "name,kind,p,levels,grading,expected",
    [
        ("ogrid", "h1", 2, (2, 4), 1.0, 2.5),
        ("ogrid", "hcurl", 2, (2, 4), 1.0, 1.6),
        ("ogrid", "hdiv", 2, (2, 4), 1.0, 1.6),
        ("tjunction", "h1", 3, (4, 8), GRADING, 2.6),  # measured 2.84 at 4 -> 8
        ("tjunction", "hcurl", 2, (4, 8), GRADING, 1.6),
        ("annulus", "hdiv", 2, (4, 8), 1.0, 1.7),
    ],
)
def bench_the_hodge_laplacians_converge(name, kind, p, levels, grading, expected):
    """Poisson (L2 at ``p + 1``), curl-curl + mass and grad-div + mass (``p``).

    Measured last rates: O-grid p = 2 3.22 / 2.10 / 2.08, p = 5 hcurl 5.61
    (4 -> 8); T-junction graded p = 3 Poisson 3.92, p = 2 curl-curl 1.96,
    p = 3 grad-div 2.97; annulus grad-div p = 2 (4 -> 8) 1.85. The tests use
    two levels only (rate study with more levels / p = 5 is benchmark
    material); the bounds on the O-grid (2 -> 4) and the T-junction (4 -> 8)
    were lowered from the last-pair rates and not probed at those levels.
    """
    form, exact = _problem(name, kind)
    errors = []
    for n in levels:
        seq = SplineDeRham(_layout(name, n, grading), p)
        container = seq.container(kind, form)
        container.solve_linear(tol=1e-12, max_iter_linear=20000)
        errors.append(float(l2_error(container, exact, True)))
    rate = np.log2(errors[-2] / errors[-1])
    assert rate > expected, (errors, rate)


@pytest.mark.parametrize("name", ["tjunction", "ogrid", "star5"])
def bench_the_glued_traces_do_not_jump(name):
    """A random conforming field: value, tangential or normal trace continuous.

    Measured 4e-16 (T-junction, star) and 3e-12 (O-grid, curved arcs).
    """
    seq = SplineDeRham(_layout(name, 2, GRADING), 2)
    traces = seq.block_mesh.interface_traces()
    rng = np.random.default_rng(0)
    for kind in ("h1", "hcurl", "hdiv"):
        local = seq.local(kind, rng.normal(size=seq.n_global(kind)))
        spaces = seq.spaces(kind)
        worst, scale = 0.0, 0.0
        for f in range(len(traces.patch_left)):
            sides = []
            for patch, cell, y in (
                (traces.patch_left[f], traces.cell_left[f], traces.x_hat_left[f]),
                (traces.patch_right[f], traces.cell_right[f], traces.x_hat_right[f]),
            ):
                cells = np.full(np.shape(y)[0], cell)
                dofs = xp.asarray(local[patch][:, None])
                sides.append(_field_values(spaces[patch], dofs, cells, np.asarray(y)))
            jump = sides[0] - sides[1]
            n = np.asarray(traces.normals[f])
            if kind == "hcurl":
                jump = jump[:, 0] * n[:, 1] - jump[:, 1] * n[:, 0]
            elif kind == "hdiv":
                jump = (jump * n).sum(axis=1)
            worst = max(worst, float(np.abs(jump).max()))
            scale = max(scale, float(np.abs(sides[0]).max()))
        assert worst < 1e-10 * scale, (kind, worst)


@pytest.mark.skipif(scimba.get_backend() != "jax", reason="JAX compile log")
def bench_the_cell_family_of_every_member_is_one_program():
    """The T-junction has two patch shapes (A has twice the cells along v): the
    tables of every member come from the family program, none per shape, and
    new breaks compile nothing. n = 4: at n = 2 the symmetric breaks of B and C
    are uniform, their plain maps have no ``jets`` and the family stands down."""

    def build(grading):
        def run():
            seq = SplineDeRham(_layout("tjunction", 4, grading, quad_order=4), 2)
            for kind in ("h1", "hcurl", "l2"):  # hdiv: the hcurl program
                seq.container(kind, _MASS, essential=False)

        return _compiled_names(run)

    first = build(GRADING)
    assert "jit(_space_tables)" not in first, first
    assert first.count("jit(_family_tables)") <= 4, first
    assert build(3.0) == []


@pytest.mark.parametrize(
    "name,kind,p", [("curved", "hdiv", 3), ("tjunction", "hdiv", 2)]
)
def bench_multigrid_counts(name, kind, p):
    count = _mg_iterations(name, kind, p, 2)
    assert count <= _MG_BOUNDS[(name, kind, p)], count


def bench_c1_poisson_and_biharmonic_converge_on_nested_segments():
    """Four patches, two of them refined twice (nested segments), cubic
    splines, homogeneous Dirichlet: Poisson L2 rate 3.41 then 4.29 (n = 2,
    4, 8), biharmonic L2 3.97 then 4.31, H1 2.97 then 3.20. The C^0 space
    diverges on the biharmonic (L2 2.6e3, 2.1e4, 2.1e5). Run at n = 2, 4."""
    poisson = LaplacianWeakForm(dim=2, f=lambda x: 2 * np.pi**2 * _sine(x))
    errors = {}
    for name, form, continuity in (
        ("poisson", poisson, 1),
        ("biharmonic", _Biharmonic(), 1),
        ("c0", _Biharmonic(), 0),
    ):
        for n in (2, 4):
            container = SplineDeRham(_boxes("four_nested", n), 3).container(
                "h1", form, continuity=continuity
            )
            container.solve(solver=LinearSolve())
            errors[name, n] = np.sqrt(
                sum(float(l2_error(s, _sine)) ** 2 for s in container.schemes)
            )
    for name in ("poisson", "biharmonic"):
        assert np.log2(errors[name, 2] / errors[name, 4]) > 3.2, errors
    assert errors["c0", 4] > errors["c0", 2] > 1.0, errors


def bench_multigrid_by_break_removal_is_flat_in_h():
    """H1 PCG, V(2, 2): annulus 4 / 4, graded T-junction 7 / 8 at 8 / 16 cells."""
    counts = _src._removal_counts(((8, 2), (16, 3)))
    for name, (coarse, fine) in counts.items():
        assert fine <= coarse + 2 and fine <= 11, counts


def bench_c1_multigrid_by_break_removal_is_flat_on_nested_segments():
    """C^1 p = 2 at n = 8 / 16: 4 / 4 iterations."""
    counts = _src._c1_nested_counts(((8, 2), (16, 3)))
    assert max(counts) <= 5 and counts[1] <= counts[0] + 1, counts
