"""Isoparametric Hermite-Bezier elements with vertex frames and betas (S5).

Plan ``notes/gk_multipatch_plan.md``, section 2.6 and step S5. A mesh of
quadrilateral HB elements whose vertices carry a point and frame vectors,
each element reading them through its scaling factors beta
(``hermite_bezier_frame_extraction``); the same ``E`` maps the geometry DOFs
to the element maps and the solution DOFs to the element fields. The
geometry here: the HB interpolant, element by element, of a smooth warp of
the unit square on a non-uniform 3 x 3 grid, with arbitrary per-vertex
scalings of the frame vectors (cancelled by the betas) and one element
whose axes are swapped. Checked: with a constant beta ratio on every edge
the frame space is the exact C^n space of the generic builder (rank test);
linear functions are represented exactly (patch test); with a ratio that
varies along an edge, the gradient jumps inside that edge and not at its
vertices (the derivation of 2.6, confirmed).
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.continuity import (
    _match_points,
    _physical_jets,
    continuity_extraction,
    interface_gluing,
)
from scimba_jax.linear_approximation.basis.vertex_extraction import (
    QUAD_CORNERS,
    hermite_bezier_frame_extraction,
    isoparametric_patches,
)

xp = scimba.xp


def _warp(z):
    return xp.stack(
        [z[0] + 0.15 * xp.sin(np.pi * z[1]), z[1] + 0.1 * xp.sin(np.pi * z[0])]
    )


def _warp_derivatives(point, n):
    """``d^(a, b) G`` at a point, ``a, b <= n`` (nested forward mode)."""
    funcs = {(0, 0): _warp}
    for a in range(n + 1):
        for b in range(n + 1):
            if (a, b) == (0, 0):
                continue
            prev, axis = (funcs[(a - 1, b)], 0) if a else (funcs[(a, b - 1)], 1)
            funcs[(a, b)] = (
                lambda g, k: lambda w: scimba.jacfwd(g)(w)[:, k]  # noqa: E731
            )(prev, axis)
    return {k: np.asarray(g(xp.asarray(point))) for k, g in funcs.items()}


def _mesh(nx, ny, n, swapped=()):
    """Cells, betas, directions and geometry DOFs of the warped grid.

    Vertex frame: ``X^(r_u, r_v) = d^(r_u, r_v) G / (a_v^r_u b_v^r_v)``
    with random ``a_v``, ``b_v``; the betas ``h a_v`` and ``h b_v`` give
    back each element's HB interpolant of ``G``. An element in ``swapped``
    has its axes exchanged (its ``s`` follows the vertex direction ``v``).
    """
    bx = np.linspace(0.0, 1.0, nx + 1) ** 1.3
    by = np.linspace(0.0, 1.0, ny + 1) ** 1.2
    rng = np.random.default_rng(0)
    n_v = (nx + 1) * (ny + 1)
    a, b = rng.uniform(0.5, 2.0, n_v), rng.uniform(0.5, 2.0, n_v)
    per = n + 1
    geometry = np.zeros((n_v * per * per, 2))
    for i in range(nx + 1):
        for j in range(ny + 1):
            v = i * (ny + 1) + j
            d = _warp_derivatives(np.array([bx[i], by[j]]), n)
            for r_u in range(per):
                for r_v in range(per):
                    geometry[v * per * per + r_u * per + r_v] = d[(r_u, r_v)] / (
                        a[v] ** r_u * b[v] ** r_v
                    )
    cells, betas, directions = [], [], []
    for i in range(nx):
        for j in range(ny):
            hx, hy = bx[i + 1] - bx[i], by[j + 1] - by[j]
            swap = len(cells) in swapped
            cell, beta, direction = [], [], []
            for k_s, k_t in QUAD_CORNERS:
                if swap:
                    v = (i + k_t) * (ny + 1) + j + k_s
                    beta.append([hy * b[v], hx * a[v]])
                    direction.append([1, 0])
                else:
                    v = (i + k_s) * (ny + 1) + j + k_t
                    beta.append([hx * a[v], hy * b[v]])
                    direction.append([0, 1])
                cell.append(v)
            cells.append(cell)
            betas.append(beta)
            directions.append(direction)
    return np.array(cells), np.array(betas), np.array(directions), geometry


def _physical(patch, coefficients, y, order):
    """Physical jets of a field of one element at reference points."""
    cols, values = patch.basis_jets(y, order)
    _, jac, hess = patch.map_jets(y)
    phys = _physical_jets(values, jac, hess, 2, order)
    return np.einsum("mrw,mw->mr", phys, coefficients[cols])


def _edge_jumps(frame, patches, s, seed=0):
    """Per interior edge, the relative gradient jump of a random field at ``s``."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((frame.extraction.n_global, 1))
    parts = [np.asarray(p)[:, 0] for p in frame.extraction.apply(xp.asarray(g))]
    out = []
    for spec in frame.edges.interfaces:
        axis, is_max = spec.side_a
        y_a = np.zeros((s.size, 2))
        y_a[:, 1 - axis] = s
        y_a[:, axis] = float(is_max)
        x_a, _, _ = patches[spec.patch_a].map_jets(y_a)
        y_b = _match_points(patches[spec.patch_b], spec.side_b, x_a)
        g_a = _physical(patches[spec.patch_a], parts[spec.patch_a], y_a, 1)[:, 1:]
        g_b = _physical(patches[spec.patch_b], parts[spec.patch_b], y_b, 1)[:, 1:]
        out.append(np.abs(g_a - g_b).max(axis=1) / np.abs(g_a).max())
    return np.array(out)


@pytest.mark.parametrize("order", [1, 2])
def test_a_constant_ratio_frame_space_is_the_generic_exact_space(order):
    """Bicubic (C^1) and quintic (C^2) HB, 4 elements, one with swapped axes.

    The generic builder (plan 2.4) on the same element maps gives the same
    space: ``rank [E_gen, E_beta] = rank E_gen = rank E_beta`` (36 and 81
    DOFs, 4 and 9 per vertex). Measured on 3 x 3 elements (64 and 144 DOFs):
    ratio variation 2e-16, the
    ``(N + 1)``-th singular value of ``[E_gen, E_beta]`` 4e-16 (n = 1) and
    7e-16 (n = 2) relative, the ``N``-th 0.34 and 0.22 (bounds not probed on
    2 x 2).
    """
    cells, betas, directions, geometry = _mesh(2, 2, order, swapped=(3,))
    frame = hermite_bezier_frame_extraction(cells, order, betas, directions)
    assert frame.edges.ratio_variation.max() < 1e-12
    assert frame.extraction.masters is None
    patches = isoparametric_patches(frame, geometry)
    generic, report = continuity_extraction(patches, frame.edges.interfaces)
    assert {g.kind for g in report.gluing} == {"trivial"}
    n_global = frame.extraction.n_global
    assert report.n_global == n_global == 9 * (order + 1) ** 2
    both = np.hstack([generic.matrix().toarray(), frame.extraction.matrix().toarray()])
    sv = np.linalg.svd(both, compute_uv=False) / np.linalg.norm(both, 2)
    assert sv[n_global - 1] > 1e-2 and sv[n_global] < 1e-12, sv[
        n_global - 1 : n_global + 1
    ]


@pytest.mark.parametrize("varying", [False, True])
def test_linear_functions_are_represented_exactly(varying):
    """``u = a + b . x``: DOFs ``a + b . X`` (points), ``b . X^r`` (frame vectors).

    Isoparametric, so it holds whatever the betas (constant or varying
    ratio). Measured value 7e-16 and gradient 3e-15 at random points.
    """
    cells, betas, directions, geometry = _mesh(3, 3, 1, swapped=(4,))
    if varying:
        betas[5, 1, 0] *= 1.4
    frame = hermite_bezier_frame_extraction(
        cells, 1, betas, directions, check="report" if varying else "raise"
    )
    assert bool(frame.edges.varying()) == varying
    patches = isoparametric_patches(frame, geometry)
    a, b = 0.7, np.array([1.3, -0.4])
    dofs = geometry @ b
    dofs[0 :: frame.n_per_vertex] += a  # the points' rows
    parts = frame.extraction.apply(xp.asarray(dofs[:, None]))
    rng = np.random.default_rng(1)
    for patch, part in zip(patches, parts):
        y = rng.random((16, 2))
        jets = _physical(patch, np.asarray(part)[:, 0], y, 1)
        x, _, _ = patch.map_jets(y)
        assert np.abs(jets[:, 0] - a - x @ b).max() < 1e-13
        assert np.abs(jets[:, 1:] - b).max() < 1e-12


def test_a_varying_ratio_jumps_inside_the_edge_and_not_at_its_vertices():
    """Plan 2.6, confirmed: ``rho_0 != rho_1`` gives ``C^1`` at the vertices only.

    2 x 2 elements; the normal factor of the top-right element at the top
    vertex of the middle vertical edge is multiplied by 1.4 (its other edge
    there is on the boundary, so the mesh stays ``C^0``). Measured on that
    edge: rho 1.46 then 2.05, gradient jumps 0 and 2e-16 at the ends, 1.5e-2
    to 0.12 inside; the other three edges below 2e-15. The generic builder
    reads its gluing data as ``"general"`` (ratio variation 0.29, defect
    5.7e-3).
    """
    cells, betas, directions, geometry = _mesh(2, 2, 1)
    betas[3, 1, 0] *= 1.4
    with pytest.raises(ValueError, match="C\\^1 at their vertices only"):
        hermite_bezier_frame_extraction(cells, 1, betas, directions)
    frame = hermite_bezier_frame_extraction(cells, 1, betas, directions, check="report")
    edges = frame.edges
    assert edges.trace_defect.max() < 1e-14  # still C^0
    (bad,) = edges.varying()
    assert sorted(edges.vertices[bad]) == [4, 5]
    patches = isoparametric_patches(frame, geometry)
    s = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    jumps = _edge_jumps(frame, patches, s)
    others = np.delete(jumps, bad, axis=0)
    assert others.max() < 1e-12, others.max()
    assert jumps[bad, [0, -1]].max() < 1e-13, jumps[bad]
    assert jumps[bad, 1:-1].min() > 1e-3, jumps[bad]
    kinds = [
        interface_gluing(patches, spec, i).kind
        for i, spec in enumerate(edges.interfaces)
    ]
    assert kinds[bad] == "general"
    assert {k for i, k in enumerate(kinds) if i != bad} == {"trivial"}


def test_mismatched_tangential_factors_are_refused():
    """Two elements reading one edge's tangent with different factors: not C^0."""
    cells, betas, directions, _ = _mesh(2, 1, 1)
    betas[1, 0, 1] *= 1.1  # element 1, corner (0, 0), along the shared edge
    with pytest.raises(ValueError, match="not even C\\^0"):
        hermite_bezier_frame_extraction(cells, 1, betas, directions)
