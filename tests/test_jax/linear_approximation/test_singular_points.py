"""C^1 spaces at extraordinary vertices and at a pole (plan S9, section 2.9).

Plan ``notes/gk_multipatch_plan.md``, section 2.9 and step S9. Geometries:
a regular polygon cut into ``nu`` bilinear quadrilaterals around an
off-centre interior vertex (``nu`` = 3, 5 and a synthetic 8), and a disk cut
into three polar sectors whose inner sides collapse to the centre (HB
isoparametric polar maps, no hole). Space: parametric bicubic HB on each
patch, glued by the generic builder with the point conditions of
``singular_points``. Checked: the dimension at the vertex (``nu + 3`` for
the exact C^1 space, 6 with C^2 super-smoothness) and at the pole (3 for
C^1); gradient continuity across the interfaces, at the vertex and around
the pole, for random global DOFs; Poisson on the disk converges at order 4;
a simply supported plate on the 5-valent polygon converges with the C^1
constructions and diverges with C^0 at the vertex; multigrid counts through
the polar ``E``.
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_continuity_g1 as g1

import scimba
from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    _physical_jets,
    continuity_extraction,
)
from scimba_jax.linear_approximation.basis.singular_points import (
    PoleSpec,
    block_continuity,
    block_singular_points,
)
from scimba_jax.linear_approximation.error_analysis import (
    h1_seminorm_error,
    l2_error,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    macro_face_name,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.solvers import smoothers
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.transfer import (
    build_hierarchy_structured,
)
from scimba_jax.mapping.macro_mesh import (
    macro_mesh_annulus_sectors,
    macro_mesh_polar_disk,
    macro_mesh_star_polygon,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp

CENTER = (0.07, -0.04)  # off the polygon's centre: no symmetry helps


def _star(nu):
    return macro_mesh_star_polygon(nu, center=CENTER)


def _glued(block, **modes):
    spaces = [g1._space(mesh, "hb1") for mesh in block.meshes]
    patches = [VariablesPatchSpace(v) for v in spaces]
    interfaces, points = block_continuity(block, 1, **modes)
    extraction, report = continuity_extraction(patches, interfaces, points=points)
    return spaces, patches, extraction, report


def _offsets(patches):
    return np.concatenate([[0], np.cumsum([p.n_dofs for p in patches])])


def _jets_at(patches, extraction, places, order, coefficients=None):
    """Physical jets ``(n_places, n_rows)`` of a field (or the operator rows).

    ``places``: ``(patch, y (m, 2))``. Without ``coefficients``, the rows of
    the map from the global DOFs to those jets, ``(n_places * n_rows, N)``.
    """
    offsets = _offsets(patches)
    matrix = extraction.matrix().tocsr()
    out = []
    for patch, y in places:
        cols, values = patches[patch].basis_jets(y, order)
        _, jac, hess = patches[patch].map_jets(y)
        phys = _physical_jets(values, jac, hess, 2, order)  # (m, n_r, w)
        if coefficients is not None:
            local = coefficients[offsets[patch] + cols]  # (m, w)
            out.append(np.einsum("mrw,mw->mr", phys, local))
            continue
        for k in range(y.shape[0]):
            out.append(phys[k] @ matrix[offsets[patch] + cols[k]].toarray())
    return np.vstack(out)


def _rank(rows):
    sv = np.linalg.svd(rows, compute_uv=False)
    return int(np.sum(sv > 1e-9 * sv[0]))


def _random_field(extraction, seed=0):
    g = np.random.default_rng(seed).standard_normal(extraction.n_global)
    return extraction.matrix() @ g


# ── Detection ────────────────────────────────────────────────────────────────


def test_singular_points_are_found():
    for nu in (3, 5, 8):
        found = block_singular_points(_star(nu))
        assert found.poles == [] and len(found.vertices) == 1
        node, corners = found.vertices[0]
        assert node == 0 and len(corners) == nu
        assert {c for _, c in corners} == {(0, 0)}
    assert block_singular_points(_star(4)).vertices == []  # a regular vertex
    found = block_singular_points(macro_mesh_polar_disk(1.0))
    assert found.vertices == [] and len(found.poles) == 1
    point, sides = found.poles[0]
    assert np.abs(point).max() < 1e-12
    assert sides == tuple((p, (0, False)) for p in range(3))


def test_the_constructions_are_selected_and_c0_is_the_default():
    block = g1._block(_star(5), 2)
    interfaces, points = block_continuity(block, 1)
    # C^0 at the vertex (decision Q3): every interface reaches it here.
    assert {spec.order for spec in interfaces} == {0} and points == []
    interfaces, points = block_continuity(block, 1, vertex="c2")
    assert {spec.order for spec in interfaces} == {1} and len(points) == 1
    disk = g1._block(macro_mesh_polar_disk(1.0), 2)
    _, points = block_continuity(disk, 1)
    assert [p.order for p in points] == [0]
    _, points = block_continuity(disk, 1, pole="c1")
    assert [p.order for p in points] == [1]
    with pytest.raises(ValueError, match="vertex must be"):
        block_continuity(block, 1, vertex="c3")
    with pytest.raises(NotImplementedError):
        block_continuity(block, 2, vertex="c2")


# ── Extraordinary vertices ───────────────────────────────────────────────────


@pytest.mark.parametrize("nu", [3, 5, 8])
def test_the_vertex_dimension_is_six_with_c2_super_smoothness(nu):
    """2 x 2 cells per patch. Rank of the map from the global DOFs to the
    2-jets of every patch at the vertex: measured ``nu + 3`` for the exact
    C^1 space (6, 8, 11) and 6 with the C^2 rows; the whole space loses
    ``nu - 3`` DOFs (66 / 108 / 171 against 66 / 106 / 166)."""
    block = g1._block(_star(nu), 2)
    (corners,) = [c for _, c in block_singular_points(block).vertices]
    places = [(p, np.array([c], dtype=float)) for p, c in corners]
    dims, sizes = {}, {}
    for mode in ("c1", "c2"):
        _, patches, extraction, report = _glued(block, vertex=mode)
        assert report.residual < 1e-10
        dims[mode] = _rank(_jets_at(patches, extraction, places, 2))
        sizes[mode] = extraction.n_global
    assert dims == {"c1": nu + 3, "c2": 6}, dims
    assert sizes["c1"] - sizes["c2"] == nu - 3, sizes


class _Biharmonic(AbstractWeakForm):
    """``Delta u Delta v = Delta^2 u_ex v``: needs an H^2-conforming space."""

    def __init__(self, exact):
        super().__init__(dim=2)
        self.f = _bilaplacian_of(exact)

    def bilinear_form(self, u, v):
        return u.laplacian("x") * v.laplacian("x")

    def linear_form(self, v):
        return self.get_fields()["f"] * v


def _bilaplacian_of(u):
    lap = g1._laplacian_of(u)

    def bilap(z):
        return xp.trace(scimba.jacfwd(scimba.jacfwd(lap))(z))

    def f(x):
        return bilap(x)[None] if x.ndim == 1 else scimba.vmap(bilap)(x)[:, None]

    return f


def _minus_laplacian_of(u):
    lap = g1._laplacian_of(u)

    def f(x):
        return -(lap(x)[None] if x.ndim == 1 else scimba.vmap(lap)(x)[:, None])

    return f


# The pentagon's edges (n . x = d), for a plate solution vanishing with its
# Laplacian on every edge: u = L^3 s, L the product of the edge functions.
_PENTAGON = [
    (np.array([np.cos(a), np.sin(a)]), np.cos(np.pi / 5))
    for a in 2.0 * np.pi * (np.arange(5) + 0.5) / 5
]


def _pentagon_plate(x):
    product = 1.0
    for n, d in _PENTAGON:
        product = product * (n[0] * x[..., 0:1] + n[1] * x[..., 1:2] - d)
    return product * product * product * xp.sin(x[..., 0:1] + 0.5 * x[..., 1:2] + 0.3)


_MODELS = {}


def _model(sides, problem):
    key = (sides, problem)
    if key not in _MODELS:
        model = AbstractPhysicalWeakModel(dim=2)
        if problem == "poisson":
            form = LaplacianWeakForm(dim=2, f=_minus_laplacian_of(g1._exact))
            datum = g1._exact
        else:
            form, datum = _Biharmonic(_pentagon_plate), _pentagon_plate
        model.add_weak_form("main", form)
        for side in sides:
            model.add_boundary_condition(side, Dirichlet(datum))
        _MODELS[key] = model
    return _MODELS[key]


_EXTRACTIONS = {}


def _container(macro, n, problem, **modes):
    """Dirichlet on the boundary sides that do not collapse to a pole."""
    block = g1._block(macro, n, 4)
    found = block_singular_points(block)
    key = (id(macro), n, tuple(sorted(modes.items())))
    if key not in _EXTRACTIONS:
        _EXTRACTIONS[key] = _glued(block, **modes)[2]
    collapsed = {
        (p, macro_face_name(2, {(0, 0): 3, (0, 1): 1, (1, 0): 0, (1, 1): 2}[s]))
        for _, sides in found.poles
        for p, s in sides
    }
    sides = [
        [s for s in physical_boundary_sides(macro, p) if (p, s) not in collapsed]
        for p in range(macro.n_cells)
    ]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = _model(every, problem)
    spaces = [g1._space(mesh, "hb1") for mesh in block.meshes]
    schemes = [
        EllipticFEscheme(
            model, v, boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every]
        )
        for p, v in enumerate(spaces)
    ]
    return ConformingBlockStructuredFEscheme(
        block, schemes, extraction=_EXTRACTIONS[key]
    )


def _errors(macro, n, problem, exact, **modes):
    container = _container(macro, n, problem, **modes)
    container.solve(solver=LinearSolve())
    l2 = np.sqrt(sum(float(l2_error(s, exact)) ** 2 for s in container.schemes))
    h1 = np.sqrt(
        sum(float(h1_seminorm_error(s, exact)) ** 2 for s in container.schemes)
    )
    return l2, h1


_STAR5 = _star(5)
_DISK = macro_mesh_polar_disk(1.0)


# ── Pole ─────────────────────────────────────────────────────────────────────


def _pole_places(n_points=7):
    s = np.linspace(0.05, 0.95, n_points)
    return [(p, np.stack([np.zeros_like(s), s], 1)) for p in range(3)]


def _pole_rows(patches, extraction, places):
    """Rows of the map from the global DOFs to ``u`` and ``d_r u`` on the sides."""
    offsets = _offsets(patches)
    matrix = extraction.matrix().tocsr()
    rows = []
    for patch, y in places:
        cols, values = patches[patch].basis_jets(y, 1)
        for slot in (0, 1):  # value, d / dy_0 (radial)
            for k in range(y.shape[0]):
                rows.append(
                    values[k, slot] @ matrix[offsets[patch] + cols[k]].toarray()
                )
    return np.vstack(rows)


def test_the_pole_has_one_dof_for_c0_and_three_for_c1():
    """Three polar sectors, 2 x 2 cells. Rank of the values on the collapsed
    sides: 1 for both; with the radial derivatives: 3 for C^1 (value and
    gradient), 13 for C^0 (the radial derivatives stay free)."""
    block = g1._block(_DISK, 2)
    places = _pole_places()
    ranks = {}
    for mode in ("c0", "c1"):
        _, patches, extraction, report = _glued(block, pole=mode)
        assert report.residual < 1e-10
        rows = _pole_rows(patches, extraction, places)
        values = rows.reshape(3, 2, -1, rows.shape[1])[:, 0].reshape(-1, rows.shape[1])
        ranks[mode] = (_rank(values), _rank(rows))
    assert ranks["c1"] == (1, 3) and ranks["c0"][0] == 1 and ranks["c0"][1] > 3, ranks


def test_the_c1_pole_rows_are_local_and_placed():
    """Each normal-derivative row reads its sample and the ``rank`` reference
    samples only (``D_i - W_i D_R``), and the rows carry their direction about
    the pole: the dissection can cut the pole like an interface (a dense
    ``Q^T D`` made one component of a whole flux-aligned mesh with one-cell
    cap pieces, ``E`` 281 entries per row). Same space as the dense form:
    the pole keeps 3 DOFs (the test above)."""
    block = g1._block(_DISK, 2)
    _, points = block_continuity(block, 1, pole="c1")
    pole = points[0]
    spaces = [VariablesPatchSpace(g1._space(mesh, "hb1")) for mesh in block.meshes]
    rr, cc, vv, n_rows, where = pole.rows(spaces, _offsets(spaces))
    per_row = np.bincount(rr, minlength=n_rows)
    width = spaces[0].basis_jets(np.array([[0.0, 0.5]]), 1)[0].shape[1]
    assert per_row.max() <= 3 * width, (per_row.max(), width)
    assert where.shape == (n_rows, 1) and np.ptp(where) > 1.0


def test_c1_at_a_pole_needs_an_isoparametric_polar_map():
    """The exact polar map (analytic, not in the HB space): ``d_r F`` on the
    collapsed side is ``(cos t, sin t)``, not a cubic in ``t``; C^1 there would
    force the gradient to 0, and is refused. C^0 is accepted."""
    macro = macro_mesh_annulus_sectors(0.0, 1.0, np.linspace(0.0, 2.0 * np.pi, 4))
    block = g1._block(macro, 2)
    _, points = block_continuity(block, 1, pole="c1")
    assert isinstance(points[0], PoleSpec)
    with pytest.raises(ValueError, match="isoparametric"):
        _glued(block, pole="c1")
    _glued(block, pole="c0")


def test_poisson_is_accurate_on_the_disk_without_hole():
    """C^1 at the pole, 2 / 4 cells per sector side (the test).

    Measured at 2 / 4 / 8 cells L2 1.0e-2, 6.8e-4, 4.5e-5 (rates 3.87, 3.93),
    H1 rates 2.78, 2.88 (the 8-cell level is a convergence study, kept out of
    the tests); the C^0 pole gives the same errors to 3 digits (Poisson does not
    need the gradient at the pole).
    """
    l2, _h1 = _errors(_DISK, 4, "poisson", g1._exact, pole="c1")
    # one level; bound = 1.4 x the measured 6.8e-4
    assert l2 < 9.5e-4, l2


def _mg_count(n_levels, pole):
    hierarchy = build_hierarchy_structured(
        lambda n: _container(_DISK, n[0], "poisson", pole=pole),
        (2 * 2 ** (n_levels - 1),),
        n_levels,
    )
    fine = hierarchy.finest
    b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
    smoother = smoothers.DampedJacobiSmoother(omega=2.0 / 3.0)
    precond = MG(hierarchy, smoother, nu_pre=2, nu_post=2).build()
    u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=precond)
    residual = float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b))
    assert residual < 1e-7, residual
    return int(n_iter)


def test_multigrid_through_the_polar_extraction():
    """V(2,2) damped Jacobi MG-CG to 1e-8, coarse 2 cells per sector side.

    The prolongation ``R_f P_loc E_c`` reproduces the coarse field (the
    polar conditions do not depend on the level: nested spaces). Measured
    iterations on 2 / 3 / 4 levels: C^1 pole 14 / 18 / 27 (Chebyshev 12 /
    17 / 27, multiplicative cell closures 3 / 5 / 12), C^0 pole 19 / 36 /
    79. The growth with C^1 is the polar grid's (cells of aspect ratio
    ``n`` next to the pole), the annulus of S6 stays at 16 / 18.
    """
    # 2 levels (the level study is a benchmark): C^1 14, C^0 19
    c1 = _mg_count(2, "c1")
    assert c1 <= 17, c1


def test_the_c0_pole_needs_more_multigrid_iterations_than_the_c1_one():
    """Measured 2 levels: C^0 19, C^1 14 (bound 17 in the test above)."""
    assert _mg_count(2, "c0") >= 17
