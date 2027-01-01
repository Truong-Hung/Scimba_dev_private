"""C^1 and C^2 spaces across curved G^1 interfaces, by the generic builder (S4).

Plan ``notes/gk_multipatch_plan.md``, step S4. Geometries: two cubic B-spline
patches made G^1 by ``glue_g1`` (one constant ratio, Tokamesh eq. 32), and an
annulus in four sectors of different widths (the change of parameter across
each interface is affine, not the identity: the extraction is weighted).
Spaces: parametric bicubic and quintic Hermite-Bezier, cubic C^2 B-splines
(pull-backs on each patch). Checked: the vertex-then-edge clusters give the
space one dense solve gives; the gradient (Hessian for C^2) of a random
glued function is continuous across every interface, read through the
schemes' own basis evaluation; Poisson converges at order 4 (L2) and 3
(H1); a biharmonic (``Delta u Delta v``, H^2 conformity) converges, the C^0
space does not; a kinked interface (gluing data not analysis-suitable) is
refused, and kept as the exact (locked) subspace on request. Gluing data
beyond S4: the second-order data of a C^2 interface, and the faces of
hexahedral patches (trivial accepted, anything else refused).
"""

import functools

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    local_bspline_basis,
    local_bspline_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.continuity import (
    FieldPatchSpace,
    InterfaceSpec,
    VariablesPatchSpace,
    _match_points,
    _physical_jets,
    block_interfaces,
    continuity_constraints,
    continuity_extraction,
    extraction_from_constraints,
    interface_gluing,
)
from scimba_jax.linear_approximation.basis.dof_map import BSplineDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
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
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.bspline_gluing import (
    conform,
    edge_interface,
    glue_g1,
    split_surface,
)
from scimba_jax.mapping.bsplines import BSplineSurface, open_knots
from scimba_jax.mapping.field_mapping import FieldPatchMapping, FieldSpace
from scimba_jax.mapping.macro_mesh import MacroMesh, macro_mesh_annulus_sectors
from scimba_jax.mapping.quad_mappings import FunctionQuadMapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp

# Four sectors of 79, 101, 86 and 94 degrees.
RING = 2.0 * np.pi * np.array([0.0, 0.22, 0.5, 0.74, 1.0]) + 0.3


# ── Spaces ─────────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=4)
def _bspline_functions(order, regularity):
    return (
        lambda y, i, m: local_bspline_basis(
            y, i, m, order=order, regularity=regularity, out_dim=1
        ),
        lambda y, i, m: local_bspline_basis_by_logical(
            y, i, m, order=order, regularity=regularity, out_dim=1
        ),
    )


def _space(mesh, kind):
    """``hb1`` / ``hb2``: parametric HB of order 1 / 2; ``bs``: cubic C^2 B-splines."""
    if kind.startswith("hb"):
        return VariablesFE(
            basis=hermite_bezier_basis(mesh, int(kind[2:]), frame="parametric"),
            nb_variables=1,
            dof_map=HermiteBezierDofMap,
        )
    physical, logical = _bspline_functions(3, 2)
    basis = AnalyticBasis(
        nb_basis=16,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=physical,
        local_basis_by_logical=logical,
        spline_regularity=2,
    )
    return VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)


def _block(macro, n, quad_order=6):
    # Order 2: the Hessians read on the patches' unit-cell points are exact.
    return BlockStructuredMesh(
        macro,
        n,
        UnitSquareTensorized(dim=2, order=quad_order),
        inverse_expansion_order=2,
    )


def _glued(block, kind, order=1, **kwargs):
    spaces = [_space(mesh, kind) for mesh in block.meshes]
    patches = [VariablesPatchSpace(v) for v in spaces]
    extraction, report = continuity_extraction(
        patches, block_interfaces(block, order), **kwargs
    )
    return spaces, patches, extraction, report


# ── Physical jets through the schemes' basis evaluation ────────────────────


def _jets(variables, coefficients, y):
    """Physical gradient and Hessian of a patch field at logical points.

    Read as the schemes read the basis on a block patch
    (``at_unit_cell_point``: the unit-cell point and the local inverse
    expansion), independently of the builder's chain rule.
    """
    mesh, basis = variables.mesh, variables.trial_basis
    n = np.array(mesh.n_cells_static)
    midx = np.clip(np.floor(y * n).astype(np.int64), 0, n - 1)
    cells = np.ravel_multi_index(tuple(midx.T), tuple(int(k) for k in n))
    x = mesh.mapping.local_mapping(xp.asarray(y))
    connectivity = np.asarray(variables._connectivity_static.array)
    theta = np.asarray(coefficients)[connectivity[cells]]

    def one(cell, x_hat, point, th):
        def field(z):
            return th @ basis.at_unit_cell_point(cell, x_hat)(z)[:, 0]

        return scimba.jacfwd(field)(point), scimba.jacfwd(scimba.jacfwd(field))(point)

    gradient, hessian = scimba.jit(scimba.vmap(one))(
        xp.asarray(cells), xp.asarray(y * n - midx), x, xp.asarray(theta)
    )
    return np.asarray(x), np.asarray(gradient), np.asarray(hessian)


def _side(side, s):
    axis, is_max = side
    y = np.zeros((s.size, 2))
    y[:, 1 - axis] = s
    y[:, axis] = 1.0 if is_max else 0.0
    return y


def _jumps(block, spaces, patches, extraction, n_points=1000, seed=0):
    """Largest relative jumps of the gradient and the Hessian over the interfaces."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((extraction.n_global, 1))
    parts = [np.asarray(c)[:, 0] for c in extraction.apply(xp.asarray(g))]
    interfaces = block_interfaces(block, 0)
    s = rng.random(n_points // len(interfaces) + 1)
    grad, hess = 0.0, 0.0
    for spec in interfaces:
        x_a, g_a, h_a = _jets(
            spaces[spec.patch_a], parts[spec.patch_a], _side(spec.side_a, s)
        )
        y_b = _match_points(patches[spec.patch_b], spec.side_b, x_a)
        x_b, g_b, h_b = _jets(spaces[spec.patch_b], parts[spec.patch_b], y_b)
        assert np.abs(x_a - x_b).max() < 1e-12
        grad = max(grad, np.abs(g_a - g_b).max() / np.abs(g_a).max())
        hess = max(hess, np.abs(h_a - h_b).max() / np.abs(h_a).max())
    return grad, hess


# ── Geometries ─────────────────────────────────────────────────────────────


def _two_patches(glued):
    """Two cubic spline patches of a curved strip, their common edge kinked.

    The control points next to the edge are moved on both sides (23 degrees
    between the cross derivatives), then ``glue_g1`` (if ``glued``) makes the
    cross derivatives proportional with one constant ratio.
    """
    knots = open_knots(4, 3)
    grid = np.stack(
        np.meshgrid(np.linspace(0.0, 2.0, 7), np.linspace(0.0, 1.0, 7), indexing="ij"),
        -1,
    )
    rng = np.random.default_rng(0)
    grid[1:-1, 1:-1] += 0.05 * rng.uniform(-1, 1, grid[1:-1, 1:-1].shape)
    grid[..., 1] += 0.15 * np.sin(0.5 * np.pi * grid[..., 0])
    left, right = split_surface(BSplineSurface(grid, knots, knots, 3), 0, 0.5)
    surfaces = {}
    for name, surface, row, seed in (("left", left, -2, 1), ("right", right, 1, 2)):
        points = np.array(surface.control_points)
        points[row, 1:-1] += 0.05 * np.random.default_rng(seed).uniform(
            -1, 1, points[row, 1:-1].shape
        )
        surfaces[name] = BSplineSurface(points, surface.knots_u, surface.knots_v, 3)
    interface = edge_interface(surfaces, "left", "u1", "right", "u0")
    surfaces = conform(surfaces, [interface])
    if glued:
        surfaces, _ = glue_g1(surfaces, [interface])
    maps = [
        FieldPatchMapping.from_bspline_surface(surfaces[k]) for k in ("left", "right")
    ]
    unit = xp.asarray([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    corners = [np.asarray(scimba.vmap(m.forward)(unit)) for m in maps]
    nodes = np.concatenate([corners[0], corners[1][2:]])
    cells = np.array([[0, 1, 2, 3], [2, 3, 4, 5]])
    return MacroMesh(nodes, cells, 1, maps, ["spline", "spline"])


def _warped(p, params):
    """A box ``params`` of the unit square, then a smooth warp."""
    x = params[0] + (params[1] - params[0]) * p[0]
    y = params[2] + (params[3] - params[2]) * p[1]
    return xp.stack([x + 0.1 * xp.sin(np.pi * y), y + 0.1 * xp.sin(np.pi * x)])


def _warped_grid(k):
    """``k x k`` patches of different sizes (breaks ``(i / k)^1.3``), warped."""
    breaks = np.linspace(0.0, 1.0, k + 1) ** 1.3
    corners = [(a, b) for a in breaks for b in breaks]
    nodes = np.array(
        [np.asarray(_warped(xp.zeros(2), xp.asarray([a, a, b, b]))) for a, b in corners]
    )
    cells, maps = [], []
    for i in range(k):
        for j in range(k):
            v = i * (k + 1) + j
            cells.append([v, v + 1, v + k + 1, v + k + 2])
            box = np.array([breaks[i], breaks[i + 1], breaks[j], breaks[j + 1]])
            maps.append(FunctionQuadMapping(_warped, box))
    return MacroMesh(nodes, np.array(cells), 1, maps, ["warped"] * len(maps))


# ── The builder ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["hb1", "bs"])
def test_vertex_then_edge_clusters_give_the_space_of_one_dense_solve(kind):
    """3 x 3 warped patches of different sizes: one component through the vertices.

    The nested dissection solves clusters of at most ``max_cluster`` DOFs;
    one dense solve of the whole component gives the same operator.
    Timings (4 / 16 / 64 / 256 patches) are in the plan, S4.
    """
    block = BlockStructuredMesh(
        _warped_grid(3), 2, UnitSquareTensorized(dim=2, order=4)
    )
    patches = [VariablesPatchSpace(_space(mesh, kind)) for mesh in block.meshes]
    constraints, layout = continuity_constraints(
        patches, block_interfaces(block, 1), return_layout=True
    )
    sizes = [p.n_dofs for p in patches]
    nested, report = extraction_from_constraints(constraints, sizes, layout=layout)
    dense, whole = extraction_from_constraints(constraints, sizes)
    assert whole.largest_cluster > 48 >= report.largest_cluster
    assert report.n_global == whole.n_global
    assert np.array_equal(nested.masters.array, dense.masters.array)
    # Measured 2e-15 (HB) and 4e-15 (B-splines).
    assert abs(nested.matrix() - dense.matrix()).max() < 1e-12
    assert not nested.is_permutation  # the patch sizes differ: weighted rows
    assert abs(constraints @ nested.matrix()).max() < 1e-12


# ── C^1 across G^1 interfaces ──────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["hb1"])
def test_the_annulus_in_four_sectors_carries_a_c1_space(kind):
    block = _block(macro_mesh_annulus_sectors(1.0, 2.0, RING), 2)
    spaces, patches, extraction, report = _glued(block, kind)
    assert {g.kind for g in report.gluing} == {"trivial"}
    assert not extraction.is_permutation  # sectors of different widths
    grad, _ = _jumps(block, spaces, patches, extraction)
    # Measured 3.4e-15 (HB) and 2.0e-15 (B-splines).
    assert grad < 1e-12, grad


@pytest.mark.parametrize("kind", ["hb1", "bs"])
def test_given_gluing_data_and_their_affine_start_give_the_same_space(kind):
    """``gluing_data`` (no second classification) and a wrong ``fit`` (fallback)."""
    import dataclasses

    block = _block(macro_mesh_annulus_sectors(1.0, 2.0, RING), 2)
    spaces, patches, extraction, report = _glued(block, kind)
    interfaces = block_interfaces(block, 1)
    assert all(g.fit is not None for g in report.gluing)
    reference = extraction.matrix().toarray()
    # The records of a classification, handed over: the same E.
    given = [interface_gluing(patches, spec, i) for i, spec in enumerate(interfaces)]
    again, report_again = continuity_extraction(patches, interfaces, gluing_data=given)
    assert [g.kind for g in report_again.gluing] == [g.kind for g in report.gluing]
    np.testing.assert_allclose(again.matrix().toarray(), reference, atol=1e-12)
    # A wrong change of parameter is caught by the images: Gauss-Newton then.
    wrong = [dataclasses.replace(g, fit=g.fit[::-1].copy()) for g in given]
    fallback, _ = continuity_extraction(patches, interfaces, gluing_data=wrong)
    np.testing.assert_allclose(fallback.matrix().toarray(), reference, atol=1e-10)
    # Records that were not classified for the interfaces are refused.
    with pytest.raises(ValueError, match="not classified"):
        continuity_extraction(
            patches,
            interfaces,
            gluing_data=[dataclasses.replace(g, kind="unchecked") for g in given],
        )
    with pytest.raises(ValueError, match="records"):
        continuity_extraction(patches, interfaces, gluing_data=given[:-1])


# ── Convergence ────────────────────────────────────────────────────────────


def _exact(x):
    r2 = x[..., 0:1] * x[..., 0:1] + x[..., 1:2] * x[..., 1:2]
    return (r2 - 1.0) * (4.0 - r2) * xp.sin(x[..., 0:1] + 0.5 * x[..., 1:2])


def _plate(x):
    """Zero with its gradient and Laplacian on both circles (simply supported)."""
    r2 = x[..., 0:1] * x[..., 0:1] + x[..., 1:2] * x[..., 1:2]
    a = (r2 - 1.0) * (4.0 - r2)
    return 0.01 * a * a * a * xp.sin(x[..., 0:1] + 0.5 * x[..., 1:2])


def _laplacian_of(u):
    def scalar(z):
        return u(z)[..., 0]

    def lap(z):
        return xp.trace(scimba.jacfwd(scimba.jacfwd(scalar))(z))

    return lap


def _minus_laplacian(x):
    lap = _laplacian_of(_exact)
    return -(lap(x)[None] if x.ndim == 1 else scimba.vmap(lap)(x)[:, None])


def _bilaplacian(x):
    lap = _laplacian_of(_plate)

    def bilap(z):
        return xp.trace(scimba.jacfwd(scimba.jacfwd(lap))(z))

    return bilap(x)[None] if x.ndim == 1 else scimba.vmap(bilap)(x)[:, None]


class _Biharmonic(AbstractWeakForm):
    """``Delta u Delta v = f v``: needs an H^2-conforming space."""

    def __init__(self):
        super().__init__(dim=2)
        self.f = _bilaplacian

    def bilinear_form(self, u, v):
        return u.laplacian("x") * v.laplacian("x")

    def linear_form(self, v):
        return self.get_fields()["f"] * v


def _zero(x):
    return 0.0 * x[..., 0:1]


_MODELS = {}


def _model(sides, problem):
    key = (sides, problem)
    if key not in _MODELS:
        model = AbstractPhysicalWeakModel(dim=2)
        if problem == "poisson":
            form, datum = LaplacianWeakForm(dim=2, f=_minus_laplacian), _exact
        else:
            form, datum = _Biharmonic(), _zero
        model.add_weak_form("main", form)
        for side in sides:
            model.add_boundary_condition(side, Dirichlet(datum))
        _MODELS[key] = model
    return _MODELS[key]


def _solve(kind, n, problem, order=1):
    """Dirichlet on both circles (``u = 0`` there for both problems)."""
    macro = macro_mesh_annulus_sectors(1.0, 2.0, RING)
    block = _block(macro, n, 4)
    spaces, _, extraction, _ = _glued(block, kind, order)
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = _model(every, problem)
    schemes = [
        EllipticFEscheme(
            model, v, boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every]
        )
        for p, v in enumerate(spaces)
    ]
    container = ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)
    container.solve(solver=LinearSolve())
    exact = _exact if problem == "poisson" else _plate
    l2 = np.sqrt(sum(float(l2_error(s, exact)) ** 2 for s in container.schemes))
    h1 = np.sqrt(
        sum(float(h1_seminorm_error(s, exact)) ** 2 for s in container.schemes)
    )
    return l2, h1


# ── C^2 ────────────────────────────────────────────────────────────────────


def test_quintic_hb_glued_c2_has_a_continuous_hessian():
    """Two sectors (40 and 69 degrees), quintic HB, glued C^2 then C^1 only."""
    block = _block(macro_mesh_annulus_sectors(1.0, 2.0, [0.2, 0.9, 2.1]), 2, 8)
    spaces, patches, extraction, report = _glued(block, "hb2", 2)
    assert [g.kind for g in report.gluing] == ["trivial"]
    grad, hess = _jumps(block, spaces, patches, extraction)
    # Measured 2.2e-15 and 5.0e-15.
    assert grad < 1e-12 and hess < 1e-11, (grad, hess)
    spaces, patches, extraction, _ = _glued(block, "hb2", 1)
    _, hess = _jumps(block, spaces, patches, extraction)
    assert hess > 1e-3  # measured 5e-2: C^1 only


# ── Gluing data: second order (C^2) and 3D faces ───────────────────────────


def _warp2(x, y):
    return xp.stack([x + 0.1 * xp.sin(np.pi * y), y + 0.1 * xp.sin(np.pi * x)])


def _warp3(x, y, z):
    return xp.stack(
        [
            x + 0.1 * xp.sin(np.pi * y),
            y + 0.1 * xp.sin(np.pi * z),
            z + 0.1 * xp.sin(np.pi * x),
        ]
    )


# Side b of two patches cut from one warp; its map changes the reference
# coordinates across the interface by: an affine-then-quadratic change of
# the normal variable alone (trivial at second order); a second-order term
# varying along the interface (nu); a tangential second-order term (kappa).
_SECOND_ORDER = {
    "trivial": lambda y: _warp2(0.5 + 0.5 * y[0] + 0.15 * y[0] * y[0], y[1]),
    "nu": lambda y: _warp2(0.5 + 0.5 * y[0] + 0.15 * y[0] * y[0] * (1 + y[1]), y[1]),
    "kappa": lambda y: _warp2(0.5 + 0.5 * y[0], y[1] + 0.3 * y[0] * y[0]),
}

_FACES = {
    "trivial": lambda y: _warp3(0.4 + 0.6 * y[0], y[1], y[2]),
    "ratio": lambda y: _warp3(
        0.4 + 0.6 * y[0] + 0.2 * y[0] * y[1] * (1 - y[1]), y[1], y[2]
    ),
    "shear": lambda y: _warp3(0.4 + 0.6 * y[0], y[1] + 0.1 * y[0], y[2]),
}


def _field_jumps(patches, spec, extraction, order, n_points=300, seed=0):
    """Largest relative jump of the physical jets of order 1..k on the interface."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((extraction.n_global, 1))
    parts = [np.asarray(c)[:, 0] for c in extraction.apply(xp.asarray(g))]
    dim = patches[0].dim
    y_a = np.ones((n_points, dim))
    y_a[:, 1:] = rng.random((n_points, dim - 1))
    x_a, _, _ = patches[0].map_jets(y_a)
    y_b = _match_points(patches[1], spec.side_b, x_a)
    jets = []
    for patch, part, y in zip(patches, parts, (y_a, y_b)):
        cols, values = patch.basis_jets(y, order)
        _, jac, hess = patch.map_jets(y)
        phys = _physical_jets(values, jac, hess, dim, order)
        jets.append(np.einsum("mrw,mw->mr", phys, part[cols]))
    rel = np.abs(jets[0] - jets[1]).max(axis=0) / np.abs(jets[0]).max(axis=0)
    return rel[1 : 1 + dim].max(), rel[1 + dim :].max(initial=0.0)


def test_c2_reads_the_second_order_gluing_data():
    """Two quintic HB patches (2 x 2 cells), first-order data trivial in all cases.

    Trivial at second order: accepted, Hessian jump 3.2e-15. ``nu`` varying
    along the interface or a tangential ``kappa``: refused (the
    first-order check alone accepted them); kept with ``gluing="exact"``,
    the exact C^2 subspace is 2 and 1 DOFs smaller (133 and 134 of 135).
    """
    space = FieldSpace.uniform("hermite_bezier", (2, 2), (2, 2))
    spec = InterfaceSpec(0, (0, True), 1, (0, False), 2)
    first = lambda y: _warp2(0.5 * y[0], y[1])  # noqa: E731
    sizes = {}
    for name, second in _SECOND_ORDER.items():
        patches = [FieldPatchSpace(space, first), FieldPatchSpace(space, second)]
        data = interface_gluing(patches, spec)
        assert data.ratio < 1e-12 and data.defect == 0.0  # first order trivial
        assert data.required == "analysis_suitable"
        if name == "trivial":
            assert (data.kind, data.second_order) == ("trivial", "trivial")
            extraction, _ = continuity_extraction(patches, [spec])
            grad, hess = _field_jumps(patches, spec, extraction, 2)
            assert grad < 1e-12 and hess < 1e-11, (grad, hess)
            sizes[name] = extraction.n_global
            continue
        assert (data.kind, data.second_order) == ("general", "general")
        assert data.curvature > 1e-2
        with pytest.raises(ValueError, match="second order 'general'"):
            continuity_extraction(patches, [spec])
        extraction, report = continuity_extraction(patches, [spec], gluing="exact")
        assert report.flagged == [0] and report.residual < 1e-11
        sizes[name] = extraction.n_global
    assert sizes["trivial"] > sizes["nu"] and sizes["trivial"] > sizes["kappa"], sizes


@pytest.mark.parametrize("kind", ["bspline", "hermite_bezier"])
def test_3d_faces_trivial_gluing_is_accepted(kind):
    """Two hexahedral patches cut from one warp, widths 0.4 and 0.6.

    Cubic C^2 B-splines and HB order 1, 2 cells per direction. Measured
    gradient jumps 5.8e-14 (B-splines) and 1.3e-13 (HB), 200 and 360 DOFs.
    """
    degree = 3 if kind == "bspline" else 1
    space = FieldSpace.uniform(kind, (degree,) * 3, (2, 2, 2))
    spec = InterfaceSpec(0, (0, True), 1, (0, False), 1)
    first = lambda y: _warp3(0.4 * y[0], y[1], y[2])  # noqa: E731
    patches = [FieldPatchSpace(space, first), FieldPatchSpace(space, _FACES["trivial"])]
    extraction, report = continuity_extraction(patches, [spec])
    assert [g.kind for g in report.gluing] == ["trivial"]
    grad, _ = _field_jumps(patches, spec, extraction, 1)
    assert grad < 1e-12, grad


def test_3d_faces_beyond_trivial_are_refused():
    """A ratio varying over the face, or a shear: no class is established in 3D.

    Both refused by default, also for bicubic HB (whose 2D rule would accept
    a constant shear as analysis-suitable). ``gluing="exact"`` keeps the
    exact C^1 subspace (B-splines: 185 and 195 DOFs against 200 when
    trivial).
    """
    spec = InterfaceSpec(0, (0, True), 1, (0, False), 1)
    first = lambda y: _warp3(0.4 * y[0], y[1], y[2])  # noqa: E731
    for kind, degree in (("bspline", 3), ("hermite_bezier", 1)):
        space = FieldSpace.uniform(kind, (degree,) * 3, (2, 2, 2))
        for name in ("ratio", "shear"):
            patches = [
                FieldPatchSpace(space, first),
                FieldPatchSpace(space, _FACES[name]),
            ]
            data = interface_gluing(patches, spec)
            assert data.kind == "general", (kind, name, data)
            with pytest.raises(ValueError, match="without locking"):
                continuity_extraction(patches, [spec])
    patches = [FieldPatchSpace(space, first), FieldPatchSpace(space, _FACES["ratio"])]
    extraction, report = continuity_extraction(
        patches, [spec], gluing="exact", check="report"
    )
    assert report.flagged == [0] and report.residual < 1e-10
    grad, _ = _field_jumps(patches, spec, extraction, 1)
    assert grad < 1e-11, grad


def test_a_hair_of_mismatch_between_two_fits_is_the_same_curve():
    """Two independently fitted sides that differ by 5e-10 (the noise of a
    spline fit, 1e-10 times the domain) are the same curve to the gluing's
    own tolerance; 1e-6 is not. The acceptance used to be a fixed 1e-10 of the
    images' size, and MAST-U refine 3 (two sides 2.8e-10 apart, sampled where
    the coarser levels did not look) was refused."""
    space = FieldSpace.uniform("hermite_bezier", (2, 2), (2, 2))
    spec = InterfaceSpec(0, (0, True), 1, (0, False), 1)

    def patches(gap):
        return [
            FieldPatchSpace(space, lambda y: xp.stack([0.5 * y[0], y[1]])),
            FieldPatchSpace(space, lambda y: xp.stack([0.5 + 0.5 * y[0] + gap, y[1]])),
        ]

    y_a = np.stack([np.ones(9), np.linspace(0.05, 0.95, 9)], 1)
    for gap in (0.0, 5e-10):
        pair = patches(gap)
        x_a, _, _ = pair[0].map_jets(y_a)
        y_b = _match_points(pair[1], spec.side_b, x_a)
        assert np.abs(y_b[:, 1] - y_a[:, 1]).max() < 1e-8
        assert interface_gluing(pair, spec).kind == "trivial"
    pair = patches(1e-6)
    x_a, _, _ = pair[0].map_jets(y_a)
    with pytest.raises(ValueError, match="no preimage"):
        _match_points(pair[1], spec.side_b, x_a)
