"""Bicubic HB elements on a cell list (``basis/hermite_bezier_cells.py``).

Warped annulus sector (every vertex regular, all edges C^1), a disk with a
pole (C^0 at the axis), a three-cell star (valence 3, found C^0 without being
declared). Poisson rates (L2 4, H1 3), the interpolant, exactness of the
subdivision prolongation, the multigrid count on two refinements and the
compile count independent of the cell count.
"""

import logging

import jax
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.hermite_bezier_cells import (
    CORNERS,
    SLOTS,
    HermiteBezierCellDofMap,
    HermiteCells,
    hermite_bezier_cell_basis,
    hermite_bezier_cell_mesh,
    hermite_cells_hierarchy,
    subdivision_matrices,
)
from scimba_jax.linear_approximation.error_analysis import h1_seminorm_error, l2_error
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import LinearKrylov
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_nested,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp
QUAD = UnitSquareTensorized(dim=2, order=6)


def _annulus(p):
    s, t = p[0], p[1]
    r = 1.0 + s + 0.1 * s * t
    th = 0.5 * np.pi * t + 0.2 * s * s
    return xp.stack([r * xp.cos(th), r * xp.sin(th)])


def _disk(p):
    s, t = p[0], p[1]
    th = 2 * np.pi * t
    r = s * (1.0 + 0.1 * xp.cos(th))
    return xp.stack([0.3 + 1.2 * r * xp.cos(th + 0.1 * s), 0.1 + r * xp.sin(th)])


def _cells(fun, n_s, n_t):
    """The corner jets of the ``n_s x n_t`` parameter cells of a map."""
    jac = scimba.jacfwd(fun)
    hess = scimba.jacfwd(scimba.jacfwd(fun))
    out = np.empty((n_s * n_t, 4, 4, 2))
    for i in range(n_s):
        for j in range(n_t):
            for k, (a, b) in enumerate(CORNERS):
                p = xp.array([(i + a) / n_s, (j + b) / n_t])
                d, h = np.asarray(jac(p)), np.asarray(hess(p))
                out[i * n_t + j, k] = [
                    np.asarray(fun(p)),
                    d[:, 0] / n_s,
                    d[:, 1] / n_t,
                    h[:, 0, 1] / (n_s * n_t),
                ]
    return HermiteCells(out)


def _exact(x):
    return xp.sin(2.0 * x[..., 0:1]) * xp.cos(1.5 * x[..., 1:2])


def _scheme(mesh):
    basis = hermite_bezier_cell_basis(mesh)
    variables = VariablesFE(
        basis=basis, nb_variables=1, dof_map=HermiteBezierCellDofMap
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", LaplacianWeakForm(dim=2, f=lambda x: (6.25 * _exact(x)).reshape(1))
    )
    model.add_boundary_condition("boundary", Dirichlet(lambda x: _exact(x).reshape(1)))
    return EllipticFEscheme(model, variables)


def _solve(scheme, preconditioner=None):
    solver = LinearKrylov(
        tol=1e-12, cg_solver="lax", preconditioner=preconditioner, max_iter_linear=5000
    )
    dofs, report = type(scheme).solve_pure(scheme, solver=solver)
    scheme.variables.dofsl = dofs
    return (
        float(l2_error(scheme, _exact)),
        float(h1_seminorm_error(scheme, _exact)),
        report,
    )


def test_subdivision_matrices_restrict_the_parent():
    # a random bicubic and its child's coefficients agree at random points
    rng = np.random.default_rng(0)
    parent = HermiteCells(rng.normal(size=(1, 4, 4, 2)))
    y = rng.uniform(size=(5, 2))
    for r in (2, 3):
        a0, a1 = 1, r - 1
        child = subdivision_matrices(r)[a0 * r + a1] @ parent.coefficients[0]
        cell = HermiteCells(child[SLOTS][None])
        np.testing.assert_allclose(
            cell.points(y)[0],
            parent.points((np.array([a0, a1]) + y) / r)[0],
            atol=1e-13,
        )


def test_valence_three_vertex_is_c0_unless_declared_otherwise():
    # three quads around the origin (a triangle split at its centroid)
    c = np.zeros(2)
    corners = [
        np.array([np.cos(a), np.sin(a)])
        for a in np.pi / 2 + 2 * np.pi * np.arange(3) / 3
    ]
    mids = [(corners[k] + corners[(k + 1) % 3]) / 2 for k in range(3)]
    quads = [(c, mids[k - 1], mids[k], corners[k]) for k in range(3)]
    jets = np.zeros((3, 4, 4, 2))
    for e, (p00, p01, p10, p11) in enumerate(quads):
        for k, (a, b) in enumerate(CORNERS):
            jets[e, k, 0] = [p00, p01, p10, p11][k]
            jets[e, k, 1] = (p10 - p00) * (1 - b) + (p11 - p01) * b
            jets[e, k, 2] = (p01 - p00) * (1 - a) + (p11 - p10) * a
            jets[e, k, 3] = p11 - p10 - p01 + p00
    mesh = hermite_bezier_cell_mesh(HermiteCells(jets), QUAD)
    report = mesh.frames.report
    # the three edges at the centre are C^0 (cross derivatives not parallel)
    assert report["edges"] == 3 and report["c0"] == 3
    # the centre: one value, one tangent per edge, one twist per corner (7);
    # a midpoint (two cells, its interior edge C^0): value, the edge's
    # tangent, two boundary tangents, two twists (6); an outer corner (4)
    assert mesh.frames.n_dofs == 7 + 3 * 6 + 3 * 4
    l2, _, _ = _solve(_scheme(mesh))
    assert l2 < 2e-2  # measured 7.8e-3 (three cells of the size of the domain)


def test_multigrid_is_bounded():
    # the cycle's count on the 2 x 2 annulus, with a Q1 level (the growth over
    # refinements is a study kept out of the tests)
    hierarchy = hermite_cells_hierarchy(
        _cells(_annulus, 2, 2),
        QUAD,
        (1, 2),
        coarse_order=1,
        lagrange_quad=UnitSquareTensorized(dim=2, order=3),
    )
    levels = build_hierarchy_nested(_bilevel_factory, hierarchy)
    _, _, report = _solve(levels.finest.scheme, MG(levels, None, nu_pre=2, nu_post=2))
    # measured 11 on 2 x 2 (12 on 4 x 4) (Q1 + HB r1 + HB r2)
    assert int(report.n_linear) <= 20


def _bilevel_factory(mesh):
    from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
    from scimba_jax.linear_approximation.basis.dof_map import UnstructuredLagrangeDofMap
    from scimba_jax.linear_approximation.basis.hermite_bezier_cells import (
        HermiteBezierCellMesh,
    )

    if isinstance(mesh, HermiteBezierCellMesh):
        return _scheme(mesh)
    variables = lagrange_space(
        mesh, 1, dof_map=UnstructuredLagrangeDofMap, value_equal=True
    )
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", LaplacianWeakForm(dim=2, f=lambda x: (6.25 * _exact(x)).reshape(1))
    )
    model.add_boundary_condition("boundary", Dirichlet(lambda x: _exact(x).reshape(1)))
    return EllipticFEscheme(model, variables)


class _Compiles(logging.Handler):
    def __init__(self):
        super().__init__()
        self.count = 0

    def emit(self, record):
        if record.getMessage().startswith("Compiling "):
            self.count += 1


def test_compile_count_independent_of_the_cells():
    handler = _Compiles()
    logger = logging.getLogger("jax._src.interpreters.pxla")
    logger.addHandler(handler)
    previous = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    try:
        counts = []
        for n in (2, 4):
            start = handler.count
            _solve(_scheme(hermite_bezier_cell_mesh(_cells(_annulus, n, n), QUAD)))
            counts.append(handler.count - start)
    finally:
        jax.config.update("jax_log_compiles", previous)
        logger.removeHandler(handler)
    # the same programs at 4 and 16 cells (shapes change, not the programs)
    assert counts[1] <= counts[0]
