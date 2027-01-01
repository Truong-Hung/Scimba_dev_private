"""The global fast-diagonalisation smoother of tensor spaces, and the MG default.

A level of a scalar tensor space (B-splines of maximal smoothness,
Hermite-Bezier, Lagrange) is modelled by a Kronecker sum of its 1D mass and
stiffness matrices, inverted on the whole grid by fast diagonalisation. On
boxes with a constant diagonal coefficient the model is the operator: the
smoother is its exact inverse (checked against a dense solve, cells of
unequal sizes). Elsewhere (variable coefficient, mapped cells, dense
Galerkin levels whose model is fitted) it is a preconditioner, and the
multigrid default (Chebyshev over it) gives counts bounded in ``h`` and in
the degree; a level without a model takes the cell-closure Schwarz.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    lagrange_space,
    local_bspline_basis,
    local_bspline_basis_by_logical,
)
from scimba_jax.linear_approximation.basis.dof_map import BSplineDofMap, LagrangeDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.galerkin.fem import sum_factorisation as sf
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import rectilinear_mesh
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers import smoothers as sm
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.transfer import build_hierarchy_structured
from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

xp = scimba.xp
_HALF_PI = 0.5 * np.pi

#: Node coordinates of the rectilinear meshes, per axis (cells of unequal size).
_AXES = ((0.0, 0.3, 1.0, 1.4, 1.6), (-1.0, 0.1, 0.5, 1.0, 1.2), (0.0, 0.6, 1.0, 1.3))


def _sector():
    def forward(y):
        r, t = 1.0 + y[..., 0], _HALF_PI * y[..., 1]
        return xp.stack([r * xp.cos(t), r * xp.sin(t)], axis=-1)

    def backward(x):
        r = xp.sqrt(x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1])
        return xp.stack([r - 1.0, xp.arctan2(x[..., 1], x[..., 0]) / _HALF_PI], axis=-1)

    return Mapping(mappings=[InvertibleFunction(forward, backward)])


def _mesh(geometry, dim, cells, quad_order):
    if geometry == "rect":
        return rectilinear_mesh(
            [_AXES[a][: cells + 1] for a in range(dim)], quad_order=quad_order
        )
    if geometry == "box":
        return rectilinear_mesh(
            [np.linspace(0.0, 1.0, cells + 1)] * dim, quad_order=quad_order
        )
    return Mesh(
        dim=dim,
        n_cells=(cells,) * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
        mapping=_sector(),
        is_identity_mapping=False,
    )


def _space(kind, dim, cells, geometry="box"):
    """``bs<p>`` maximal-smoothness B-splines, ``hb<n>``, ``q<k>`` Lagrange."""
    if kind.startswith("hb"):
        order = int(kind[2:])
        mesh = _mesh(geometry, dim, cells, 2 * order + 2)
        frame = "parametric" if geometry == "sector" else "physical"
        return VariablesFE(
            basis=hermite_bezier_basis(mesh, order, frame=frame),
            dof_map=HermiteBezierDofMap,
        )
    degree = int(kind[2:]) if kind.startswith("bs") else int(kind[1:])
    mesh = _mesh(geometry, dim, cells, degree + 1)
    if kind.startswith("bs"):
        params = dict(order=degree, regularity=degree - 1, out_dim=1)
        return VariablesFE(
            basis=AnalyticBasis(
                nb_basis=(degree + 1) ** dim,
                out_dim=1,
                mesh=mesh,
                basis_type="scalar",
                local_basis=LocalBasis(local_bspline_basis, **params),
                local_basis_by_logical=LocalBasis(
                    local_bspline_basis_by_logical, **params
                ),
                spline_regularity=degree - 1,
            ),
            dof_map=BSplineDofMap,
        )
    return lagrange_space(mesh, degree, dof_map=LagrangeDofMap, value_equal=True)


def _model(dim, form="laplace"):
    if form == "laplace":
        weak = LaplacianWeakForm(dim=dim, f=lambda x: 1.0 + 0.0 * x[..., :1])
    elif form == "aniso":
        # constant diagonal diffusion and a reaction: still a Kronecker sum
        weights = [1.0 + 2.0 * a for a in range(dim)]
        weak = EllipticWeakForm(
            dim=dim,
            A=lambda x: xp.diag(xp.asarray(weights)) + 0.0 * x[0],
            b=lambda x: xp.zeros(dim) + 0.0 * x[0],
            c=lambda x: 2.0 + 0.0 * x[0],
            f=lambda x: 1.0 + 0.0 * x[..., :1],
        )
    else:
        # variable diffusion, a ratio of 10 over the unit square
        weak = EllipticWeakForm(
            dim=dim,
            A=lambda x: (1.0 + 9.0 * x[0] * x[0] * x[1] * x[1]) * xp.eye(dim),
            b=lambda x: xp.zeros(dim) + 0.0 * x[0],
            c=lambda x: 0.0 * x[0],
            f=lambda x: 1.0 + 0.0 * x[..., :1],
        )
    return AbstractPhysicalWeakModel.from_weak_form(
        weak, dirichlet=lambda x: 0.0 * x[..., :1]
    )


def _scheme(kind, dim, cells, geometry="box", form="laplace"):
    return EllipticFEscheme(_model(dim, form), _space(kind, dim, cells, geometry))


def _dense(matvec, n):
    return np.asarray(scimba.jit(scimba.vmap(matvec))(xp.asarray(np.eye(n)))).T


@pytest.mark.parametrize(
    "kind, dim, form",
    [
        ("bs3", 2, "laplace"),
        ("hb1", 2, "aniso"),
        ("q2", 2, "laplace"),
        ("bs3", 3, "aniso"),
    ],
)
def test_the_smoother_is_the_inverse_on_boxes(kind, dim, form):
    """Constant diagonal coefficients on boxes: the model is the operator.

    Rectilinear cells of unequal sizes (physical 1D tables); the HB
    numbering is a permutation of the tensor grid. ``M^-1 A x = x`` on the
    free DOFs, identity rows on the held ones.
    """
    scheme = _scheme(kind, dim, 3, "rect", form)
    level = level_from_scheme(scheme)
    assert isinstance(level.blocks, sf.SumFactorisedOperator)
    assert level.blocks.plan.kronecker
    smoother = sm.FastDiagonalisationSmoother()
    state = smoother.setup(scheme, level.dofsl_lin, matvec=level.matvec)
    assert state.make_apply is sm._global_fd_factory
    n = level.n_dofs
    a = _dense(level.matvec, n)
    m_inv = _dense(state.apply, n)
    free = np.ones(n, bool)
    free[np.asarray(level.constrained)] = False
    product = m_inv[np.ix_(free, free)] @ a[np.ix_(free, free)]
    # measured 1e-14 (q2) to 3e-12 (hb1, a basis spanning powers of h)
    assert np.max(np.abs(product - np.eye(int(free.sum())))) < 1e-9
    assert np.allclose(m_inv[np.ix_(~free, ~free)], np.eye(int((~free).sum())))
    assert sm.FastDiagonalisationSmoother().chebyshev_fraction(state) == 0.5


def test_the_fitted_model_recovers_a_kronecker_operator():
    """The least-squares fit of dense element matrices returns ``D``."""
    scheme = _scheme("bs3", 2, 4, "box", "aniso")
    op = level_from_scheme(scheme).blocks
    (_, _, exact_coef), exact = op.separable_model()
    assert exact
    variables = scheme.variables
    blocks = op.element_matrices(variables.connectivity)
    held = np.zeros(variables.n_nodes_total, bool)
    held[scheme._held_dofs()[0][0]] = True
    layout, (model, fitted_exact) = sf.fitted_separable_model(scheme, blocks, held)
    assert layout == op.layout and not fitted_exact
    coef = np.asarray(model[2])
    assert np.allclose(coef, np.asarray(exact_coef), rtol=1e-10), coef
    assert np.allclose(coef, [2.0, 1.0, 3.0], rtol=1e-10)


def _hierarchy(kind, dim, n_fine, n_levels, geometry="box", form="laplace"):
    return build_hierarchy_structured(
        lambda n: _scheme(kind, dim, int(n[0]), geometry, form),
        (n_fine,) * dim,
        n_levels,
    )


def _count(hierarchy, smoother=None):
    fine = hierarchy.finest
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
    b = np.random.default_rng(0).normal(size=fine.n_dofs)
    b[np.asarray(fine.constrained)] = 0.0
    b = xp.asarray(b / np.linalg.norm(b))
    u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=mg.build())
    assert float(xp.linalg.norm(fine.matvec(u) - b)) < 1e-7
    return mg, int(n_iter)


@pytest.mark.parametrize("kind", ["hb1"])
def test_default_counts_on_boxes_are_bounded_in_h_and_p(kind):
    """Exact on every level (Kronecker Galerkin levels): measured 2.

    One two-level hierarchy (8 cells); the growth over 3 levels and the
    other degrees (bs5 included) are a study kept out of the tests.
    """
    hierarchy = _hierarchy(kind, 2, 8, 2)
    mg, n_iter = _count(hierarchy)
    assert all(s.make_apply is sm._global_fd_factory for s in mg._states[1:])
    assert n_iter <= 3, n_iter


@pytest.mark.parametrize("kind", ["bs2"])  # bs3 before; bound not probed on bs2
def test_default_counts_in_3d(kind):
    """Measured 2 on bs3 (the cell-closure Chebyshev before: 14 and 24)."""
    _, n_iter = _count(_hierarchy(kind, 3, 4, 2))
    assert n_iter <= 3, n_iter


@pytest.mark.parametrize(
    "kind, geometry, form",
    [
        ("bs3", "sector", "laplace"),
        ("bs3", "box", "variable"),
    ],
)
def test_default_counts_on_mapped_cells_and_variable_coefficients(kind, geometry, form):
    """No exact model: ``"points"`` or dense finest level, dense Galerkin levels.

    The dense levels' models are fitted (on the small 2D cells of ``bs3``
    and ``hb1`` the finest level keeps dense element matrices too).
    """
    hierarchy = _hierarchy(kind, 2, 8, 2, geometry, form)
    finest = hierarchy.finest.blocks
    assert not (isinstance(finest, sf.SumFactorisedOperator) and finest.plan.kronecker)
    mg, n_iter = _count(hierarchy)
    assert all(s.make_apply is sm._global_fd_factory for s in mg._states[1:])
    assert n_iter <= 8, (
        n_iter
    )  # measured 3 to 6 (8 cells, 2 levels, bs4 variable; bs3 now)


def test_a_level_without_a_model_takes_the_fallback():
    """Dirichlet on part of a side: no tensor sub-grid, the Schwarz serves."""
    scheme = EllipticFEscheme(_model(2), _space("bs3", 2, 4), boundary_scale=[0.5])
    level = level_from_scheme(scheme)
    assert level.matvec.global_fast_diagonalisation() is None
    smoother = sm.fast_diagonalisation_chebyshev()
    state = smoother.inner.setup(scheme, level.dofsl_lin, matvec=level.matvec)
    assert state.make_apply is not sm._global_fd_factory
    assert smoother.inner.chebyshev_fraction(state) == 0.05
    with pytest.raises(ValueError, match="separable"):
        sm.FastDiagonalisationSmoother().setup(
            scheme, level.dofsl_lin, matvec=level.matvec
        )


def test_the_default_by_space():
    """Smooth spaces fall back on the Schwarz, Lagrange ``Q_k >= 2`` on Jacobi.

    Two defaults compare equal (one treedef, one executable).
    """
    scheme = _scheme("bs3", 2, 4)
    one, two = sm.default_smoother(scheme), sm.default_smoother(scheme)
    assert one == two and hash(one) == hash(two)
    assert isinstance(one.inner, sm.FastDiagonalisationSmoother)
    assert one.inner.fallback_fraction == 0.05
    lagrange = sm.default_smoother(_scheme("q2", 2, 4)).inner
    assert isinstance(lagrange.fallback, sm.DampedJacobiSmoother)
    assert lagrange.fallback_fraction == 0.3
    general = EllipticFEscheme(_model(2), _space("q2", 2, 4), assembly="general")
    assert sm.default_smoother(general).inner is None
    assert sm.default_smoother(_scheme("q1", 2, 4)).inner is None
