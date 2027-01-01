"""Sum-factorised operators on mapped cells, vector fields and Hessian forms.

The extensions of ``test_sum_factorisation.py``, against the same oracle
(``assembly="general"``): element matrices, residual, product and diagonal
to rounding, then the solution and the multigrid counts.

- mapped cells: an annulus sector (exact inverse), a curved B-spline patch
  (``FieldPatchMapping``, Newton inverse), a 3D cylindrical shell sector, a
  rotated box (affine: the Kronecker form survives with the geometry folded);
- vector fields: linear elasticity, a vector Laplacian, a coupled nonlinear
  reaction-diffusion system, on boxes and mapped cells;
- second derivatives: a biharmonic form with a mass on C^1 Hermite-Bezier
  and C^2 B-spline spaces, constant (Kronecker) and variable coefficients,
  boxes and a mapped sector.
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
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.stencil import dense_blocks
from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
    SumFactorisedOperator,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import rectilinear_mesh
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.bsplines import BSplineSurface, open_knots
from scimba_jax.mapping.field_mapping import FieldPatchMapping
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.diagonal_reaction_diffusion_weak_form import (  # noqa: E501
    DiagonalReactionDiffusionWeakForm,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)

xp = scimba.xp
_HALF_PI = 0.5 * np.pi


@pytest.fixture(autouse=True)
def _every_cell_size(monkeypatch):
    """The ``"points"`` operator at every cell size (``POINTS_DENSE_RATIO``).

    By default the small cells of these tests (2D, Q2) keep the fast engine's
    element matrices, the faster there, and so does torch; the tests check
    the factorised path.
    """
    from scimba_jax.linear_approximation.galerkin.fem import fast_assembly
    from scimba_jax.linear_approximation.galerkin.fem import sum_factorisation as sf

    monkeypatch.setattr(sf, "POINTS_DENSE_RATIO", 0.0)
    monkeypatch.setattr(sf, "EXTENDED_ON_TORCH", True)
    fast_assembly._SUMFACT_PLANS.clear()
    yield
    fast_assembly._SUMFACT_PLANS.clear()


# -- geometries ---------------------------------------------------------------


def _sector_2d():
    def forward(y):
        r, t = 1.0 + y[..., 0], _HALF_PI * y[..., 1]
        return xp.stack([r * xp.cos(t), r * xp.sin(t)], axis=-1)

    def backward(x):
        r = xp.sqrt(x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1])
        return xp.stack([r - 1.0, xp.arctan2(x[..., 1], x[..., 0]) / _HALF_PI], axis=-1)

    return Mapping(mappings=[InvertibleFunction(forward, backward)])


def _shell_3d():
    """A cylindrical shell sector, the axis sheared along ``z``."""

    def forward(y):
        r, t = 1.0 + y[..., 0], _HALF_PI * y[..., 1]
        z = y[..., 2] + 0.2 * y[..., 0]
        return xp.stack([r * xp.cos(t), r * xp.sin(t), z], axis=-1)

    def backward(x):
        r = xp.sqrt(x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1])
        y0 = r - 1.0
        return xp.stack(
            [y0, xp.arctan2(x[..., 1], x[..., 0]) / _HALF_PI, x[..., 2] - 0.2 * y0],
            axis=-1,
        )

    return Mapping(mappings=[InvertibleFunction(forward, backward)])


def _rotated_2d():
    """A rotated, stretched box: affine, not axis-aligned."""
    c, s = np.cos(0.4), np.sin(0.4)
    matrix = np.array([[2.0 * c, -s], [2.0 * s, c]])
    # Python floats: a numpy array closed over is traced by torch.compile
    a, inv = matrix.tolist(), np.linalg.inv(matrix).tolist()

    def forward(y):
        return xp.stack(
            [
                a[0][0] * y[..., 0] + a[0][1] * y[..., 1],
                a[1][0] * y[..., 0] + a[1][1] * y[..., 1],
            ],
            axis=-1,
        )

    def backward(x):
        return xp.stack(
            [
                inv[0][0] * x[..., 0] + inv[0][1] * x[..., 1],
                inv[1][0] * x[..., 0] + inv[1][1] * x[..., 1],
            ],
            axis=-1,
        )

    return Mapping(mappings=[InvertibleFunction(forward, backward)])


def _spline_patch():
    """A cubic annulus quarter with an interior knot per direction (Newton inverse)."""
    knots = open_knots(2, 3)
    r = np.linspace(1.0, 2.0, 5)
    a = np.linspace(0.0, _HALF_PI, 5)
    rr, aa = np.meshgrid(r, a, indexing="ij")
    points = np.stack([rr * np.cos(aa), rr * np.sin(aa)], -1)
    surface = BSplineSurface(points, knots, knots, degrees=3)
    return FieldPatchMapping.from_bspline_surface(surface).as_mapping()


def _reflected_sector_2d():
    """The sector with its logical axes swapped: ``det J < 0`` everywhere."""

    def forward(y):
        r, t = 1.0 + y[..., 1], _HALF_PI * y[..., 0]
        return xp.stack([r * xp.cos(t), r * xp.sin(t)], axis=-1)

    def backward(x):
        r = xp.sqrt(x[..., 0] * x[..., 0] + x[..., 1] * x[..., 1])
        return xp.stack([xp.arctan2(x[..., 1], x[..., 0]) / _HALF_PI, r - 1.0], axis=-1)

    return Mapping(mappings=[InvertibleFunction(forward, backward)])


_GEOMETRIES = {
    "sector": (_sector_2d, 2),
    "reflected": (_reflected_sector_2d, 2),
    "shell": (_shell_3d, 3),
    "rotated": (_rotated_2d, 2),
    "spline": (_spline_patch, 2),
}


def _mesh(geometry, cells, quad_order):
    if geometry == "ubox2":
        return rectilinear_mesh(
            [np.linspace(0.0, 1.0, cells + 1)] * 2, quad_order=quad_order
        )
    if geometry == "box2" or geometry == "box3":
        dim = int(geometry[-1])
        axes = ((0.0, 0.3, 1.0, 1.4), (-1.0, 0.1, 0.5, 1.0), (0.0, 0.6, 1.0, 1.3))
        return rectilinear_mesh(
            [axes[a][: cells + 1] for a in range(dim)], quad_order=quad_order
        )
    make, dim = _GEOMETRIES[geometry]
    return Mesh(
        dim=dim,
        n_cells=(cells,) * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=quad_order),
        mapping=make(),
        is_identity_mapping=False,
    )


def _space(kind, geometry, cells=2, out_dim=1):
    """``q2`` Lagrange, ``bs2`` / ``bs3`` B-splines, ``hb1`` Hermite-Bezier.

    On a mapped geometry HB is the parametric frame (the physical one needs
    axis-aligned boxes).
    """
    if kind.startswith("hb"):
        order = int(kind[2:])
        mesh = _mesh(geometry, cells, 2 * order + 2)
        frame = "physical" if "box" in geometry else "parametric"
        return VariablesFE(
            basis=hermite_bezier_basis(mesh, order, out_dim=out_dim, frame=frame),
            dof_map=HermiteBezierDofMap,
            nb_variables=out_dim,
        )
    degree = int(kind[-1])
    mesh = _mesh(geometry, cells, degree + 1)
    dim = int(mesh.dim)
    kind_out = "scalar" if out_dim == 1 else "field"
    if kind.startswith("bs"):
        params = dict(order=degree, regularity=degree - 1, out_dim=out_dim)
        basis = AnalyticBasis(
            nb_basis=(degree + 1) ** dim,
            out_dim=out_dim,
            mesh=mesh,
            basis_type=kind_out,
            local_basis=LocalBasis(local_bspline_basis, **params),
            local_basis_by_logical=LocalBasis(local_bspline_basis_by_logical, **params),
            spline_regularity=degree - 1,
        )
        return VariablesFE(basis=basis, dof_map=BSplineDofMap, nb_variables=out_dim)
    return lagrange_space(
        mesh,
        degree,
        out_dim,
        basis_type=kind_out,
        dof_map=LagrangeDofMap,
        value_equal=True,
    )


# -- forms ----------------------------------------------------------------------


def _source(x):
    return xp.cos(2.0 * x[..., :1]) + x[..., -1:]


def _diffusion(dim):
    def coefficient(x):
        rows = []
        for i in range(dim):
            row = []
            for j in range(dim):
                if i == j:
                    row.append(1.0 + 0.5 * (i + 1) * x[0] * x[0] + 0.2 * x[1])
                else:
                    row.append(0.15 * x[0] + 0.1 * x[1])
            rows.append(xp.stack(row))
        return xp.stack(rows)

    return coefficient


class _VectorLaplacian(AbstractWeakForm):
    """``sum_k grad u_k . grad v_k + c u_k v_k``, one equation per component."""

    def __init__(self, dim, n):
        super().__init__(dim=dim)
        self.n = n

    def bilinear_form(self, u, v):
        return ParamVecFunction.cat(
            [
                u.component(k).gradient("x").dot(v.component(k).gradient("x"))
                + u.component(k) * v.component(k) * 0.5
                for k in range(self.n)
            ]
        )

    def linear_form(self, v):
        return ParamVecFunction.cat(
            [v.component(k) * (1.0 + 0.0 * k) for k in range(self.n)]
        )


class _Elasticity(AbstractWeakForm):
    """Linear elasticity, equation ``k`` = ``sigma(u) : grad(v e_k) - f_k v_k``.

    ``mu sum_j (d_j u_k + d_k u_j) d_j v + lam div(u) d_k v``, written by
    components: ``LinearElasticityWeakForm`` multiplies a ParamFunction by a
    tensor, which torch.compile does not trace (the general path fails the
    same way there; the form is the same).
    """

    def __init__(self, dim, mu=3.0, lam=5.0):
        super().__init__(dim=dim)
        self.mu, self.lam = mu, lam

    def bilinear_form(self, u, v):
        grads = [u.component(j).gradient("x") for j in range(self.dim)]
        div = grads[0].component(0)
        for j in range(1, self.dim):
            div = div + grads[j].component(j)
        out = []
        for k in range(self.dim):
            grad_v = v.component(k).gradient("x")
            term = div * grad_v.component(k) * self.lam
            for j in range(self.dim):
                strain = grads[k].component(j) + grads[j].component(k)
                term = term + strain * grad_v.component(j) * self.mu
            out.append(term)
        return ParamVecFunction.cat(out)

    def linear_form(self, v):
        return ParamVecFunction.cat(
            [v.component(k) * (1.0 + 0.5 * k) for k in range(self.dim)]
        )


class _CoupledReaction(DiagonalReactionDiffusionWeakForm):
    """Two species, a nonlinear coupled reaction."""

    def __init__(self, dim):
        super().__init__(dim=dim, D=(1.0, 0.3))

    def reaction(self, u, v):
        return [
            (u[0] * u[1] + u[1] * 0.5) * v[0],
            (u[0] - u[1] * u[1]) * v[1],
        ]


class _Biharmonic(AbstractWeakForm):
    """``kappa Delta u Delta v + u v = f v``; ``kappa`` constant or of ``x``."""

    def __init__(self, dim, variable=False):
        super().__init__(dim=dim)
        self.variable = variable
        self.kappa = lambda x: 1.0 + 0.5 * x[..., :1] * x[..., :1]
        self.f = _source

    def bilinear_form(self, u, v):
        lap = u.laplacian("x") * v.laplacian("x")
        if self.variable:
            lap = lap * self.get_fields()["kappa"]
        return lap + u * v

    def linear_form(self, v):
        return self.get_fields()["f"] * v


def _form(name, dim):
    if name == "laplace":
        return LaplacianWeakForm(dim=dim, f=_source)
    if name == "aniso":
        return EllipticWeakForm(
            dim=dim,
            A=_diffusion(dim),
            b=lambda x: xp.stack([1.0 + x[1]] + [-0.5 + 0.0 * x[0]] * (dim - 1)),
            c=lambda x: 2.0 + x[0],
            f=_source,
        )
    if name == "nonlinear":
        return NLEllipticWeakForm(
            dim=dim,
            A=lambda x, u: (1.0 + u[0] * u[0]) * xp.eye(dim),
            b=lambda x, u: xp.stack([u[0]] + [1.0 + 0.0 * u[0]] * (dim - 1)),
            c=lambda x, u: 1.0 + u[0] * u[0],
            f=_source,
        )
    if name == "elasticity":
        return _Elasticity(dim)
    if name == "vector_laplace":
        return _VectorLaplacian(dim, dim)
    if name == "reaction":
        return _CoupledReaction(dim)
    if name == "biharmonic":
        return _Biharmonic(dim)
    if name == "biharmonic_var":
        return _Biharmonic(dim, variable=True)
    raise ValueError(name)


_COMPONENTS = {"elasticity": None, "vector_laplace": None, "reaction": 2}


def _pair(kind, geometry, form, cells=2):
    dim = 3 if geometry in ("box3", "shell") else 2
    n = _COMPONENTS.get(form, 1)
    n = dim if n is None else n
    variables = _space(kind, geometry, cells, out_dim=n)
    model = AbstractPhysicalWeakModel.from_weak_form(
        _form(form, dim), dirichlet=lambda x: 0.1 + 0.0 * x[..., :1] * xp.ones(n)
    )
    fast = EllipticFEscheme(model, variables).prepare()
    general = EllipticFEscheme(model, variables, assembly="general")
    return fast, general


def _blocks_and_residual(scheme, dofs):
    return type(scheme)._make_linearisation_blocks_fn()(scheme, dofs)


def _gap(a, b):
    # a stencil (the general path's default storage) compared by its blocks
    a, b = np.asarray(dense_blocks(a)), np.asarray(dense_blocks(b))
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def _check_against_general(fast, general, tol=1e-12):
    shape = fast.variables.dofsl.shape
    dofs = 0.3 * scimba.random.normal(scimba.random.key(0), shape)
    blocks, residual = _blocks_and_residual(fast, dofs)
    blocks_g, residual_g = _blocks_and_residual(general, dofs)
    assert isinstance(blocks, SumFactorisedOperator)
    connectivity = fast.variables.connectivity
    assert _gap(blocks.element_matrices(connectivity), blocks_g) < tol
    assert _gap(residual, residual_g) < tol
    x = scimba.random.normal(scimba.random.key(1), shape)
    product = type(fast)._block_apply(fast, blocks, x)
    product_g = type(general)._block_apply(general, blocks_g, x)
    assert _gap(product, product_g) < tol
    diagonal = type(fast).diagonal_from_blocks(fast, blocks)
    diagonal_g = type(general).diagonal_from_blocks(general, blocks_g)
    assert _gap(diagonal, diagonal_g) < tol
    return blocks


# -- mapped cells ----------------------------------------------------------------

_MAPPED = [
    ("q2", "sector", "laplace"),
    ("q2", "sector", "aniso"),
    ("bs3", "sector", "laplace"),
    ("bs2", "sector", "nonlinear"),
    ("hb1", "sector", "laplace"),
    ("hb1", "sector", "aniso"),
    ("bs3", "spline", "laplace"),
    ("q2", "spline", "aniso"),
    ("hb1", "shell", "laplace"),
    ("bs3", "shell", "aniso"),
]


@pytest.mark.parametrize("form", ["laplace"])
def test_a_reflected_map_is_the_general_path(form):
    """``det J < 0``: the factorised path weights by ``|det J|`` as the mesh does.

    Regression: ``_geometry`` returned the signed determinant, so every
    volume term came out with the opposite sign of the general path.
    """
    fast, general = _pair("q2", "reflected", form)
    blocks = _check_against_general(fast, general)
    assert blocks.layout.mapped


@pytest.mark.parametrize("kind", ["hb1"])
def test_an_affine_map_keeps_the_kronecker_form(kind):
    """A rotated box: ``D`` folded with the (constant) geometry, Kronecker."""
    fast, general = _pair(kind, "rotated", "laplace")
    blocks = _check_against_general(fast, general)
    assert blocks.layout.mapped and blocks.plan.kronecker


@pytest.mark.parametrize("kind", ["bs3"])
def test_mapped_solution_is_the_general_one(kind):
    fast, general = _pair(kind, "sector", "aniso", cells=3)
    u = EllipticFEscheme.solve(fast, solver=LinearSolve()).variables.dofsl
    u_g = EllipticFEscheme.solve(general, solver=LinearSolve()).variables.dofsl
    assert _gap(u, u_g) < 1e-11


# -- vector fields ---------------------------------------------------------------

_VECTOR = [
    ("q2", "box2", "elasticity", True),
    ("bs2", "box2", "vector_laplace", True),
    ("q2", "box2", "reaction", False),
    ("hb1", "box2", "elasticity", True),
    ("q2", "sector", "elasticity", False),
    ("bs2", "box3", "elasticity", True),
    ("q2", "shell", "vector_laplace", False),
]


def test_vector_solution_is_the_general_one():
    fast, general = _pair("q2", "sector", "elasticity", cells=3)
    u = EllipticFEscheme.solve(fast, solver=LinearSolve()).variables.dofsl
    u_g = EllipticFEscheme.solve(general, solver=LinearSolve()).variables.dofsl
    assert _gap(u, u_g) < 1e-11


# -- second derivatives ----------------------------------------------------------

_HESSIAN = [
    ("hb1", "box2", "biharmonic", True),
    ("bs3", "box2", "biharmonic", True),
    ("hb1", "box2", "biharmonic_var", False),
    ("bs2", "box3", "biharmonic", True),
    ("hb1", "box3", "biharmonic_var", False),
    ("hb1", "sector", "biharmonic", False),
    ("bs3", "sector", "biharmonic_var", False),
]


# -- multigrid ----------------------------------------------------------------
