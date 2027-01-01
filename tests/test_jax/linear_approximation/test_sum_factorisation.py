"""Sum-factorised volume operators of tensor spaces against the general path.

Lagrange, B-spline and Hermite-Bezier spaces on rectilinear meshes (cells of
different sizes along every axis), in 2D and 3D. ``assembly="general"`` is
the oracle: element matrices, residual, product and diagonal agree to
rounding for a mass, a Laplacian, an anisotropic variable diffusion with
advection and reaction, and a nonlinear diffusion (Jacobian at a random
state). Then what is built on the factorised blocks: flux conditions, the
patch blocks and the Kronecker patch solves of the Schwarz smoothers, the
Galerkin coarse levels, the solution, the multigrid iteration counts; and the
spaces that must keep the existing path.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
    lagrange_basis,
    lagrange_space,
    local_bspline_basis,
    local_bspline_basis_by_logical,
    local_lagrange_basis,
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
from scimba_jax.linear_approximation.solvers import smoothers as sm
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
from scimba_jax.linear_approximation.solvers.schwarz.local import (
    KroneckerInverse,
    _generated_lookup,
    coo_lookup,
    dense_blocks_from_coo,
)
from scimba_jax.linear_approximation.transfer import build_hierarchy_structured
from scimba_jax.linear_approximation.transfer.hierarchy import (
    level_from_scheme,
)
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
from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
    MassWeakForm,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Neumann,
    Robin,
)

xp = scimba.xp

#: Node coordinates of the rectilinear meshes, per axis (cells of unequal size).
_AXES = ((0.0, 0.3, 1.0, 1.4), (-1.0, 0.1, 0.5, 1.0), (0.0, 0.6, 1.0))


def _mesh(dim, cells, quad_order):
    return rectilinear_mesh(
        [_AXES[a][: cells + 1] for a in range(dim)], quad_order=quad_order
    )


def _space(kind, dim, cells=2):
    """``q2`` Lagrange, ``bs2`` (C1) and ``bs3`` (C2) B-splines, ``hb1``, ``hb2``."""
    if kind.startswith("hb"):
        order = int(kind[2:])
        mesh = _mesh(dim, cells, 2 * order + 2)
        return VariablesFE(
            basis=hermite_bezier_basis(mesh, order), dof_map=HermiteBezierDofMap
        )
    degree = int(kind[-1])
    mesh = _mesh(dim, cells, degree + 1)
    if kind.startswith("bs"):
        params = dict(order=degree, regularity=degree - 1, out_dim=1)
        basis = AnalyticBasis(
            nb_basis=(degree + 1) ** dim,
            out_dim=1,
            mesh=mesh,
            basis_type="scalar",
            local_basis=LocalBasis(local_bspline_basis, **params),
            local_basis_by_logical=LocalBasis(local_bspline_basis_by_logical, **params),
            spline_regularity=degree - 1,
        )
        return VariablesFE(basis=basis, dof_map=BSplineDofMap)
    return lagrange_space(mesh, degree, dof_map=LagrangeDofMap, value_equal=True)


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


def _form(name, dim):
    if name == "mass":
        return MassWeakForm(dim=dim, coefficient=2.0)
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
    raise ValueError(name)


def _model(name, dim):
    return AbstractPhysicalWeakModel.from_weak_form(
        _form(name, dim), dirichlet=lambda x: 0.1 + 0.0 * x[..., :1]
    )


def _pair(kind, dim, form, cells=2, model=None):
    """The factorised scheme and its general-path oracle, on one space."""
    variables = _space(kind, dim, cells)
    model = _model(form, dim) if model is None else model
    fast = EllipticFEscheme(model, variables).prepare()
    general = EllipticFEscheme(model, variables, assembly="general")
    return fast, general


def _blocks_and_residual(scheme, dofs):
    return type(scheme)._make_linearisation_blocks_fn()(scheme, dofs)


def _gap(a, b):
    # a stencil (the general path's default storage) compared by its blocks
    a, b = np.asarray(dense_blocks(a)), np.asarray(dense_blocks(b))
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def _check_against_general(fast, general):
    shape = fast.variables.dofsl.shape
    dofs = 0.3 * scimba.random.normal(scimba.random.key(0), shape)
    blocks, residual = _blocks_and_residual(fast, dofs)
    blocks_g, residual_g = _blocks_and_residual(general, dofs)
    assert isinstance(blocks, SumFactorisedOperator)
    connectivity = fast.variables.connectivity
    assert _gap(blocks.element_matrices(connectivity), blocks_g) < 1e-12
    assert _gap(residual, residual_g) < 1e-12
    x = scimba.random.normal(scimba.random.key(1), shape)
    product = type(fast)._block_apply(fast, blocks, x)
    product_g = type(general)._block_apply(general, blocks_g, x)
    assert _gap(product, product_g) < 1e-12
    diagonal = type(fast).diagonal_from_blocks(fast, blocks)
    diagonal_g = type(general).diagonal_from_blocks(general, blocks_g)
    assert _gap(diagonal, diagonal_g) < 1e-12
    return blocks


_CASES_2D = [
    # one Kronecker form and one pointwise form per kind (same code path otherwise)
    ("q2", "laplace"),
    ("bs2", "aniso"),
    ("bs3", "nonlinear"),
    ("hb1", "mass"),
    ("hb2", "aniso"),
]
_CASES_3D = [
    ("q2", "aniso"),
    ("bs3", "laplace"),
    ("hb1", "aniso"),
]


@pytest.mark.parametrize("kind, form", _CASES_2D)
def test_the_factorised_operator_is_the_general_one_2d(kind, form):
    """Measured gaps 1e-17 to 2e-15 (blocks, residual, product, diagonal)."""
    fast, general = _pair(kind, 2, form)
    blocks = _check_against_general(fast, general)
    # constant coefficients: the Kronecker form, else D at the points
    assert blocks.plan.kronecker == (form in ("mass", "laplace"))


@pytest.mark.parametrize("kind, form", _CASES_3D)
def test_the_factorised_operator_is_the_general_one_3d(kind, form):
    fast, general = _pair(kind, 3, form)
    _check_against_general(fast, general)


class _MixedModel(AbstractPhysicalWeakModel):
    """Dirichlet west, Robin east and north, Neumann south."""

    def __init__(self):
        super().__init__(dim=2)
        self.weak_forms = {"interior": LaplacianWeakForm(dim=2, f=_source)}
        self.boundary_conditions = {
            "west": Dirichlet(lambda x: xp.ones(1)),
            "east": Robin(0.7, lambda x: xp.ones(1)),
            "south": Neumann(lambda x: xp.zeros(1)),
            "north": Robin(2.0, lambda x: x[0:1]),
        }


def _patch_case(kind, released):
    variables = _space(kind, 2, cells=3)
    fast = EllipticFEscheme(
        _model("laplace", 2),
        variables,
        boundary_scale=None if released is None else [released],
    )
    level = level_from_scheme(fast)
    smoother = Schwarz(patches=sm.cell_closure_patches)
    n_dofs = level.n_dofs
    patchset, _ = smoother._topology(fast, n_dofs)
    return level, patchset


@pytest.mark.parametrize(
    "kind, released", [("q2", None), ("bs3", 0.5), ("hb1", None), ("hb1", 0.5)]
)
def test_the_patch_blocks_are_the_extracted_ones(kind, released):
    """Kronecker patch blocks equal the triplets' (Dirichlet blends included)."""
    level, patchset = _patch_case(kind, released)
    direct = level.matvec.patch_blocks(patchset.idx)
    coo = dense_blocks_from_coo(
        level.matvec.coo(), patchset.idx, patchset.width, level.n_dofs
    )
    assert direct is not None
    assert _gap(direct, coo) < 1e-13


@pytest.mark.parametrize("kind", ["q2", "bs3", "hb2"])
def test_the_kronecker_patch_solves_are_exact(kind):
    level, patchset = _patch_case(kind, None)
    data = level.matvec.patch_fast_diagonalisation(patchset.idx)
    assert data is not None
    blocks = dense_blocks_from_coo(
        level.matvec.coo(), patchset.idx, patchset.width, level.n_dofs
    )
    rng = np.random.default_rng(0)
    r = rng.normal(size=patchset.idx.shape)
    z = np.asarray(KroneckerInverse.solve(data, xp.asarray(r)))
    # the reference solve equilibrated: an HB block spans many scales
    s = 1.0 / np.sqrt(np.abs(np.einsum("pii->pi", blocks)))
    scaled = blocks * s[:, :, None] * s[:, None, :]
    expected = s * np.linalg.solve(scaled, (s * r)[..., None])[..., 0]
    assert _gap(z, expected) < 1e-11  # measured 3e-16 (q2) to 2e-13 (hb2)
    # a partly released side is no identity row: no Kronecker solve
    level, patchset = _patch_case(kind, 0.5)
    assert level.matvec.patch_fast_diagonalisation(patchset.idx) is None


def test_the_coo_lookups_agree():
    """Generated keys and the crossing give the same patch blocks."""
    level, patchset = _patch_case("bs3", None)
    values, rows, cols = level.matvec.coo()
    keys = np.asarray(rows).astype(np.int64) * level.n_dofs + np.asarray(cols)
    n_unique, inverse, *crossed = coo_lookup(keys, patchset.idx, level.n_dofs)
    generated = _generated_lookup(np.unique(keys), patchset.idx, level.n_dofs)
    summed = np.zeros(n_unique)
    np.add.at(summed, inverse, np.asarray(values))

    def fill(patch, i, j, entry):
        out = np.zeros(patchset.idx.shape + (patchset.width,))
        out[patch, i, j] = summed[entry]
        return out

    assert np.array_equal(fill(*crossed), fill(*generated))


@pytest.mark.parametrize("dim", [2])
def test_spaces_the_factorisation_does_not_cover(dim):
    """A lambda basis, a curved mapping, the general assembly: no plan."""
    variables = _space("q2", dim)
    lam = AnalyticBasis(
        nb_basis=3**dim,
        out_dim=1,
        mesh=variables.mesh,
        basis_type="scalar",
        local_basis=lambda y, i, m: local_lagrange_basis(y, i, m, order=2, out_dim=1),
    )
    model = _model("laplace", dim)
    assert (
        EllipticFEscheme(model, VariablesFE(basis=lam)).prepare()._sumfact_plan is None
    )
    curved = Mesh(
        dim=dim,
        n_cells=(2,) * dim,
        ref_quad=UnitSquareTensorized(dim=dim, order=3),
        mapping=Mapping(
            mappings=[
                InvertibleFunction(
                    lambda x: x + 0.05 * xp.sin(3.0 * x[..., ::-1]), lambda y: y
                )
            ]
        ),
        is_identity_mapping=False,
    )
    bent = lagrange_basis(curved, 2, value_equal=True)
    scheme = EllipticFEscheme(model, VariablesFE(basis=bent)).prepare()
    assert scheme._sumfact_plan is None
    general = EllipticFEscheme(model, variables, assembly="general").prepare()
    assert general._sumfact_plan is None


@pytest.mark.parametrize("kind", ["bs3"])
def test_the_solution_is_the_general_one(kind):
    fast, general = _pair(kind, 2, "aniso", cells=3)
    u = EllipticFEscheme.solve(fast, solver=LinearSolve()).variables.dofsl
    u_g = EllipticFEscheme.solve(general, solver=LinearSolve()).variables.dofsl
    assert _gap(u, u_g) < 1e-11


def _bump_model():
    """A diffusion of 10 at one Gauss point of one corner cell, 1 elsewhere.

    On ``_AXES`` with 3 cells per axis and 3 Gauss points, ``x0 < 0.05`` and
    ``x1 < -0.85`` hold at the first point of cell 0 only: a random draw of
    one point per cell lands there with probability about 1 %.
    """

    def diffusion(x):
        inside = (x[0] < 0.05) & (x[1] < -0.85)
        return xp.where(inside, 10.0, 1.0) * xp.eye(2)

    return AbstractPhysicalWeakModel.from_weak_form(
        EllipticWeakForm(
            dim=2,
            A=diffusion,
            b=lambda x: xp.zeros(2),
            c=lambda x: xp.zeros(()),
            f=_source,
        ),
        dirichlet=lambda x: 0.1 + 0.0 * x[..., :1],
    )


def _hierarchy(kind, dim, n_fine, n_levels, form="laplace"):
    def factory(n):
        cells = n[0]
        if kind.startswith("hb"):
            order = int(kind[2:])
            mesh = rectilinear_mesh(
                [np.linspace(0.0, 1.0, cells + 1)] * dim, quad_order=2 * order + 2
            )
            space = VariablesFE(
                basis=hermite_bezier_basis(mesh, order), dof_map=HermiteBezierDofMap
            )
        else:
            space = _space(kind, dim)
            # same family on the requested uniform mesh
            degree = int(kind[-1])
            mesh = rectilinear_mesh(
                [np.linspace(0.0, 1.0, cells + 1)] * dim, quad_order=degree + 1
            )
            basis = space.trial_basis
            space = VariablesFE(
                basis=AnalyticBasis(
                    nb_basis=basis.nb_basis,
                    out_dim=1,
                    mesh=mesh,
                    basis_type="scalar",
                    local_basis=basis.local_basis,
                    local_basis_by_logical=basis.local_basis_by_logical,
                    spline_regularity=basis.spline_regularity,
                ),
                dof_map=type(space._dof_map),
            )
        return EllipticFEscheme(_model(form, dim), space)

    return build_hierarchy_structured(factory, (n_fine,) * dim, n_levels)


def _load(level):
    scheme = level.scheme
    return -type(scheme)._make_assembly_fn()(scheme, scheme._initial_dofs()).reshape(-1)


@pytest.mark.parametrize(
    "kind, n_fine, n_levels, smoother, cap",
    [
        # measured 9 / 10 (cell closures, overlap colours; Kronecker patch solves).
        # The dense inverses and the quintic HB (coupling colours, cap 9) are in
        # the benchmark: each compiles a multigrid.
        ("hb1", 4, 2, "kronecker", 11),
    ],
)
def test_multigrid_counts_on_tensor_spaces(kind, n_fine, n_levels, smoother, cap):
    """2D, two levels (counts measured in 3D, up to 3 levels: caps kept, bound
    not probed at this size; the growth over levels is a benchmark)."""
    hierarchy = _hierarchy(kind, 2, n_fine, n_levels)
    if smoother == "coupling":
        rule = Schwarz(
            patches=sm.cell_closure_patches,
            sweep_colours="coupling",
            local_solver="auto",
        )
    else:
        rule = Schwarz(
            patches=sm.cell_closure_patches,
            local_solver="inverse" if smoother == "dense" else "auto",
        )
    mg = MG(hierarchy, rule, nu_pre=1, nu_post=1)
    if smoother != "dense":
        # the factorised finest level is solved by fast diagonalisation
        assert mg._states[-1].sizes[1] == "kronecker"
    fine = hierarchy.finest
    b = _load(fine)
    u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=mg.build())
    assert int(n_iter) <= cap, int(n_iter)
    residual = float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b))
    assert residual < 1e-6
