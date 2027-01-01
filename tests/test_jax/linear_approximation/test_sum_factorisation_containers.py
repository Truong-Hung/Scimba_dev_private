"""Sum-factorised patches inside a conforming (C0) block container.

Each patch of a ``ConformingBlockStructuredFEscheme`` takes its own
factorised operator (a stable plan: unit-cell tables and the geometry at the
points, so equal discretisations share one plan and stack in one group), and
the container glues them through its extraction operator (a permutation).
The oracle is the same container whose patches use ``assembly="general"``:
residual, product and the stored blocks' element matrices to rounding, on
the two-patch square (boxes) and on the five curved patches of the O-grid
disk; then the solution and a multigrid count.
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
from scimba_jax.linear_approximation.basis.continuity import (
    VariablesPatchSpace,
    block_interfaces,
    continuity_extraction,
)
from scimba_jax.linear_approximation.basis.dof_map import BSplineDofMap
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.sum_factorisation import (
    SumFactorisedOperator,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import (
    MacroMesh,
    macro_mesh_annulus_sectors,
    macro_mesh_ogrid_disk,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp
ORDER = 2
QUAD = UnitSquareTensorized(dim=2, order=ORDER + 1)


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


def _model(sides):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main",
        EllipticWeakForm(
            dim=2,
            A=lambda x: (1.0 + 0.5 * x[0] * x[0]) * xp.eye(2),
            b=lambda x: xp.stack([1.0 + x[1], -0.5 + 0.0 * x[0]]),
            c=lambda x: 2.0 + x[0],
            f=lambda x: xp.array([2.0 + x[0]]),
        ),
    )
    for side in sides:
        model.add_boundary_condition(side, Dirichlet(lambda x: 0.1 + 0.0 * x[..., :1]))
    return model


_SQUARE_MODEL = _model(("south", "north"))


def _square(n):
    points = np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float)
    macro = MacroMesh.from_lagrange(points, np.array([[0, 3, 1, 4], [1, 4, 2, 5]]), 1)
    block = BlockStructuredMesh(macro, n, QUAD)
    return block, _SQUARE_MODEL, [None] * macro.n_cells


def _disk(n):
    """Five curved patches; one model, the interface sides released per patch."""
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=6, tol=-1.0)
    block = BlockStructuredMesh(macro, n, QUAD)
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    scales = [[1.0 if s in sides[p] else 0.0 for s in every] for p in range(len(sides))]
    return block, _model(every), scales


def _containers(block, model, scales):
    def make(assembly):
        schemes = [
            EllipticFEscheme(
                model,
                lagrange_space(mesh, ORDER, value_equal=True),
                boundary_scale=scale,
                assembly=assembly,
            )
            for mesh, scale in zip(block.meshes, scales)
        ]
        return ConformingBlockStructuredFEscheme(block, schemes)

    return make("auto"), make("general")


def _gap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


@pytest.mark.parametrize("geometry", ["square", "disk"])
def test_factorised_patches_are_the_general_container(geometry):
    fast, general = _containers(*(_square if geometry == "square" else _disk)(1))
    assert all(s._sumfact_plan is not None for s in fast.schemes)
    assert all(s._sumfact_plan.layout.mapped for s in fast.schemes)
    assert all(s._sumfact_plan is None for s in general.schemes)
    cls = type(fast)
    n = int(fast.n_dofs)
    dofs = 0.3 * scimba.random.normal(scimba.random.key(0), (n,))
    (_, groups), residual = cls._make_linearisation_blocks_fn()(fast, dofs)
    (flat, groups_g), residual_g = cls._make_linearisation_blocks_fn()(general, dofs)
    assert all(isinstance(g, SumFactorisedOperator) for g in groups)
    assert _gap(residual, residual_g) < 1e-12
    x = scimba.random.normal(scimba.random.key(1), (n,))
    product = cls._block_apply(fast, (flat, groups), x)
    product_g = cls._block_apply(general, (flat, groups_g), x)
    assert _gap(product, product_g) < 1e-12
    values, rows, cols = cls.coo_from_blocks(fast, (flat, groups))
    values_g, rows_g, cols_g = cls.coo_from_blocks(general, (flat, groups_g))
    assert np.array_equal(rows, rows_g) and np.array_equal(cols, cols_g)
    assert _gap(values, values_g) < 1e-12


def test_a_group_plan_keeps_the_entries_of_every_patch(monkeypatch):
    """One plan per group of patches: the union of every patch's zero pattern.

    The advection vanishes on the left patch only: probed alone, that
    patch's plan drops its entries (two plans, two groups); the group plan
    probes both patches and keeps them (one group), and the operator is the
    patch-by-patch one.
    """
    from scimba_jax.linear_approximation.galerkin.fem import fast_assembly as fa

    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main",
        EllipticWeakForm(
            dim=2,
            A=lambda x: (1.0 + 0.5 * x[0] * x[0]) * xp.eye(2),
            b=lambda x: (
                xp.where(x[0] > 0.5, 1.0, 0.0)
                * xp.stack([1.0 + x[1], 0.5 + 0.0 * x[0]])
            ),
            c=lambda x: 2.0 + x[0],
            f=lambda x: xp.array([2.0 + x[0]]),
        ),
    )
    for side in ("south", "north"):
        model.add_boundary_condition(side, Dirichlet(lambda x: 0.1 + 0.0 * x[..., :1]))
    block, _, scales = _square(1)

    def make():
        fa._SUMFACT_PLANS.clear()
        fa._SUMFACT_GROUP_PLANS.clear()
        schemes = [
            EllipticFEscheme(
                model,
                lagrange_space(mesh, ORDER, value_equal=True),
                boundary_scale=scale,
            )
            for mesh, scale in zip(block.meshes, scales)
        ]
        return ConformingBlockStructuredFEscheme(block, schemes)

    grouped = make()
    monkeypatch.setattr(fa, "GROUP_STABLE_PLANS", False)
    alone = make()
    left, right = (set(s._sumfact_plan.kept) for s in alone.schemes)
    assert left < right  # the advection's entries, probed on the right only
    assert len(alone.group_members) == 2
    plans = [s._sumfact_plan for s in grouped.schemes]
    assert plans[0] == plans[1] and set(plans[0].kept) == left | right
    assert len(grouped.group_members) == 1
    cls = type(grouped)
    n = int(grouped.n_dofs)
    dofs = 0.3 * scimba.random.normal(scimba.random.key(0), (n,))
    (flat, groups), residual = cls._make_linearisation_blocks_fn()(grouped, dofs)
    (_, groups_a), residual_a = cls._make_linearisation_blocks_fn()(alone, dofs)
    assert _gap(residual, residual_a) < 1e-12
    x = scimba.random.normal(scimba.random.key(1), (n,))
    product = cls._block_apply(grouped, (flat, groups), x)
    product_a = cls._block_apply(alone, (flat, groups_a), x)
    assert _gap(product, product_a) < 1e-12


def test_the_curved_container_solution_is_the_general_one():
    fast, general = _containers(*_disk(2))
    u = fast.solve_linear(tol=1e-13)
    u_g = general.solve_linear(tol=1e-13)
    assert _gap(u, u_g) < 1e-10


def test_the_multigrid_count_is_the_general_one():
    """Galerkin levels from factorised patch blocks: same MG-CG count."""
    from scimba_jax.linear_approximation.solvers import smoothers as sm
    from scimba_jax.linear_approximation.solvers.krylov import cg_lax
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
    from scimba_jax.linear_approximation.transfer import build_hierarchy_structured

    counts = []
    for which in (0, 1):

        def factory(cells, _w=which):
            return _containers(*_disk(int(cells[0])))[_w]

        hierarchy = build_hierarchy_structured(
            factory, (4,), 2, coarse_blocks="galerkin"
        )
        mg = MG(
            hierarchy, Schwarz(patches=sm.cell_closure_patches), nu_pre=1, nu_post=1
        )
        fine = hierarchy.finest
        b = np.random.default_rng(0).normal(size=fine.n_dofs)
        b[np.asarray(fine.constrained)] = 0.0
        _, n_iter, _ = cg_lax(fine.matvec, xp.asarray(b), tol=1e-8, precond=mg.build())
        counts.append(int(n_iter))
    assert counts[0] == counts[1], counts


# ── Order-2 forms on curved patches glued C^1 ─────────────────────────────


class _Biharmonic(AbstractWeakForm):
    """``Delta u Delta v = f v``: a form reading the Hessians."""

    def __init__(self):
        super().__init__(dim=2)
        self.f = lambda x: xp.array([1.0 + x[0] * x[1]])

    def bilinear_form(self, u, v):
        return u.laplacian("x") * v.laplacian("x")

    def linear_form(self, v):
        return self.get_fields()["f"] * v


_BIHARMONIC = {}


def _biharmonic_model(sides):
    if sides not in _BIHARMONIC:
        model = AbstractPhysicalWeakModel(dim=2)
        model.add_weak_form("main", _Biharmonic())
        for side in sides:
            model.add_boundary_condition(side, Dirichlet(lambda x: 0.0 * x[..., :1]))
        _BIHARMONIC[sides] = model
    return _BIHARMONIC[sides]


def _c1_space(mesh, kind):
    """Parametric bicubic HB, or cubic C^2 B-splines (a factorisable local basis)."""
    if kind == "hb1":
        return VariablesFE(
            basis=hermite_bezier_basis(mesh, 1, frame="parametric"),
            nb_variables=1,
            dof_map=HermiteBezierDofMap,
        )
    basis = AnalyticBasis(
        nb_basis=16,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=LocalBasis(local_bspline_basis, order=3, regularity=2, out_dim=1),
        local_basis_by_logical=LocalBasis(
            local_bspline_basis_by_logical, order=3, regularity=2, out_dim=1
        ),
        spline_regularity=2,
    )
    return VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)


def _c1_annulus(kind, expansion_order):
    """Four annulus sectors of different widths, glued C^1 (a weighted ``E``)."""
    macro = macro_mesh_annulus_sectors(
        1.0, 2.0, 2.0 * np.pi * np.array([0.0, 0.22, 0.5, 0.74, 1.0]) + 0.3
    )
    block = BlockStructuredMesh(
        macro,
        2,
        UnitSquareTensorized(dim=2, order=4),
        inverse_expansion_order=expansion_order,
    )
    spaces = [_c1_space(mesh, kind) for mesh in block.meshes]
    extraction, _ = continuity_extraction(
        [VariablesPatchSpace(v) for v in spaces], block_interfaces(block, 1)
    )
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = _biharmonic_model(every)

    def make(assembly):
        schemes = [
            EllipticFEscheme(
                model,
                v,
                boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
                assembly=assembly,
            )
            for p, v in enumerate(spaces)
        ]
        return ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)

    return make("auto"), make("general")


# one case per kind (the rest of the grid is the same path): B-splines at the
# exact curvature (with the direct solve), HB at the first order
