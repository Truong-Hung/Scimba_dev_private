"""One family of cells (meshes/cell_family.py): one kernel for every patch shape.

Two spline patches of a curved strip with different cell counts (two patch
shapes), cubic B-splines or parametric bicubic HB: the family path
(``cell_batching="auto"``) and the per-group path (``"group"``) give the same
errors, the same container residual and product, and the same continuity
extraction, to rounding.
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
from scimba_jax.linear_approximation.galerkin.fem import fast_assembly
from scimba_jax.linear_approximation.galerkin.fem.conforming_block_fe_scheme import (
    ConformingBlockStructuredFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes import cell_family as cf
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
    physical_boundary_sides,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.bspline_gluing import split_surface
from scimba_jax.mapping.bsplines import BSplineSurface, open_knots
from scimba_jax.mapping.field_mapping import FieldPatchMapping
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp


def _strip():
    """Two cubic spline patches of a curved strip (C^2 across their edge)."""
    knots = open_knots(4, 3)
    grid = np.stack(
        np.meshgrid(np.linspace(0.0, 2.0, 7), np.linspace(0.0, 1.0, 7), indexing="ij"),
        -1,
    )
    grid[1:-1, 1:-1] += 0.05 * np.random.default_rng(0).uniform(-1, 1, (5, 5, 2))
    grid[..., 1] += 0.15 * np.sin(0.5 * np.pi * grid[..., 0])
    halves = split_surface(BSplineSurface(grid, knots, knots, 3), 0, 0.5)
    maps = [FieldPatchMapping.from_bspline_surface(s) for s in halves]
    unit = xp.asarray([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    corners = [np.asarray(scimba.vmap(m.forward)(unit)) for m in maps]
    nodes = np.concatenate([corners[0], corners[1][2:]])
    return MacroMesh(nodes, np.array([[0, 1, 2, 3], [2, 3, 4, 5]]), 1, maps, ["a", "b"])


def _space(mesh, kind="bspline"):
    if kind == "hb1":
        return VariablesFE(
            basis=hermite_bezier_basis(mesh, 1, frame="parametric"),
            nb_variables=1,
            dof_map=HermiteBezierDofMap,
        )
    if kind == "lagrange":
        return lagrange_space(mesh, 3, value_equal=True)
    params = dict(order=3, regularity=1, out_dim=1)
    basis = AnalyticBasis(
        nb_basis=16,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=LocalBasis(local_bspline_basis, **params),
        local_basis_by_logical=LocalBasis(local_bspline_basis_by_logical, **params),
        spline_regularity=1,
    )
    return VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)


@pytest.fixture(scope="module")
def strip():
    macro = _strip()
    # two patch shapes (2 x 3 and 4 x 3 cells), one common edge of 3 cells
    block = BlockStructuredMesh(macro, [(2, 3), (4, 3)], UnitSquareTensorized(2, 4))
    return macro, block


def _exact(x):
    return xp.sin(1.3 * x[..., 0:1]) * xp.cos(0.7 * x[..., 1:2])


def _container(macro, block, mode, monkeypatch, kind):
    monkeypatch.setattr(cf, "CELL_BATCHING", mode)
    fast_assembly._TABLES.clear()
    fast_assembly._MAPS.clear()
    spaces = [_space(mesh, kind) for mesh in block.meshes]
    extraction, _ = continuity_extraction(
        [VariablesPatchSpace(v) for v in spaces],
        block_interfaces(block, 0 if kind == "lagrange" else 1),
    )
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=lambda x: 1.0 + x[..., :1]))
    for side in every:
        model.add_boundary_condition(side, Dirichlet(_exact))
    schemes = [
        EllipticFEscheme(
            model, v, boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every]
        )
        for p, v in enumerate(spaces)
    ]
    return ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)


def test_the_family_is_found_only_for_one_family(strip):
    _, block = strip
    spaces = [_space(mesh) for mesh in block.meshes]
    family = cf.cell_family(spaces)
    assert family is not None and family.params.shape == (18, 2, 4, 4)
    assert cf.cell_family(spaces, cell_batching="group") is None
    mixed = [spaces[0], _space(block.meshes[1], "lagrange")]
    assert cf.cell_family(mixed) is None
    # one patch shape: the per-group path is one program already
    assert cf.cell_family([spaces[0], spaces[0]]) is None
