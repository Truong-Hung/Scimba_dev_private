"""The stable plans' probe of a container in one program (``_shared_kept``).

Four cubic spline patches of a curved strip, two patch shapes (two groups of
two): with a form that reads no cell (a Laplacian, an advection vanishing on
some patches), the shared probe gives every group's plan the union of the
per-group probes' entries (what a plan built on it keeps), and the
container's residual and product are the per-group ones.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import (
    LocalBasis,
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
from scimba_jax.linear_approximation.galerkin.fem import fast_assembly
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
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.bspline_gluing import split_surface
from scimba_jax.mapping.bsplines import BSplineSurface, open_knots
from scimba_jax.mapping.field_mapping import FieldPatchMapping
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp


def strip_macro():
    """Four cubic patches along a curved strip (two halves split again)."""
    knots = open_knots(4, 3)
    grid = np.stack(
        np.meshgrid(np.linspace(0.0, 2.0, 7), np.linspace(0.0, 1.0, 7), indexing="ij"),
        -1,
    )
    grid[..., 1] += 0.15 * np.sin(0.5 * np.pi * grid[..., 0])
    halves = split_surface(BSplineSurface(grid, knots, knots, 3), 0, 0.5)
    quarters = [q for h in halves for q in split_surface(h, 0, 0.5)]
    maps = [FieldPatchMapping.from_bspline_surface(s) for s in quarters]
    unit = xp.asarray([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    corners = [np.asarray(scimba.vmap(m.forward)(unit)) for m in maps]
    nodes = np.concatenate([corners[0]] + [c[2:] for c in corners[1:]])
    cells = np.array([[2 * p, 2 * p + 1, 2 * p + 2, 2 * p + 3] for p in range(4)])
    return MacroMesh(nodes, cells, 1, maps, ["a", "b", "c", "d"])


@pytest.fixture(scope="module")
def strip():
    """The strip with 2 x 2, 2 x 2, 3 x 2, 3 x 2 cells (two patch shapes)."""
    macro = strip_macro()
    block = BlockStructuredMesh(
        macro, [(2, 2), (2, 2), (3, 2), (3, 2)], UnitSquareTensorized(2, 4)
    )
    return macro, block


def _space(mesh):
    params = dict(order=3, regularity=2, out_dim=1)
    basis = AnalyticBasis(
        nb_basis=16,
        out_dim=1,
        mesh=mesh,
        basis_type="scalar",
        local_basis=LocalBasis(local_bspline_basis, **params),
        local_basis_by_logical=LocalBasis(local_bspline_basis_by_logical, **params),
        spline_regularity=2,
    )
    return VariablesFE(basis=basis, nb_variables=1, dof_map=BSplineDofMap)


def _container(strip, weak_form):
    macro, block = strip
    fast_assembly._SUMFACT_PLANS.clear()
    fast_assembly._SUMFACT_GROUP_PLANS.clear()
    spaces = [_space(mesh) for mesh in block.meshes]
    extraction, _ = continuity_extraction(
        [VariablesPatchSpace(v) for v in spaces], block_interfaces(block, 1)
    )
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", weak_form)
    for side in every:
        model.add_boundary_condition(side, Dirichlet(lambda x: 0.1 + 0.0 * x[..., :1]))
    schemes = [
        EllipticFEscheme(
            model, v, boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every]
        )
        for p, v in enumerate(spaces)
    ]
    return ConformingBlockStructuredFEscheme(block, schemes, extraction=extraction)


_ADVECTION = EllipticWeakForm(
    dim=2,
    A=lambda x: (1.0 + 0.5 * x[0] * x[0]) * xp.eye(2),
    b=lambda x: xp.where(x[0] > 1.0, 1.0, 0.0)
    * xp.stack([1.0 + x[1], 0.5 + 0.0 * x[0]]),
    c=lambda x: 2.0 + x[0],
    f=lambda x: xp.array([2.0 + x[0]]),
)


def test_the_shared_probe_container_has_the_per_group_residual_and_product(
    strip, monkeypatch
):
    """Laplacian on the strip: shared probe against the per-group ones."""
    from scimba_jax.linear_approximation.galerkin.fem import sum_factorisation as sf
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )

    form = LaplacianWeakForm(dim=2, f=lambda x: 1.0 + x[..., :1])
    one = _container(strip, form)
    monkeypatch.setattr(sf, "_shared_kept", lambda *a: None)
    each = _container(strip, form)
    cls = type(one)
    n = int(one.n_dofs)
    x = 0.3 * scimba.random.normal(scimba.random.key(0), (n,))
    (flat, blocks), residual = cls._make_linearisation_blocks_fn()(one, x)
    (_, blocks_e), residual_e = cls._make_linearisation_blocks_fn()(each, x)
    scale = float(np.max(np.abs(np.asarray(residual_e))))
    assert float(np.max(np.abs(np.asarray(residual - residual_e)))) < 1e-12 * scale
    v = scimba.random.normal(scimba.random.key(1), (n,))
    product = np.asarray(cls._block_apply(one, (flat, blocks), v))
    product_e = np.asarray(cls._block_apply(each, (flat, blocks_e), v))
    assert np.max(np.abs(product - product_e)) < 1e-12 * np.max(np.abs(product_e))
