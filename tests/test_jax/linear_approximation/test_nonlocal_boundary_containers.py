"""A nonlocal boundary term on a conforming multi-patch container.

The double integral couples every point of its boundary to every other, across
the patches: the container assembles one operator on the global numbering, in
place of the patches' own (each on its faces only). Sharing DOFs does not
change the space, so 2 x 2 patches of 2 x 2 Q2 cells give the solution of one
4 x 4 mesh, to round-off; with each patch coupling its own faces only, they
would not (measured 4.6e-3 relative).

The problem of ``test_nonlocal_boundary.py``'s consistency checks: Dirichlet
west, Robin north, a smooth kernel with a local part and a diagonal term east.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.fem.block_structured_fe_scheme import (
    BlockStructuredFEscheme,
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
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Robin
from tests.test_jax.linear_approximation.test_nonlocal_boundary import _SmoothKernel

QUAD = UnitSquareTensorized(dim=2, order=4)
SIDES = ("west", "north", "east")


def _model():
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=lambda x: scimba.xp.ones(1)))
    model.add_boundary_condition("west", Dirichlet(lambda x: scimba.xp.ones(1)))
    model.add_boundary_condition("north", Robin(0.7, lambda x: scimba.xp.ones(1)))
    model.add_boundary_condition("east", _SmoothKernel())
    return model


def _single():
    mesh = Mesh(
        dim=2,
        n_cells=(4, 4),
        ref_quad=QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    return EllipticFEscheme(_model(), lagrange_space(mesh, 2))


def _patches(container_cls, **kwargs):
    xs = np.linspace(0.0, 1.0, 3)
    nodes = np.array([[x, y] for x in xs for y in xs])
    cells = [[i * 3 + j, i * 3 + j + 1, (i + 1) * 3 + j, (i + 1) * 3 + j + 1]
             for i in range(2) for j in range(2)]  # fmt: skip
    macro = MacroMesh.from_lagrange(nodes, np.array(cells), order=1)
    block = BlockStructuredMesh(macro, 2, QUAD)
    model = _model()
    schemes = []
    for patch, mesh in enumerate(block.meshes):
        physical = physical_boundary_sides(macro, patch)
        scale = [1.0 if side in physical else 0.0 for side in SIDES]
        schemes.append(
            EllipticFEscheme(
                model,
                lagrange_space(mesh, 2),
                boundary_scale=scale,
            )
        )
    return container_cls(block, schemes, **kwargs)


def test_the_east_side_is_one_operator_on_the_global_nodes():
    container = _patches(ConformingBlockStructuredFEscheme)
    (op,) = container._nonlocal
    # Two patches carry the east side, 2 faces each: one 4-face operator.
    assert op.rows.shape[0] == 4
    assert int(op.rows.max()) < container.n_nodes_global
    assert all(scheme._nonlocal == () for scheme in container.schemes)


def test_a_weakly_glued_container_refuses_the_nonlocal_term():
    with pytest.raises(NotImplementedError, match="nonlocal"):
        _patches(BlockStructuredFEscheme, flux=SIPGFlux(sigma=20.0))
