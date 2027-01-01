"""``linearization="blocks"`` through the block-structured containers.

The patches say the mode (``EllipticFEscheme(..., linearization="blocks")``)
and the container follows: its operator is the patches' element matrices plus
one block per interface face (Nitsche) -- or, for the C0 container, the same
element matrices gathered and scattered through the shared numbering. The
oracle is the container's own dense Jacobian, ``jacfwd`` of its residual.

The smallest meshes that exercise every branch: the two-patch square (one
interface, two faces at N = 2, Dirichlet on the south and north of both
patches) and the five-patch O-grid disk (curved patches, a corner shared by
three patches, a ``boundary_scale`` that releases the interface sides -- the
way the geometry bench, ``benchmarks/benchmarks_jax/geometries_2d``, builds it).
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
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.mapping.macro_mesh import MacroMesh, macro_mesh_ogrid_disk
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

N = 2
ORDER = 2
QUAD = UnitSquareTensorized(dim=2, order=2 * ORDER + 2)


def _source(x):
    return scimba.xp.array([2.0 + x[0]])


def _zero(x):
    return scimba.xp.zeros(1)


def _model(sides):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=_source))
    for side in sides:
        model.add_boundary_condition(side, Dirichlet(_zero))
    return model


_SOUTH_NORTH = _model(("south", "north"))


def _two_patch_square():
    points = np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float)
    macro = MacroMesh.from_lagrange(points, np.array([[0, 3, 1, 4], [1, 4, 2, 5]]), 1)
    return BlockStructuredMesh(macro, N, QUAD)


def _ogrid_disk():
    macro = macro_mesh_ogrid_disk(radius=1.0, inner=0.5, n=1, order=6, tol=-1.0)
    return BlockStructuredMesh(macro, N, QUAD)


def _patches(block, linearization, scaled):
    """One FEM scheme per patch.

    ``scaled``: one model with every physical side, and a ``boundary_scale``
    per patch releasing the sides that are interfaces -- the construction that
    keeps the five O-grid patches in ONE traced group.
    """
    if not scaled:
        return [
            EllipticFEscheme(
                _SOUTH_NORTH,
                lagrange_space(mesh, ORDER),
                linearization=linearization,
            )
            for mesh in block.meshes
        ]
    n_patches = block.macro.n_cells
    sides = [physical_boundary_sides(block.macro, p) for p in range(n_patches)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = _model(every)
    return [
        EllipticFEscheme(
            model,
            lagrange_space(mesh, ORDER),
            boundary_scale=[1.0 if s in sides[p] else 0.0 for s in every],
            linearization=linearization,
        )
        for p, mesh in enumerate(block.meshes)
    ]


def _nitsche(block, linearization, scaled=False):
    return BlockStructuredFEscheme(
        block,
        _patches(block, linearization, scaled),
        flux=SIPGFlux(sigma=10.0 * ORDER * (ORDER + 1)),
    )


def _conforming(block, linearization):
    schemes = _patches(block, linearization, False)
    return ConformingBlockStructuredFEscheme(block, schemes)


def test_the_patches_must_agree():
    block = _two_patch_square()
    schemes = _patches(block, "blocks", False)
    schemes[1].linearization = "jvp"
    container = BlockStructuredFEscheme(block, schemes, flux=SIPGFlux(sigma=60.0))
    with pytest.raises(ValueError, match="disagree"):
        _ = container.linearization


@pytest.mark.parametrize(
    "label, build",
    [
        ("Nitsche, O-grid, scaled", lambda: _nitsche(_ogrid_disk(), "blocks", True)),
        ("C0, O-grid", lambda: _conforming(_ogrid_disk(), "blocks")),
    ],
)
def test_container_residual_comes_with_its_blocks(label, build):
    """``element_matrices_and_residual`` on a container, off the zero point.

    The residual out of the blocks' trace is the residual; a level built on
    it holds one, so ``finest_linearisation`` is no longer ``None`` for a
    container -- which is what let every solve on one re-trace and
    re-assemble what the setup had already done.
    """
    from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme

    container = build()
    cls, n = type(container), container.n_dofs
    flat = 0.3 * scimba.random.normal(scimba.random.key(0), (n,))
    blocks, residual = scimba.jit(cls.element_matrices_and_residual)(container, flat)
    reference = scimba.jit(cls._assembly_scheme_pure)(container, flat)
    assert float(scimba.xp.max(scimba.xp.abs(residual - reference))) < 1e-12, label
    direction = scimba.random.normal(scimba.random.key(1), (n,))

    assert (
        float(
            scimba.xp.max(
                scimba.xp.abs(
                    scimba.jit(cls._block_apply)(container, blocks, direction)
                    - scimba.jit(cls._jacobian_vector_product)(
                        container, flat, direction
                    )
                )
            )
        )
        < 1e-10
    ), label
    assert level_from_scheme(container, flat).residual_lin is not None
