"""``CellStrips`` on a spline container: strips of thin cells across the segments.

Checked: the container's cell topology (``container_cells``) is symmetric and
joins the patches through their segments; on an annulus of four sectors whose
cells are thin along the ring the strips go round it through the interfaces;
on a thin annulus (aspect about 50) the multigrid with the multiplicative
strip Schwarz takes a few iterations where the cell-closure Chebyshev
smoother takes many more (the flux-aligned SOL case, Schwarz NOTES "Strips of
thin cells on a spline container").
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.solvers.schwarz.strips import (
    CellStrips,
    container_cells,
)

xp = scimba.xp


def _annulus_container(inner, outer, n_radial, n_angular):
    from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        BlockStructuredMesh,
    )
    from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
    from scimba_jax.mapping.macro_mesh import macro_mesh_annulus_sectors
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )

    macro = macro_mesh_annulus_sectors(inner, outer).as_segments()
    a = np.linspace(0.0, 1.0, n_radial + 1)
    b = np.linspace(0.0, 1.0, n_angular + 1)
    mesh = BlockStructuredMesh(
        macro, None, UnitSquareTensorized(dim=2, order=4), breaks=[(a, b)] * 4
    )
    form = LaplacianWeakForm(dim=2, f=lambda x: xp.ones(1))
    return SplineDeRham(mesh, 2).container("h1", form), mesh


@pytest.fixture(scope="module")
def ring():
    """Four sectors of the annulus 0.5 .. 1, 2 radial x 24 angular cells each."""
    return _annulus_container(0.5, 1.0, 2, 24)


def test_the_container_topology_is_symmetric_and_crosses_the_segments(ring):
    container, mesh = ring
    across, sides, dofs = container_cells(container)
    n = across.shape[0]
    assert n == dofs.shape[0] == 4 * 2 * 24
    assert np.all(sides > 0.0)
    cell, face = np.nonzero(across[:, :, 0] >= 0)
    back = across[across[cell, face, 0], across[cell, face, 1], 0]
    assert np.array_equal(back, cell)  # the neighbour's neighbour is the cell
    patch = cell // (2 * 24)
    other = across[cell, face, 0] // (2 * 24)
    assert np.any(patch != other)  # faces join the sectors
    # a closed ring: every cell has its two neighbours along the ring
    assert np.all(across[:, 2:, 0] >= 0)


def test_the_strips_go_round_through_the_interfaces(ring):
    container, _ = ring
    across, sides, _ = container_cells(container)
    # cells thin along the ring: the strips run round it
    assert np.all(sides[:, 1] < sides[:, 0])
    blocks = CellStrips(max_cells=60, halo=0, overlap_length=0.0)
    from scimba_jax.linear_approximation.solvers.schwarz.strips import strips_of_cells

    pieces = strips_of_cells(across, sides, 60, overlap=1)
    patches = [np.unique(p // 48) for p in pieces]
    assert max(len(p) for p in patches) >= 2  # a strip crosses an interface
    assert len(blocks(container)) > 0


def test_strips_smooth_thin_cells():
    from scimba_jax.linear_approximation.basis.spline_multipatch import SplineDeRham
    from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
        BlockStructuredMesh,
    )
    from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
    from scimba_jax.linear_approximation.solvers.krylov import cg_lax
    from scimba_jax.linear_approximation.solvers.multigrid import MG
    from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
    from scimba_jax.linear_approximation.solvers.spline_auxiliary_space import (
        h1_chebyshev_smoother,
    )
    from scimba_jax.linear_approximation.transfer.hierarchy import (
        build_hierarchy_structured,
    )
    from scimba_jax.mapping.macro_mesh import macro_mesh_annulus_sectors
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )

    # a thin annulus: cells about 50 times longer along the ring than across
    macro = macro_mesh_annulus_sectors(1.0, 1.03).as_segments()
    form = LaplacianWeakForm(dim=2, f=lambda x: xp.ones(1))
    held = {}

    def make(n):
        n = int(n[0])
        if n not in held:
            g = np.linspace(0.0, 1.0, n + 1)
            mesh = BlockStructuredMesh(
                macro, None, UnitSquareTensorized(dim=2, order=4), breaks=[(g, g)] * 4
            )
            held[n] = SplineDeRham(mesh, 2).container("h1", form)
        return held[n]

    hierarchy = build_hierarchy_structured(make, (8, 8), 2)
    b = xp.asarray(np.random.default_rng(3).normal(size=hierarchy.finest.n_dofs))
    counts = {}
    for name, smoother in (
        ("closures", h1_chebyshev_smoother()),
        ("strips", Schwarz(patches=CellStrips(), combine="multiplicative")),
    ):
        mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2)
        _, n_iter, _ = cg_lax(
            hierarchy.finest.matvec,
            b,
            tol=1e-8 * float(xp.linalg.norm(b)),
            precond=mg.build(),
            max_iter=300,
        )
        counts[name] = int(n_iter)
    # measured: strips 1, closures 10 (n = 8; 2 / 20 at 16, 2 / 35 at 32)
    assert counts["strips"] <= 3 and counts["closures"] >= 6, counts
