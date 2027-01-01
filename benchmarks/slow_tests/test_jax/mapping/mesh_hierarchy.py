"""Slow checks moved out of unit tests (over 10 s cold)."""

import pytest
from test_jax.mapping.test_mesh_hierarchy import (
    _check_nesting,
    _curved_pair_macromesh,
    _parent_residuals,
    gmsh,
)

from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy


def bench_parenthood_is_geometric_and_negative_control():
    """Fine centroids fall in their declared parent -- and a wrong map fails.

    Negative control: shifting the parent relation by one coarse cell must make
    the same geometric test fail loudly, otherwise the test proves nothing.
    """
    hier = mesh_hierarchy(_curved_pair_macromesh(), n_levels=3)
    for level in (1, 2):
        true_parent = hier.parent_of(level)
        assert _parent_residuals(hier, level, true_parent) < 1e-12
        n_coarse = hier[level - 1].n_cells
        wrong = (true_parent + 1) % n_coarse
        assert _parent_residuals(hier, level, wrong) > 1e-3


def bench_ogrid_disk_hierarchy_curved_boundary(gmsh):
    """O-grid disk (curved boundary): nesting, conformity, geometric parenthood."""
    pytest.importorskip("gmsh")

    from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy_ogrid_disk

    hier = mesh_hierarchy_ogrid_disk(n_levels=2, order=3)
    assert [m.n_cells for m in hier.levels] == [5, 20]
    assert set(hier[1].cell_types) >= {"q3"}
    # tol=0.0 on *every* level (coarse included): keep the exact degree-p map
    # even on the near-straight centre cell, whose bilinear rounding otherwise
    # caps the mapping-level nesting at `tol` (measured 1e-12, module docstring).
    coarse = MacroMesh.from_lagrange(hier[0].nodes, hier[0].cells, 3, tol=0.0)
    exact = mesh_hierarchy(coarse, n_levels=2, tol=0.0)
    assert set(exact[0].cell_types) == {"q3"}
    _check_nesting(exact)
    for level in (1,):
        assert _parent_residuals(exact, level, exact.parent_of(level)) < 1e-12
        wrong = (exact.parent_of(level) + 1) % exact[level - 1].n_cells
        assert _parent_residuals(exact, level, wrong) > 1e-3
