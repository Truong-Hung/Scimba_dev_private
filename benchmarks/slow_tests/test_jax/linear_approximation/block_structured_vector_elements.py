"""Slow runs moved from tests/test_jax/linear_approximation/test_block_structured_vector_elements.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_block_structured_vector_elements import (
    _box_2d,
    _container,
    _gap_to_single_box,
    _interface_jumps,
    _rotated_box,
    _warp,
    xp,
)

from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [1])
def bench_conformity_across_curved_rotated_patches(kind, order):
    """Random global DOFs on the warped rotated 2x2x2 box (2 cells per patch):
    the constrained trace is continuous at every interface quadrature point,
    the other one is not. Measured 3e-16 / 3e-15 (RT_0 / RT_1), 5e-16 / 4e-15
    (N_0 / N_1); the free trace 1.2 to 2.1."""
    quad = UnitSquareTensorized(dim=3, order=order + 2)
    block = BlockStructuredMesh(_rotated_box((2, 2, 2), warp=_warp), 2, quad)
    container = _container(block, kind, order, "l2")
    dofs = xp.asarray(np.random.default_rng(3).normal(size=container.n_dofs))
    normal, tangential = _interface_jumps(container, dofs)
    continuous, free = (normal, tangential) if kind == "rt" else (tangential, normal)
    assert continuous < 1e-12, (normal, tangential)
    assert free > 1e-2, (normal, tangential)


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [1])
def bench_the_2d_projection_is_the_single_square(kind, order):
    """3x2 patches turned by quarter turns (both interface codes occur), two cells
    per patch. Measured 2e-15 to 1.2e-13."""
    quad = UnitSquareTensorized(dim=2, order=order + 3)
    block = BlockStructuredMesh(_box_2d((3, 2)), 2, quad)
    assert set(block.interface_pairs[:, 4].tolist()) == {0, 1}
    container = _container(block, kind, order, "l2")
    gap = _gap_to_single_box(container, (6, 4), kind, order, "l2", quad)
    assert gap < 1e-10, gap


@pytest.mark.parametrize("blocks", [(2, 2, 2)])
@pytest.mark.parametrize("kind", ["rt", "nedelec"])
@pytest.mark.parametrize("order", [0, 1])
def bench_the_projection_is_the_single_box(blocks, kind, order):
    """L2 projection (no boundary condition), one cell per patch. Measured 7e-16
    to 8e-14 relative; the counts are the single box's."""
    quad = UnitSquareTensorized(dim=3, order=order + 3)
    block = BlockStructuredMesh(_rotated_box(blocks), 1, quad)
    container = _container(block, kind, order, "l2")
    assert container.dof_table.n_shared > 0
    gap = _gap_to_single_box(container, blocks, kind, order, "l2", quad)
    assert gap < 1e-10, gap
