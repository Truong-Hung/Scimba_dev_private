"""Slow runs moved from tests/test_jax/linear_approximation/test_multigrid_3d_unstructured_and_blocks.py (each over 5 s); run by hand, not by pytest."""

import numpy as np
import pytest
from test_jax.linear_approximation import (
    test_block_structured_vector_elements as blocks,
)
from test_jax.linear_approximation.test_multigrid_3d import _cycle_rate
from test_jax.linear_approximation.test_multigrid_3d_unstructured_and_blocks import (
    DIM,
    _block_hierarchy,
    _hiptmair,
    _lagrange,
    _unstructured_hierarchy,
    xp,
)
from test_jax.linear_approximation.test_vector_elements_3d_unstructured import _space

import scimba
from scimba_jax.linear_approximation.basis.derham import block_discrete_derivative
from scimba_jax.linear_approximation.basis.dof_map import UnstructuredNodalDofMap
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
def bench_the_glued_derivative_maps_the_glued_potential(kind):
    """``G p`` read in each patch is the derivative of ``p`` read in that patch
    (grad into N_1, curl into RT_1), on the warped rotated 2x2x2 box: signs,
    permutations and the averaging over patches of shared rows together.
    Measured 3e-15 (curl) and 5e-15 (grad) relative at order 1; run at order 0
    (N_0 / Q_1 into RT_0 / N_0), the same signs and permutations."""
    order = 0
    macro = blocks._rotated_box((2, 2, 2), warp=blocks._warp)
    quad = UnitSquareTensorized(dim=DIM, order=order + 2)
    block = BlockStructuredMesh(macro, 1, quad)
    container = blocks._container(block, kind, order, "l2")
    targets = [scheme.variables for scheme in container.schemes]
    sources = [
        _space("nedelec", order, t.mesh)
        if kind == "rt"
        else _lagrange(t.mesh, order + 1)
        for t in targets
    ]
    matrix, operator, glued = block_discrete_derivative(
        container.block_mesh, sources, targets, container.dof_table
    )
    assert operator == ("curl" if kind == "rt" else "grad")
    p = np.random.default_rng(0).normal(size=glued.dofsl.shape[0])
    field = np.asarray(matrix @ xp.asarray(p))
    worst = scale = 0.0
    signs = glued.table.patch_signs
    for patch, (source, target) in enumerate(zip(sources, targets)):
        local_p = p[glued.table.patch_to_global[patch]]
        if signs is not None:
            local_p = local_p * signs[patch]
        local_u = container.split(xp.asarray(field))[patch]
        mesh = target.mesh
        x_hat = xp.asarray(np.random.default_rng(patch).uniform(0.1, 0.9, (4, DIM)))
        for cell in range(mesh.n_cells_total):
            x = mesh.mapping.local_mapping(mesh._unit_hypercube_to_cell(cell, x_hat))

            def potential(y, h, c=cell, s=source, d=xp.asarray(local_p)[:, None]):
                return type(s).local_expansion_pure(s, d, c, y, h)

            if kind == "rt":
                jac = scimba.vmap(scimba.jacfwd(potential))(x, x_hat)
                want = xp.stack(
                    [
                        jac[:, 2, 1] - jac[:, 1, 2],
                        jac[:, 0, 2] - jac[:, 2, 0],
                        jac[:, 1, 0] - jac[:, 0, 1],
                    ],
                    axis=-1,
                )
            else:
                want = scimba.vmap(scimba.jacfwd(lambda y, h: potential(y, h)[0]))(
                    x, x_hat
                )
            got = scimba.vmap(
                lambda y, h, c=cell: type(target).local_expansion_pure(
                    target, local_u, c, y, h
                )
            )(x, x_hat)
            worst = max(worst, float(np.abs(np.asarray(got - want)).max()))
            scale = max(scale, float(np.abs(np.asarray(want)).max()))
    assert worst < 1e-10 * scale, worst / scale


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
def bench_unstructured_lowest_order_cycle(kind):
    """Turned box 2^3 refined to 4^3 (two levels). Measured RT_0 0.305, N_0
    0.322 (8^3, three levels: 0.310 / 0.337; warped degree-2 cells 0.348 /
    0.374); point Jacobi 0.90 / 0.79."""
    hierarchy = _unstructured_hierarchy(kind, 0, 2)
    rate = _cycle_rate(
        MG(hierarchy, _hiptmair(kind, 0, UnstructuredNodalDofMap)),
        hierarchy.finest.n_dofs,
    )
    assert rate < 0.45, rate
    jacobi = _cycle_rate(
        MG(hierarchy, DampedJacobiSmoother(omega=0.25)), hierarchy.finest.n_dofs
    )
    assert jacobi > 0.75, jacobi


@pytest.mark.parametrize("kind", ["rt", "nedelec"])
def bench_block_lowest_order_cycle(kind):
    """2x2x2 rotated patches, 2 cells per patch refined from 1 (two levels).
    Measured RT_0 0.309, N_0 0.325 (4 cells per patch, three levels: 0.309 /
    0.346; 8 per patch: 0.304 / 0.357, PCG 10-11 iterations; warped patches
    0.314 / 0.350); point Jacobi 0.91 / 0.80 (that contrast is checked on the
    unstructured mesh only)."""
    hierarchy = _block_hierarchy(kind, 0, 2, 2)
    rate = _cycle_rate(MG(hierarchy, _hiptmair(kind, 0)), hierarchy.finest.n_dofs)
    assert rate < 0.45, rate


@pytest.mark.parametrize("kind", ["nedelec"])
def bench_unstructured_order_one_cycle(kind):
    """Measured RT_1 0.519, N_1 0.531 (structured box: 0.536 / 0.524)."""
    hierarchy = _unstructured_hierarchy(kind, 1, 2)
    rate = _cycle_rate(
        MG(hierarchy, _hiptmair(kind, 1, UnstructuredNodalDofMap)),
        hierarchy.finest.n_dofs,
    )
    assert rate < 0.65, rate
