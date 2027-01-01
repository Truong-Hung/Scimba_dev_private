"""Slow checks moved out of unit tests (over 10 s cold)."""

import numpy as np
import pytest
from test_jax.linear_approximation.test_block_structured_3d import (
    ALL_SIDES,
    SMALL_BOX,
    _basis,
    _container,
    _cut_box,
    _dg_dof_keys,
    _f_exact,
    _flux,
    _mg_iterations,
    _model,
    _quad,
    _random,
    _single_box,
    _solve,
    _u_exact,
    _u_linear,
    _warp,
    _zero,
)

import scimba
from scimba_jax.linear_approximation.error_analysis import l2_error
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.solvers.smoothers import (
    ChebyshevSmoother,
    DampedJacobiSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import level_from_scheme
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.hex_macro_mesh import macro_mesh_box


@pytest.mark.parametrize("method", ["nitsche", "dg"])
def bench_a_non_conforming_interface_reproduces_a_linear_field(method):
    """Patch 0 refined twice: two 2:1 interfaces, localised on the coarse side.

    Both methods are consistent and a linear field is in the space, so they
    must reproduce it to solver precision: a wrong localisation, cell or
    orientation leaves an O(h) error. Measured 7e-16 (Nitsche) and 1.5e-14 (DG).
    """
    macro = SMALL_BOX(warp=_warp)
    counts = [(2, 2, 2) if p == 0 else (1, 1, 1) for p in range(macro.n_cells)]
    block = BlockStructuredMesh(macro, counts, _quad(1))
    assert np.sum(block.interface_pairs[:, 5] >= 0) == 2 * 4
    container = _solve(_container(block, method, 1, source=_zero, data=_u_linear))
    worst = 0.0
    for patch in container.schemes:
        worst = max(worst, float(l2_error(patch, _u_linear, relative=True)))
    assert worst < 1e-9


def bench_dg_multigrid_with_a_chebyshev_smoother():
    """DG container: Chebyshev smooths DG Q1 in 3D where point Jacobi does not.

    Point Jacobi: measured 295
    iterations, the single box 285: not the gluing), Chebyshev does. Measured
    42 iterations at 4 and at 8 cells per patch (3 levels); here 2 levels at
    2 cells per patch on four patches (bound unchanged: not probed at this size).
    """
    macro = SMALL_BOX(warp=_warp)

    def build(n):
        return _container(BlockStructuredMesh(macro, n, _quad(1)), "dg", 1)

    assert _mg_iterations(build, 2, 2, ChebyshevSmoother()) <= 60


@pytest.mark.parametrize("blocks", [(2, 2, 2)])
def bench_the_dg_container_is_the_single_box(blocks):
    """The interface flux is the interior-face flux: the patched DG residual is
    the single box's, row by row (Q1, one cell per patch, rotated frames, so
    each cell numbers its nodes in its own frame). Measured 5e-15 on residuals
    of size 20."""
    order = 1
    macro = _cut_box(blocks)
    block = BlockStructuredMesh(macro, 1, _quad(order))
    container = _container(block, "dg", order)
    mesh = _single_box(blocks, order)
    single = EllipticDGscheme(
        _model(ALL_SIDES, _f_exact, _u_exact),
        VariablesDG(basis=_basis(mesh, order), nb_variables=1),
        _flux(order),
    )
    single_keys = {key: i for i, key in enumerate(_dg_dof_keys(mesh, order))}
    patch_keys = [key for m in block.meshes for key in _dg_dof_keys(m, order)]
    to_single = np.array([single_keys[key] for key in patch_keys])

    dofs = _random(len(single_keys))
    shape = single.variables.dofsl.shape
    reference = scimba.jit(EllipticDGscheme._assembly_scheme_pure)(
        single, scimba.xp.asarray(dofs.reshape(shape))
    )
    patched = scimba.jit(type(container)._assembly_scheme_pure)(
        container, scimba.xp.asarray(dofs[to_single])
    )
    reference = np.asarray(reference).reshape(-1)[to_single]
    assert np.abs(np.asarray(patched) - reference).max() < 1e-12 * max(
        1.0, np.abs(reference).max()
    )


def bench_the_nitsche_container_declares_its_dirichlet_rows():
    """A Nitsche patch imposes its Dirichlet rows strongly, so the container
    constrains DOFs, and the multigrid must see them (`Level.constrained`).

    Undeclared, the Galerkin coarse operators were 1-2 % asymmetric on those
    rows and the cycle used them: measured 86 iterations against 20 now on
    this box (3 levels, 4 cells per patch, cubic cells, point Jacobi); the
    check runs on 2 levels at 2 cells per patch (bound unchanged, not probed).
    """
    macro = macro_mesh_box((2, 2, 2))

    def build(n):
        return _container(BlockStructuredMesh(macro, n, _quad(1)), "nitsche", 1)

    level = level_from_scheme(build(1))
    # One cell per patch: every node but the box centre is on the boundary.
    assert level.constrained is not None
    # Each patch owns one free corner, the box centre.
    assert len(level.constrained) == level.n_dofs - 8
    assert _mg_iterations(build, 2, 2, DampedJacobiSmoother(2.0 / 3.0)) <= 30


def bench_b_splines_per_patch_reproduce_a_linear_field():
    """C^1 quadratic B-splines in each patch, glued by Nitsche (the 2D path).

    The strong Dirichlet on a spline space imposes the datum through its
    coefficients, which caps the single-mesh rate at 2 in 3D as in 2D
    (measured 1.85, 1.98 on one box): the sharp check of the gluing is the
    patch test. Measured 1.6e-13.
    """
    macro = SMALL_BOX(warp=_warp)
    block = BlockStructuredMesh(macro, 2, _quad(2))
    container = _solve(
        _container(block, "nitsche", 2, kind="spline", source=_zero, data=_u_linear)
    )
    assert container.n_dofs == 4 * 4**3
    worst = max(
        float(l2_error(patch, _u_linear, relative=True)) for patch in container.schemes
    )
    assert worst < 1e-9
