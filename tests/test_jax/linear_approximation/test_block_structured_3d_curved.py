"""Block-structured meshes on curved hexahedral patches: ball, shell, cylinder.

The patches are order-2 Lagrange hexahedra (``mapping/hex_macro_mesh.py``),
so the faces between the petals and the boundary sphere are curved. The
machinery is the one of ``test_block_structured_3d`` (same containers, same
helpers); what is new is the geometry. The manufactured solution is defined
everywhere, so the discrete problem on the Q2 domain has it as its exact
solution: the rates measure the discretisation, not the boundary
approximation.
"""

import numpy as np
from test_jax.linear_approximation import test_block_structured_3d as box
from test_jax.linear_approximation import test_unstructured_3d as unstructured

import scimba
from scimba_jax.linear_approximation.basis.dof_map import (
    BlockStructuredNodalDofMap,
    UnstructuredNodalDofMap,
)
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.unstructured_mesh import UnstructuredMesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.smoothers import (
    ChebyshevSmoother,
    DampedJacobiSmoother,
)
from scimba_jax.linear_approximation.transfer import build_hierarchy_nested
from scimba_jax.mapping.hex_macro_mesh import (
    macro_mesh_ogrid_ball,
    macro_mesh_spherical_shell,
)
from scimba_jax.mapping.mesh_hierarchy import mesh_hierarchy


def _quad(order, extra=1):
    return UnitSquareTensorized(dim=3, order=order + extra)


def test_curved_interfaces_pair_the_same_points():
    """Both sides of every interface of the ball and of the shell describe the
    same physical points (2 cells per patch, so faces off the macro corners).
    Measured 2e-16."""
    for macro in (macro_mesh_ogrid_ball(n=1), macro_mesh_spherical_shell(n=1)):
        block = BlockStructuredMesh(macro, 2, _quad(2))
        assert box._worst_point_mismatch(block) < 1e-12


def test_the_c0_numbering_is_the_macro_mesh_numbering():
    """Q2 unknowns on one cell per patch sit on the Q2 geometry nodes: the C0
    merge (through the face pairs) and the macro-mesh numbering (through
    ``number_lattice_nodes``) must count the same 79 nodes on the ball, and
    merged copies must coincide in space."""
    macro = macro_mesh_ogrid_ball(n=1)
    block = BlockStructuredMesh(macro, 1, _quad(2))
    table = BlockStructuredNodalDofMap(block, 2).build()
    assert table.n_nodes_total == macro.n_nodes == 79
    _, worst = box._global_positions(block, table, 2)
    assert worst < 1e-13


# The orders on the curved patches (C0 Q2 on the ball, SIPG Q2 on the
# cylinder) are the benchmarks rows 7 and 8 of the benchopt family
# ``benchmarks/benchmarks_jax/geometries_3d``.


def test_block_multigrid_iterations_stay_bounded_on_the_ball():
    """C0 Q1, Chebyshev V(2,2), Galerkin coarse levels, patches refined inside.

    Run at 2 cells per patch (2 levels); the study over 2, 4, 8 cells per
    patch (benchmark ``geometries_3d`` row 7) measured 6, 8, 10 iterations
    (8 also with a fourth level). Damped Jacobi with omega = 2/3 needs 7, 11, 36: the
    petal cells (aspect ratio up to about 3) push the largest eigenvalue of
    ``D^-1 A`` past 3, where omega = 2/3 amplifies instead of smoothing;
    omega = 0.5 gives 9 and 11. Same on the cylinder (12, 41 at 2/3).
    """
    macro = macro_mesh_ogrid_ball(n=1)

    def build(n):
        return box._container(BlockStructuredMesh(macro, n, _quad(1)), "c0", 1)

    assert box._mg_iterations(build, 2, 2, ChebyshevSmoother()) <= 13


def _nested_iterations(order, n_levels):
    """MG-preconditioned CG iterations on nested refinements of the curved ball.

    Each level splits every curved macro-cell into 8 on its own Q2 map
    (``mesh_hierarchy``), and is solved as an unstructured mesh.
    """
    quad = _quad(order, extra=2)
    hierarchy = build_hierarchy_nested(
        lambda macro: unstructured._scheme(
            "fe",
            UnstructuredMesh.from_macro_mesh(macro, quad),
            order,
            UnstructuredNodalDofMap,
        ),
        mesh_hierarchy(macro_mesh_ogrid_ball(n=1), n_levels, tol=0.0),
    )
    precond = MG(hierarchy, DampedJacobiSmoother(omega=0.6), nu_pre=2, nu_post=2)
    precond = precond.build()
    fine = hierarchy.finest
    b = scimba.xp.asarray(np.random.default_rng(0).normal(size=fine.n_dofs))
    matvec = scimba.jit(fine.matvec)
    _, with_mg, _ = scimba.jit(lambda r: cg_lax(matvec, r, tol=1e-8, precond=precond))(
        b
    )
    _, plain, _ = scimba.jit(lambda r: cg_lax(matvec, r, tol=1e-8))(b)
    return int(with_mg), int(plain)


def test_nested_curved_refinement_gives_a_working_multigrid():
    """FE Q2 on 2 nested levels of the ball (79 and 517 DOFs).

    Measured MG / plain CG: 11 / 53 (the 3-level study, 15 / 123 at 3817 DOFs,
    is the benchmark ``geometries_3d`` row 7).
    """
    two, plain = _nested_iterations(2, 2)
    assert two < plain / 3, (two, plain)
