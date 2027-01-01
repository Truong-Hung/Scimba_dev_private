"""Hermite-Bezier C^n spaces on block-structured meshes (the C^0 container).

The patches' parametric frames are rotated with respect to each other (the
second patch of the 2-patch square turned by 90 degrees, the 4-patch square
with three orientations), so a vertex DOF read in a patch's own parametric
directions would be wrong by a sign or a swap. The space takes derivatives
along the physical axes: checked by C^n continuity across the interface, and
by the multigrid and Schwarz preconditioners on the container.
(``_container``, ``_cubic`` and ``_cubic_source`` serve test_perf_regression.)
"""

import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    BlockStructuredHermiteDofMap,
    HermiteBezierDofMap,
    hermite_bezier_basis,
    partial_derivative,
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
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov, LinearSolve
from scimba_jax.linear_approximation.solvers.schwarz import (
    GeometricCoarse,
    Schwarz,
    Subdomains,
)
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer import build_hierarchy_structured
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

xp = scimba.xp

# Unit square, two patches; the second turned by 90 degrees.
_TWO = MacroMesh.from_lagrange(
    np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float),
    np.array([[0, 3, 1, 4], [4, 5, 1, 2]]),
    1,
)
# Unit square, four patches on the 3 x 3 vertex grid: standard, turned by 90,
# by 180, standard.
_FOUR = MacroMesh.from_lagrange(
    np.array([[i / 2, j / 2] for i in range(3) for j in range(3)], float),
    np.array([[0, 1, 3, 4], [4, 7, 3, 6], [5, 4, 2, 1], [4, 5, 7, 8]]),
    1,
)


def _cubic(x):
    return x[..., 0:1] ** 3 - 2 * x[..., 0:1] * x[..., 1:2] ** 2 + x[..., 1:2] ** 3 + 1


def _cubic_source(x):
    return -(2 * x[..., 0:1] + 6 * x[..., 1:2])


def _zero(x):
    return xp.zeros_like(x[..., 0:1])


def _rough(x):
    return xp.cos(5.0 * x[..., 0:1]) + x[..., 1:2]


def _container(macro, n_cells, exact, source, order=1):
    """Dirichlet on every physical side; ``boundary_scale`` frees the interfaces."""
    block = BlockStructuredMesh(
        macro, n_cells, UnitSquareTensorized(dim=2, order=2 * order + 2)
    )
    sides = [physical_boundary_sides(macro, p) for p in range(macro.n_cells)]
    every = tuple(sorted({s for patch in sides for s in patch}))
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=source))
    for side in every:
        model.add_boundary_condition(side, Dirichlet(exact))
    schemes = []
    for patch, mesh in enumerate(block.meshes):
        variables = VariablesFE(
            basis=hermite_bezier_basis(mesh, order),
            nb_variables=1,
            dof_map=HermiteBezierDofMap,
        )
        scale = [1.0 if s in sides[patch] else 0.0 for s in every]
        schemes.append(EllipticFEscheme(model, variables, boundary_scale=scale))
    return ConformingBlockStructuredFEscheme(block, schemes)


def test_a_random_field_is_cn_across_a_rotated_interface(order=2):
    """``d^a_x d^b_y``, ``a, b <= n``, equal on both sides of ``x = 1/2``: patch 1
    reads the interface in its rotated frame, its functions are written along
    the physical axes. The vertices are shared with all their derivatives."""
    block = BlockStructuredMesh(_TWO, 2, UnitSquareTensorized(dim=2, order=4))
    table = BlockStructuredHermiteDofMap(block, 1).build()
    # 2 x (3 x 3) patch vertices, 3 on the interface: 15 global, times 4.
    assert (table.n_nodes_total, table.n_shared) == (15 * 4, 3 * 4)
    container = _container(_TWO, 2, _zero, _zero, order)
    flat = xp.asarray(np.random.default_rng(3).normal(size=container.n_dofs))
    point = xp.asarray([0.5, 0.3])
    values = []
    for patch, dofs in zip(container.schemes, container.split(flat)):
        cells, _, _ = patch.variables.mesh.locate(point[None])
        cell = int(np.asarray(cells).reshape(-1)[0])

        def u(x, v=patch.variables, d=dofs, c=cell):
            return VariablesFE.local_expansion_pure(v, d, c, x)[0]

        values.append(
            [
                float(partial_derivative(u, (a, b))(point))
                for a in range(order + 1)
                for b in range(order + 1)
            ]
        )
    left, right = np.array(values[0]), np.array(values[1])
    assert np.max(np.abs(left - right) / np.maximum(1.0, np.abs(left))) < 1e-10


def test_multigrid_through_the_per_patch_transfers_preconditions_cg():
    """Galerkin MG through the per-patch HB transfers preconditions CG (4
    patches of 2 cells, 2 levels). The iteration count flat in ``h``, at 4
    cells per patch: the benchmark of the same name."""
    hierarchy = build_hierarchy_structured(
        lambda n: _container(_FOUR, n[0], _zero, _rough), (2,), 2
    )
    mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)
    fine = hierarchy.finest
    b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
    u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=mg.build())
    assert float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b)) < 1e-7
    assert int(n_iter) <= 25


def test_schwarz_on_the_patches_gives_the_direct_solution():
    """Schwarz on the patches (overlap 1, geometric coarse space, 2 cells per
    patch) gives the direct solution."""
    rule = Subdomains(overlap=1)
    coarse = GeometricCoarse(_container(_FOUR, 1, _zero, _rough))
    preconditioner = Schwarz(patches=rule, combine="additive", coarse=coarse)
    container = _container(_FOUR, 2, _zero, _rough)
    _, report = container.solve(
        solver=LinearKrylov(tol=1e-10, cg_solver="lax", preconditioner=preconditioner),
        return_report=True,
    )
    assert int(report.n_linear) < 30
    flat = np.asarray(container.gather_global())
    direct = _container(_FOUR, 2, _zero, _rough)
    direct.solve(solver=LinearSolve())
    expected = np.asarray(direct.gather_global())
    assert np.max(np.abs(expected)) > 1e-3
    assert np.max(np.abs(flat - expected)) < 1e-7 * np.max(np.abs(expected))
