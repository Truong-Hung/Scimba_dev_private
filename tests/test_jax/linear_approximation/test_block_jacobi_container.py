"""Cell block Jacobi (and block Gauss-Seidel) on a DG patch container.

The container has no ``mesh`` of its own, and the block builder used to read
``scheme.variables.mesh``: the multigrid crashed at construction
(``AttributeError: 'BlockStructuredDGscheme' object has no attribute 'mesh'``).
The cells are now read patch by patch over the container's global DOF layout.

Two patches of the unit square against the same cells as one mesh: DG does not
see the cut, so the block-diagonal and the multigrid iteration counts must
match the single-mesh ones.
"""

import numpy as np
import pytest
from test_jax.linear_approximation import test_multigrid_dg as dg

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.block_structured_dg_scheme import (
    BlockStructuredDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.galerkin import jitted_solve
from scimba_jax.linear_approximation.meshes.block_structured_mesh import (
    BlockStructuredMesh,
)
from scimba_jax.linear_approximation.meshes.mesh import Mesh
from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import (
    BlockJacobiPreconditioner,
)
from scimba_jax.linear_approximation.solvers.smoothers import (
    BlockGaussSeidelSmoother,
    BlockJacobiSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.mapping.macro_mesh import MacroMesh
from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet

QUAD = UnitSquareTensorized(dim=2, order=3)
# Shared by every patch and level: one treedef, one group (see the container).
FLUX = SIPGFlux(sigma=10.0, h=None)


def _model():
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", LaplacianWeakForm(dim=2, f=dg._source))
    for side in ("south", "north", "west", "east"):
        model.add_boundary_condition(side, Dirichlet(dg._zero))
    return model


MODEL = _model()


def _patch(mesh):
    return EllipticDGscheme(
        MODEL,
        VariablesDG(basis=lagrange_basis(mesh, 1), nb_variables=1),
        FLUX,
    )


_POINTS = np.array([[0, 0], [0.5, 0], [1, 0], [0, 1], [0.5, 1], [1, 1]], float)
_MACRO = MacroMesh.from_lagrange(_POINTS, np.array([[0, 3, 1, 4], [1, 4, 2, 5]]), 1)


def _container(counts):
    block = BlockStructuredMesh(_MACRO, int(counts[0]), QUAD)
    return BlockStructuredDGscheme(block, [_patch(m) for m in block.meshes])


def _single(counts):
    """The same cells as one ``2n x n`` mesh."""
    mesh = Mesh(
        dim=2,
        n_cells=(2 * int(counts[0]), int(counts[0])),
        ref_quad=QUAD,
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    return _patch(mesh)


def _dense(apply, n):
    return np.asarray(scimba.jit(scimba.vmap(apply))(scimba.xp.asarray(np.eye(n)))).T


@pytest.fixture(scope="module")
def container_level():
    """The finest level of a 2-level container hierarchy (2 x 2 x 2 cells)."""
    return build_hierarchy_structured(_container, 2, 2).finest


@pytest.mark.parametrize("path", ["blocks", "probed"])
def test_the_container_blocks_are_the_cell_inverses(container_level, path):
    """Both builders give ``inv(A_cc)`` per cell, interface faces included."""
    level = container_level
    scheme, n = level.scheme, level.n_dofs
    operator = _dense(level.matvec, n)
    expected = np.zeros_like(operator)
    for cell in range(n // 4):
        rows = slice(4 * cell, 4 * cell + 4)
        expected[rows, rows] = np.linalg.inv(operator[rows, rows])

    preconditioner = BlockJacobiPreconditioner(linear_pde=True)
    jvp = type(scheme)._make_jvp_base_fn()
    blocks = level.matvec.blocks
    if path == "probed":
        # No element matrices: the cells are probed with the linearised operator.
        preconditioner._level_blocks = lambda *_: None
        blocks = None
    factory, data, sizes = preconditioner.build_data(
        scheme,
        scheme._initial_dofs(),
        None,
        lambda d, v: jvp(scheme, d, v),
        blocks=blocks,
    )
    # Measured 5.6e-17 (blocks) and 1.1e-16 (probed).
    assert np.abs(_dense(factory(data, sizes), n) - expected).max() < 1e-12


def _krylov_iterations(build, smoother):
    hierarchy = build_hierarchy_structured(build, 4, 2)
    mg = MG(hierarchy, smoother, nu_pre=2, nu_post=2, cycle="V")
    scheme = hierarchy.finest.scheme
    solver = LinearKrylov(
        tol=1e-8,
        max_iter_linear=100,
        preconditioner=mg,
        operator_source="preconditioner",
    )
    cls = type(scheme)
    run = jitted_solve(
        solver,
        cls._make_assembly_fn(),
        None,
        cls._make_jvp_base_fn() if solver.needs_jvp else None,
        cls._make_linearize_fn() if solver.needs_linearize else None,
    )
    _, report = run(scheme, scheme._initial_dofs())
    return int(report.n_linear)


@pytest.mark.parametrize(
    "smoother",
    [
        lambda: BlockJacobiSmoother(linear_pde=True),
        lambda: BlockGaussSeidelSmoother(linear_pde=True),
    ],
    ids=["jacobi", "gauss-seidel"],
)
def test_the_container_multigrid_iterates_like_one_mesh(smoother):
    """MG-preconditioned CG: same count on the container as on one mesh."""
    patches = _krylov_iterations(_container, smoother())
    one_mesh = _krylov_iterations(_single, smoother())
    # Block Jacobi measured 12 and 12 (13 and 14 on 3 levels, 17 and 19 at
    # 2 x 16 x 16 cells); block Gauss-Seidel 10 and 10 with the symmetric
    # V-cycle (2026-10-31; 10 and 11 before); the coarse levels differ only
    # by the interface.
    assert abs(patches - one_mesh) <= 2, (patches, one_mesh)
