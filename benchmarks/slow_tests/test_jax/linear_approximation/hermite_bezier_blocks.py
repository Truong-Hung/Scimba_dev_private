"""Slow runs moved from tests/test_jax/linear_approximation/test_hermite_bezier_blocks.py (end-to-end versions of unit tests); run by hand, not by pytest."""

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

from test_jax.linear_approximation.test_hermite_bezier_blocks import (DampedJacobiSmoother, GeometricCoarse, LinearKrylov, LinearSolve, MG, Schwarz, Subdomains, _FOUR, _container, _rough, _zero, build_hierarchy_structured, cg_lax, np, xp)  # noqa: F401



def bench_multigrid_and_schwarz_on_the_container():
    """Galerkin MG through the per-patch HB transfers preconditions CG; Schwarz
    on the patches (overlap 1, geometric coarse space) gives the direct
    solution."""
    hierarchy = build_hierarchy_structured(
        lambda n: _container(_FOUR, n[0], _zero, _rough), (4,), 2
    )
    mg = MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)
    fine = hierarchy.finest
    b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
    u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=mg.build())
    assert float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b)) < 1e-7
    assert int(n_iter) <= 25  # measured 17 on 2 levels

    rule = Subdomains(overlap=1)
    coarse = GeometricCoarse(_container(_FOUR, 1, _zero, _rough))
    preconditioner = Schwarz(patches=rule, combine="additive", coarse=coarse)
    container = _container(_FOUR, 4, _zero, _rough)
    _, report = container.solve(
        solver=LinearKrylov(tol=1e-10, cg_solver="lax", preconditioner=preconditioner),
        return_report=True,
    )
    assert int(report.n_linear) < 30  # measured 13 (16 without the coarse space)
    flat = np.asarray(container.gather_global())
    direct = _container(_FOUR, 4, _zero, _rough)
    direct.solve(solver=LinearSolve())
    expected = np.asarray(direct.gather_global())
    assert np.max(np.abs(flat - expected)) < 1e-7 * np.max(np.abs(expected))
