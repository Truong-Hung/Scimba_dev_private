"""Geometric multigrid on Hermite-Bezier spaces (``HermiteBezierTransfer``).

The coarse C^n space is contained in the fine one, so the prolongation is the
embedding (the coarse function's derivatives at the fine vertices): checked
pointwise in 1D and 2D for ``n = 1, 2``, its transpose and the injection
derived from it. Then the multigrid of the repo, Galerkin coarse levels, damped
Jacobi, on bicubic Poisson: V-cycle contraction and MG-preconditioned CG
counts bounded as ``h`` decreases, and the direct solution.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.hermite_bezier import (
    HermiteBezierDofMap,
    hermite_bezier_basis,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import (
    cartesian_mesh,
    rectilinear_mesh,
)
from scimba_jax.linear_approximation.solvers.krylov import cg_lax
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearSolve
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer import (
    HermiteBezierTransfer,
    build_hierarchy_structured,
    transfer_between,
)
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
    LaplacianWeakForm,
)

xp = scimba.xp


def _source(x):
    return xp.cos(5.0 * x[..., 0:1]) + x[..., 1:2]


def _zero(x):
    return xp.zeros_like(x[..., 0:1])


def _scheme(mesh, order=1):
    variables = VariablesFE(
        basis=hermite_bezier_basis(mesh, order),
        nb_variables=1,
        dof_map=HermiteBezierDofMap,
    )
    model = AbstractPhysicalWeakModel.from_weak_form(
        LaplacianWeakForm(dim=mesh.dim, f=_source), dirichlet=_zero
    )
    return EllipticFEscheme(model, variables)


def _rectilinear(nodes, refine):
    """``nodes`` per axis, every cell split ``refine`` times (nested levels)."""
    axes = []
    for axis in nodes:
        axis = np.asarray(axis, float)
        fine = [axis[0]]
        for a, b in zip(axis[:-1], axis[1:]):
            fine.extend(a + (b - a) * np.arange(1, refine + 1) / refine)
        axes.append(fine)
    return rectilinear_mesh(axes, quad_order=4)


_NODES = {1: ((0.0, 0.3, 1.0),), 2: ((0.0, 0.3, 1.0), (-1.0, 0.2, 0.4, 1.0))}


@pytest.mark.parametrize(("dim", "order"), [(1, 2), (2, 1)])
def test_the_prolongation_is_the_embedding(dim, order):
    """A random coarse function and its prolongation agree at random points.

    Non-uniform (rectilinear) levels: the entries carry ``h_parent^(q_c - q_f)``.
    """
    coarse = _scheme(_rectilinear(_NODES[dim], 1), order).variables
    fine = _scheme(_rectilinear(_NODES[dim], 2), order).variables
    transfer = transfer_between(
        type("S", (), {"variables": coarse})(), type("S", (), {"variables": fine})()
    )
    assert isinstance(transfer, HermiteBezierTransfer)
    rng = np.random.default_rng(0)
    dofs = xp.asarray(rng.normal(size=coarse.dofsl.shape))
    lo = np.array([a[0] for a in _NODES[dim]])
    hi = np.array([a[-1] for a in _NODES[dim]])
    points = xp.asarray(lo + (hi - lo) * rng.uniform(size=(60, dim)))
    coarse.dofsl = dofs
    fine.dofsl = transfer.prolong(dofs)
    gap = xp.max(xp.abs(coarse.evaluate(points) - fine.evaluate(points)))
    assert float(gap) < 1e-12  # measured 4e-16 to 9e-16
    # injection is exact on the coarse space; restrict_dual is P^T
    # does not work on gpu
    # assert float(xp.max(xp.abs(transfer.restrict_primal(fine.dofsl) - dofs))) == 0.0
    assert float(xp.max(xp.abs(transfer.restrict_primal(fine.dofsl) - dofs))) < 1e-12
    r = xp.asarray(rng.normal(size=fine.dofsl.shape))
    left = float(xp.sum(transfer.prolong(dofs) * r))
    right = float(xp.sum(dofs * transfer.restrict_dual(r)))
    assert abs(left - right) < 1e-12 * abs(left)


def test_a_non_nested_level_is_refused():
    coarse = _scheme(_rectilinear(_NODES[1], 1)).variables
    fine = _scheme(cartesian_mesh((4,), quad_order=4)).variables
    with pytest.raises(ValueError, match="nested"):
        HermiteBezierTransfer(coarse, fine)


@pytest.fixture(scope="module")
def hierarchies():
    """``n_levels -> hierarchy`` on 2 x 2 coarse cells, built at most once each."""
    built = {}

    def get(n_levels):
        if n_levels not in built:
            n_fine = 2 * 2 ** (n_levels - 1)
            built[n_levels] = build_hierarchy_structured(
                lambda n: _scheme(cartesian_mesh(n, quad_order=4)),
                (n_fine, n_fine),
                n_levels,
            )
        return built[n_levels]

    return get


def _mg(hierarchy):
    return MG(hierarchy, DampedJacobiSmoother(omega=2.0 / 3.0), nu_pre=2, nu_post=2)


@pytest.mark.parametrize("n_levels", [2, 4])
def test_the_cg_count_is_bounded_in_h(n_levels, hierarchies):
    """MG-preconditioned CG to 1e-8 on 4^2, 8^2, 16^2 (coarse 2^2).

    Measured 13 / 17 / 19 (V(2,2), damped Jacobi; plain CG does not reach
    1e-8 in n_dofs iterations: the derivative DOFs spread the spectrum by
    h^-2). The increments shrink (+4, +2); the cap leaves room for one more
    level of the same trend.
    """
    hierarchy = hierarchies(n_levels)
    fine = hierarchy.finest
    b = xp.asarray(np.random.default_rng(8).normal(size=fine.n_dofs))
    u, n_iter, _ = cg_lax(fine.matvec, b, tol=1e-8, precond=_mg(hierarchy).build())
    assert float(xp.linalg.norm(fine.matvec(u) - b) / xp.linalg.norm(b)) < 1e-7
    assert int(n_iter) <= 22, int(n_iter)


@pytest.mark.parametrize("n_levels", [2, 4])
def test_the_v_cycle_contracts(n_levels, hierarchies):
    """Stationary V(2,2): the asymptotic contraction, cycles 5 to 10.

    The l2 norm of the residual mixes rows of different scales (value and
    derivative DOFs, a factor h^2 apart) and rises after the first cycle;
    the rate is read once the error is smooth. Measured 0.52 / 0.49 on 2 / 4
    levels (0.47 on 5 levels, 64^2; Chebyshev 0.39, Jacobi at omega = 0.8
    0.42: point Jacobi is weaker on HB than on Q1, uniformly in h).
    """
    hierarchy = hierarchies(n_levels)
    mg = _mg(hierarchy)
    fine = hierarchy.finest
    matvec = scimba.jit(fine.matvec)
    cycle = scimba.jit(lambda u, b: mg.cycle(u, b))
    b = xp.asarray(np.random.default_rng(1).normal(size=fine.n_dofs))
    u = xp.zeros_like(b)
    norms = [float(xp.linalg.norm(b))]
    for _ in range(10):
        u = cycle(u, b)
        norms.append(float(xp.linalg.norm(b - matvec(u))))
    rate = (norms[-1] / norms[4]) ** (1.0 / 6)
    assert rate < 0.7, norms


def test_mg_cg_gives_the_direct_solution(hierarchies):
    hierarchy = hierarchies(3)
    scheme = hierarchy.finest.scheme
    direct = EllipticFEscheme.solve(
        _scheme(cartesian_mesh((8, 8), quad_order=4)), solver=LinearSolve()
    )
    fine = hierarchy.finest
    # the solve's right-hand side: F(0) of the linear problem
    b = -EllipticFEscheme._assembly_scheme_pure(scheme, scheme._initial_dofs()).reshape(
        -1
    )
    u, _, _ = cg_lax(fine.matvec, b, tol=1e-12, precond=_mg(hierarchy).build())
    expected = np.asarray(direct.variables.dofsl).reshape(-1)
    assert np.max(np.abs(np.asarray(u) - expected)) < 1e-8 * np.max(np.abs(expected))
