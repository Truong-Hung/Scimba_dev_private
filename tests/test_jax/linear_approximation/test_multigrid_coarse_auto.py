"""``MG(coarse="auto")``, the default: the coarse solve chosen by size.

Dense LU on a small coarse level, the sparse LU above
``multigrid.DENSE_COARSE_BYTES`` where it is made in a jit (scimba-native on
the CPU), an error with the memory figure where it is not and the dense LU
would exceed ``DENSE_COARSE_LIMIT``. The thresholds are lowered by
monkeypatching (no large problem); the sparse cases skip without
scimba-native.
"""

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers import multigrid, sparse_direct
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov
from scimba_jax.linear_approximation.solvers.preconditioners import per_solve
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet
from scimba_jax.utils.functional_fields import ParametricField

NATIVE = sparse_direct.backend_of() == "ffi"
needs_native = pytest.mark.skipif(
    not (NATIVE and sparse_direct.platform() == "cpu"),
    reason="the sparse coarse LU in a jit needs scimba-native on the CPU",
)


def _one(x):
    return scimba.xp.ones(())


def _zero(x):
    return scimba.xp.zeros(1)


def _eye(x):
    return scimba.xp.eye(2)


def _scheme(n, neumann=False):
    """Q1 ``-Laplacian u (+ u) = 1``: Dirichlet, or pure Neumann (singular)."""
    form = EllipticWeakForm(dim=2, A=_eye, c=None if neumann else _one, f=_one)
    model = (
        AbstractPhysicalWeakModel.from_weak_form(form)
        if neumann
        else AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero)
    )
    space = lagrange_space(cartesian_mesh((n, n), quad_order=3), 1, by_logical=False)
    return EllipticFEscheme(model, space)


def _hierarchy(neumann=False):
    return build_hierarchy_structured(
        lambda cells: _scheme(cells[0], neumann), (8, 8), 2, coarse_blocks="galerkin"
    )


def _mg(hierarchy, **kw):
    return MG(hierarchy, DampedJacobiSmoother(0.6), nu_pre=1, nu_post=1, **kw)


def _coarse_rhs(hierarchy, mean_free=False):
    n = hierarchy.levels[0].n_dofs
    b = np.random.default_rng(0).standard_normal(n)
    return scimba.xp.asarray(b - b.mean() if mean_free else b)


def test_auto_is_the_default_and_dense_on_a_small_coarse_level():
    mg = _mg(_hierarchy())
    assert mg.coarse == "lu" and mg.coarse_request == "auto"


@needs_native
def test_auto_takes_the_sparse_lu_above_the_threshold(monkeypatch):
    """Lowered threshold: the sparse LU, the dense one's coarse solve to rounding."""
    hierarchy = _hierarchy()
    dense = _mg(hierarchy, coarse="lu")
    monkeypatch.setattr(multigrid, "DENSE_COARSE_BYTES", 0)
    sparse = _mg(hierarchy)
    assert sparse.coarse == "sparse"
    assert isinstance(sparse._factors, multigrid.BorderedSparseLU)
    b = _coarse_rhs(hierarchy)
    x, y = np.asarray(dense._coarse_solve(b)), np.asarray(sparse._coarse_solve(b))
    assert np.abs(x - y).max() < 1e-12 * np.abs(x).max()
    # the cycles made from it choose again (relinearise carries "auto")
    assert sparse.relinearise(scimba.xp.zeros(hierarchy.finest.n_dofs)).coarse == (
        "sparse"
    )


@needs_native
def test_a_singular_coarse_level_borders_the_sparse_lu():
    """``coarse_kernel="constants"``: the bordered sparse LU gives the lifted
    dense LU's solution on a mean-free right-hand side."""
    hierarchy = _hierarchy(neumann=True)
    dense = _mg(hierarchy, coarse="lu", coarse_kernel="constants")
    sparse = _mg(hierarchy, coarse="sparse", coarse_kernel="constants")
    assert sparse._factors.m == 1
    b = _coarse_rhs(hierarchy, mean_free=True)
    x, y = np.asarray(dense._coarse_solve(b)), np.asarray(sparse._coarse_solve(b))
    assert np.abs(x - y).max() < 1e-10 * np.abs(x).max()
    assert abs(y.mean()) < 1e-12 * np.abs(y).max()


def test_auto_without_the_sparse_lu_refuses_a_large_dense_one(monkeypatch):
    """No sparse LU and a dense one above the limit: an error with the memory."""
    hierarchy = _hierarchy()
    monkeypatch.setattr(multigrid, "DENSE_COARSE_BYTES", 0)
    monkeypatch.setattr(sparse_direct, "refreshable", lambda *a, **k: False)
    assert _mg(hierarchy).coarse == "lu"  # under the limit: dense, no error
    monkeypatch.setattr(multigrid, "DENSE_COARSE_LIMIT", 0)
    n = hierarchy.levels[0].n_dofs
    gb = multigrid.dense_coarse_bytes(n) / 2**30
    with pytest.raises(ValueError, match=f"{n} DOFs.*{gb:.1f} GB.*more multigrid"):
        _mg(hierarchy)
    # asked explicitly, the dense LU is built
    assert _mg(hierarchy, coarse="lu").coarse == "lu"


def _nonlinear_scheme(n_cells):
    mesh = cartesian_mesh(n_cells=tuple(n_cells), quad_order=4)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main",
        NLEllipticWeakForm(dim=2, A=_nonlinear_conductivity, f=_source),
    )
    model.add_boundary_condition("boundary", Dirichlet(_zero))
    return EllipticFEscheme(model, lagrange_space(mesh, 1, by_logical=False))


def _nonlinear_conductivity(x, u):
    return (1.0 + 10.0 * u * u) * scimba.xp.eye(2)


def _source(x):
    return 5.0 * scimba.xp.sin(scimba.xp.pi * x[0]) * scimba.xp.sin(scimba.xp.pi * x[1])


def _fas(hierarchy, **kw):
    smoother = DampedJacobiSmoother(0.6, nonlinear=True)
    return MG(hierarchy, smoother, fas=True, **kw)


def test_auto_keeps_a_small_fas_coarse_level_dense():
    mg = _fas(build_hierarchy_structured(_nonlinear_scheme, (6, 6), 2))
    assert mg.coarse == "lu" and mg._factors is None


@needs_native
@pytest.mark.parametrize("coarse_solver", [None, "chord"])
def test_auto_fas_coarse_newton_takes_the_sparse_lu(monkeypatch, coarse_solver):
    """Lowered threshold: the FAS coarse Newton (or chord) steps solved by the
    sparse LU refreshed in the jit, the same cycle as the dense LU's to
    rounding."""
    hierarchy = build_hierarchy_structured(_nonlinear_scheme, (6, 6), 2)
    dense = _fas(hierarchy, coarse_solver=coarse_solver)
    monkeypatch.setattr(multigrid, "DENSE_COARSE_BYTES", 0)
    sparse = _fas(hierarchy, coarse_solver=coarse_solver)
    assert sparse.coarse == "sparse"
    n = hierarchy.finest.n_dofs
    b = scimba.xp.zeros(n)
    x, y = dense.nested_start(b), sparse.nested_start(b)
    assert 0.05 < float(scimba.xp.abs(x).max()) < 1.0
    np.testing.assert_allclose(np.asarray(y), np.asarray(x), rtol=0, atol=1e-10)
    x, y = dense.fas_cycle(x, b), sparse.fas_cycle(x, b)
    np.testing.assert_allclose(np.asarray(y), np.asarray(x), rtol=0, atol=1e-10)


def test_fas_sparse_refuses_a_line_search_newton():
    from scimba_jax.linear_approximation.solvers.newton import NewtonSolver

    hierarchy = build_hierarchy_structured(_nonlinear_scheme, (6, 6), 2)
    with pytest.raises(ValueError, match="without line search"):
        _fas(
            hierarchy, coarse="sparse", coarse_solver=NewtonSolver(line_search="armijo")
        )


def _conductivity(params, x):
    return params[0] * scimba.xp.eye(2)


def _member(_shared, params):
    form = EllipticWeakForm(dim=2, A=ParametricField(_conductivity, params), f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero)
    space = lagrange_space(cartesian_mesh((8, 8), quad_order=3), 1, by_logical=False)
    return EllipticFEscheme(model, space)


@needs_native
def test_auto_sparse_coarse_batches_and_differentiates(monkeypatch):
    """A sparse coarse LU chosen by ``"auto"`` set up per member of a vmapped
    batch (``per_solve``): the loop of single solves, and a gradient in the
    parameters equal to the dense coarse LU's."""
    monkeypatch.setattr(multigrid, "DENSE_COARSE_BYTES", 0)
    params = scimba.xp.asarray([[1.0], [3.0]])

    def factory(n_cells):
        form = EllipticWeakForm(
            dim=2, A=ParametricField(_conductivity, params[0]), f=_one
        )
        model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero)
        space = lagrange_space(
            cartesian_mesh(n_cells, quad_order=3), 1, by_logical=False
        )
        return EllipticFEscheme(model, space)

    hierarchy = build_hierarchy_structured(factory, (8, 8), 2, coarse_blocks="galerkin")

    def solver(coarse):
        mg = MG(hierarchy, setup=False, coarse=coarse)
        return LinearKrylov(tol=1e-12, cg_solver="lax", preconditioner=per_solve(mg))

    def total(p, coarse):
        dofs, _ = EllipticFEscheme.solve_pure_batch(
            _member, None, p, solver=solver(coarse)
        )
        return scimba.xp.sum(dofs**2), dofs

    (value, dofs), grad = scimba.value_and_grad(total, has_aux=True)(params, "auto")
    for b in range(2):
        one, _ = EllipticFEscheme.solve_pure(
            _member(None, params[b]), solver=solver("auto")
        )
        np.testing.assert_allclose(
            np.asarray(dofs[b]).reshape(-1), np.asarray(one).reshape(-1), rtol=1e-10
        )
    (_, _), dense_grad = scimba.value_and_grad(total, has_aux=True)(params, "lu")
    np.testing.assert_allclose(np.asarray(grad), np.asarray(dense_grad), rtol=1e-8)


def _lid(x):
    on_lid = (x[1] > 1.0 - 1e-12) & (x[0] > 1e-12) & (x[0] < 1.0 - 1e-12)
    return scimba.xp.array([scimba.xp.where(on_lid, 1.0, 0.0), 0.0])


def _cavity(n_cells):
    """Q2/Q1 Navier-Stokes cavity at Re 10: the pressure defined up to a constant."""
    from scimba_jax.linear_approximation.basis.dof_map import LagrangeDofMap
    from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
        EllipticSaddleScheme,
    )
    from scimba_jax.physical_models.classical_weakform.navier_stokes_weak_form import (  # noqa: E501
        NavierStokesWeakForm,
    )

    mesh = cartesian_mesh(n_cells=tuple(n_cells), quad_order=4)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", NavierStokesWeakForm(dim=2, viscosity=scimba.xp.asarray(0.1))
    )
    model.add_boundary_condition("0/boundary", Dirichlet(_lid))

    def space(order, out_dim, kind):
        return lagrange_space(
            mesh, order, out_dim, kind, by_logical=False, dof_map=LagrangeDofMap
        )

    return EllipticSaddleScheme(model, [space(2, 2, "field"), space(1, 1, "scalar")])


@needs_native
def test_gauged_fas_coarse_newton_borders_the_sparse_lu(monkeypatch):
    """``GaugedNewtonSolver`` on the coarse cavity: its gauge borders the sparse
    LU of each Newton step, the dense bordered solve's iterate to rounding."""
    from scimba_jax.linear_approximation.solvers import GaugedNewtonSolver
    from scimba_jax.linear_approximation.solvers.schwarz import Schwarz
    from scimba_jax.linear_approximation.solvers.smoothers import (
        vanka_star_patches,
    )

    hierarchy = build_hierarchy_structured(
        _cavity, (4, 4), 2, coarse_blocks="rediscretised"
    )
    coarsest = hierarchy.levels[0]
    n_u = int(scimba.xp.size(coarsest.scheme.variables_list[0].dofsl))
    gauged = GaugedNewtonSolver(gauge=(n_u, coarsest.n_dofs), max_iter=10, tol=1e-10)

    def fas():
        smoother = Schwarz(patches=vanka_star_patches, nonlinear=True, omega=0.5)
        return MG(hierarchy, smoother, fas=True, coarse_solver=gauged)

    dense = fas()
    monkeypatch.setattr(multigrid, "DENSE_COARSE_BYTES", 0)
    sparse = fas()
    assert sparse.coarse == "sparse" and sparse._coarse_structure.m == 1
    b = scimba.xp.zeros(hierarchy.finest.n_dofs)
    x, y = np.asarray(dense.nested_start(b)), np.asarray(sparse.nested_start(b))
    assert np.abs(x).max() > 0.1
    np.testing.assert_allclose(y, x, rtol=0, atol=1e-10)


def test_auto_fas_without_the_sparse_lu_refuses_a_large_dense_jacobian(monkeypatch):
    hierarchy = build_hierarchy_structured(_nonlinear_scheme, (6, 6), 2)
    monkeypatch.setattr(multigrid, "DENSE_COARSE_BYTES", 0)
    monkeypatch.setattr(multigrid, "DENSE_COARSE_LIMIT", 0)
    monkeypatch.setattr(sparse_direct, "refreshable", lambda *a, **k: False)
    with pytest.raises(ValueError, match="GB"):
        _fas(hierarchy)
    assert _fas(hierarchy, coarse="lu").coarse == "lu"
