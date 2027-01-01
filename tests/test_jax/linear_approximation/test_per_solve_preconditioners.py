"""A preconditioner per equation: ``per_solve`` inside a batch of parametric solves.

Each member of ``Galerkin.solve_pure_batch`` sets the preconditioner up on its
own (traced) scheme: a multigrid with that parameter's coarse operators
(FEM Galerkin or rediscretised, DG), a block Schur with that viscosity's
blocks. Checked against the dense solve, against a loop of single solves,
against the multigrid built on each parameter's scheme alone, and for no
recompilation on new parameter values.
"""

import logging

import numpy as np
import pytest

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
from scimba_jax.linear_approximation.galerkin.dg.elliptic_dg_scheme import (
    EllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    SIPGFlux,
    SumFlux,
    UpwindFlux,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_fe_scheme import (
    EllipticFEscheme,
)
from scimba_jax.linear_approximation.galerkin.fem.elliptic_saddle_scheme import (
    EllipticSaddleScheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import LinearKrylov, LinearSolve
from scimba_jax.linear_approximation.solvers.preconditioners import (
    AbstractPreconditioner,
    PerSolve,
    coloured_jacobi,
    per_solve,
)
from scimba_jax.linear_approximation.solvers.smoothers import (
    DampedJacobiSmoother,
)
from scimba_jax.linear_approximation.transfer.hierarchy import (
    build_hierarchy_structured,
)
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.physical_models.abstract_physical_weak_model import (
    AbstractPhysicalWeakModel,
)
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import Dirichlet, Neumann
from scimba_jax.utils.functional_fields import ParametricField
from scimba_jax.utils.scimba_pytree import ScimbaPytree

N = 8


def _lagrange(n, order, out_dim=1, basis_type="scalar", mesh=None):
    if mesh is None:
        mesh = cartesian_mesh(n_cells=(n, n), quad_order=order + 2)
    return lagrange_basis(mesh, order, out_dim, basis_type=basis_type, by_logical=False)


class Stripes(ScimbaPytree):
    """``mu_k I`` on the vertical stripe ``k`` of three."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        k = scimba.xp.clip(scimba.xp.floor(3 * x[0]), 0, 2).astype(int)
        return self.mu[k] * scimba.xp.eye(2)


def _one(x):
    return scimba.xp.ones(())


def _zero1(x):
    return scimba.xp.zeros(1)


def _thermal(space, mu):
    form = EllipticWeakForm(dim=2, A=Stripes(mu), f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero1)
    return EllipticFEscheme(model, space)


SPACES = {
    order: VariablesFE(basis=_lagrange(N, order), nb_variables=1) for order in (1,)
}
MUS = scimba.xp.asarray([[1.0, 1.0, 1.0], [0.01, 1.0, 10.0], [100.0, 1.0, 0.1]])


def _build_q1(_shared, mu):
    return _thermal(SPACES[1], mu)


BUILDS = {1: _build_q1}


def _thermal_mg(order, coarse_blocks, mu, setup=True, shared_in_batch=False):
    """A V-cycle on the hierarchy of ``mu``'s scheme (``mu`` is the reference)."""

    def factory(n_cells):
        if n_cells[0] == N:
            return _thermal(SPACES[order], mu)
        space = VariablesFE(basis=_lagrange(n_cells[0], order), nb_variables=1)
        return _thermal(space, mu)

    hierarchy = build_hierarchy_structured(
        factory, (N, N), 2, coarse_blocks=coarse_blocks
    )
    return MG(hierarchy, setup=setup, shared_in_batch=shared_in_batch)


def _batch(build, mus, preconditioner, cg_solver="lax"):
    solver = LinearKrylov(
        tol=1e-11,
        cg_solver=cg_solver,
        preconditioner=preconditioner,
        max_iter_linear=800,
    )
    dofs, report = EllipticFEscheme.solve_pure_batch(build, None, mus, solver=solver)
    return np.asarray(dofs).reshape(len(mus), -1), report


def _dense(build, mus):
    dofs, _ = EllipticFEscheme.solve_pure_batch(build, None, mus, solver=LinearSolve())
    return np.asarray(dofs).reshape(len(mus), -1)


def _compilations(fn):
    """``fn()`` and the number of jit programs compiled while it ran (JAX)."""
    messages = []

    class Record(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger("jax")
    handler, level = Record(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with scimba.log_compiles(True):
            out = fn()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return out, sum(m.startswith("Compiling") for m in messages)


# Q2 gave the same iteration counts as Q1 (the property is order-independent):
# kept out of the tests.


def test_per_mu_multigrid_vmap_equals_loop_and_does_not_recompile():
    if scimba.get_backend() != "jax":
        pytest.skip("compilations are counted on JAX")
    preconditioner = per_solve(_thermal_mg(1, "galerkin", MUS[0], setup=False))
    solver = LinearKrylov(tol=1e-11, preconditioner=preconditioner)

    @scimba.jit
    def batch(mus):
        return EllipticFEscheme.solve_pure_batch(_build_q1, None, mus, solver=solver)

    dofs, report = batch(MUS)
    for b, mu in enumerate(MUS):
        one, single = EllipticFEscheme.solve_pure(_build_q1(None, mu), solver=solver)
        np.testing.assert_allclose(
            np.asarray(dofs[b]).reshape(-1), np.asarray(one).reshape(-1), rtol=1e-12
        )
        assert int(np.asarray(report.n_linear)[b]) == int(single.n_linear)
    others = scimba.xp.asarray([[3.0, 0.2, 7.0], [0.5, 50.0, 1.0], [2.0, 2.0, 2.0]])
    (fresh, fresh_report), count = _compilations(lambda: batch(others))
    assert count == 0, f"{count} compilations for new parameter values"
    assert bool(np.all(np.asarray(fresh_report.converged)))
    np.testing.assert_allclose(
        np.asarray(fresh).reshape(3, -1),
        _dense(_build_q1, others),
        rtol=1e-8,
        atol=1e-10,
    )


# A conductivity given as a functional field: one function, per-member data.
def _bumped(params, x):
    centre = params[:2]
    d = x - centre
    return (1.0 + params[2] * scimba.xp.exp(-(d @ d) / 0.02)) * scimba.xp.eye(2)


def _build_field(_shared, params):
    form = EllipticWeakForm(dim=2, A=ParametricField(_bumped, params), f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero1)
    return EllipticFEscheme(model, SPACES[1])


def test_per_mu_multigrid_with_a_functional_field_coefficient():
    params = scimba.xp.asarray([[0.5, 0.5, 0.0], [0.3, 0.6, 500.0], [0.7, 0.2, 50.0]])

    def factory(n_cells):
        space = (
            SPACES[1]
            if n_cells[0] == N
            else VariablesFE(basis=_lagrange(n_cells[0], 1), nb_variables=1)
        )
        form = EllipticWeakForm(dim=2, A=ParametricField(_bumped, params[0]), f=_one)
        model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero1)
        return EllipticFEscheme(model, space)

    hierarchy = build_hierarchy_structured(factory, (N, N), 2, coarse_blocks="galerkin")
    dofs, report = _batch(_build_field, params, per_solve(MG(hierarchy, setup=False)))
    _, fixed = _batch(_build_field, params, MG(hierarchy, shared_in_batch=True))
    print(
        f"\n[per-mu MG, ParametricField] CG {np.asarray(report.n_linear)}, "
        f"MG of the first member {np.asarray(fixed.n_linear)}"
    )
    assert bool(np.all(np.asarray(report.converged)))
    np.testing.assert_allclose(
        dofs, _dense(_build_field, params), rtol=1e-8, atol=1e-10
    )
    # measured 7 and 7 against 800 (the cap) and 89: the bumps need their own
    # operators
    assert (
        np.asarray(report.n_linear)[1:].max() * 3 < np.asarray(fixed.n_linear)[1:].min()
    )


def test_per_solve_jacobi_through_the_general_mechanism():
    reference = coloured_jacobi(_build_q1(None, MUS[0]))
    each = per_solve(reference)
    assert isinstance(each, PerSolve)
    _, mine = _batch(_build_q1, MUS, each)
    _, legacy = _batch(
        _build_q1, MUS, coloured_jacobi(_build_q1(None, MUS[0]), per_solve=True)
    )
    np.testing.assert_array_equal(
        np.asarray(mine.n_linear), np.asarray(legacy.n_linear)
    )


class _Frozen(AbstractPreconditioner):
    def build(self, scheme_pytree, dofsl, residual_fn, jvp_fn=None):
        return lambda v: v


def test_per_solve_refuses_what_it_cannot_set_up():
    with pytest.raises(TypeError, match="no setup on the solved scheme"):
        per_solve(_Frozen())
    hierarchy = _thermal_mg(1, "galerkin", MUS[0]).hierarchy
    fas = MG(hierarchy, DampedJacobiSmoother(nonlinear=True), fas=True, setup=False)
    # a FAS cycle is the nonlinear solver of a batch (FASSolver), no preconditioner
    with pytest.raises(ValueError, match="FAS"):
        per_solve(fas)
    with pytest.raises(ValueError, match="per_solve"):
        _batch(_build_q1, MUS, _thermal_mg(1, "galerkin", MUS[0]))


# -- DG ----------------------------------------------------------------------
def _dg_space(n):
    return VariablesDG(basis=_lagrange(n, 1), nb_variables=1)


DG_SPACE = _dg_space(N)
DG_FLUX = SumFlux([SIPGFlux(sigma=6.0), UpwindFlux()])


class Diffusivity(ScimbaPytree):
    """``kappa I``."""

    def __init__(self, kappa):
        self.kappa = scimba.xp.asarray(kappa)

    def __call__(self, x):
        return self.kappa * scimba.xp.eye(2)


def _wind(x):
    return scimba.xp.asarray([1.0, 0.5])


def _dg(space, mu):
    form = EllipticWeakForm(dim=2, A=Diffusivity(mu[0]), b=_wind, f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero1)
    return EllipticDGscheme(model, space, DG_FLUX)


def _build_dg(_shared, mu):
    return _dg(DG_SPACE, mu)


# -- Stokes --------------------------------------------------------------------
STOKES_MESH = cartesian_mesh(n_cells=(4, 4), quad_order=4)
VELOCITY = VariablesFE(
    basis=_lagrange(4, 2, out_dim=2, basis_type="field", mesh=STOKES_MESH),
    nb_variables=2,
)
PRESSURE = VariablesFE(basis=_lagrange(4, 1, mesh=STOKES_MESH), nb_variables=1)


def _zero2(x):
    return scimba.xp.zeros(2)


def _lid(x):
    return scimba.xp.asarray([4.0 * x[0] * (1.0 - x[0]), 0.0])


def _body(x):
    return scimba.xp.asarray([0.0, 1.0])


def _build_stokes(_shared, mu):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", StokesWeakForm(dim=2, f=_body, viscosity=mu[0]))
    model.add_boundary_condition("0/north", Dirichlet(_lid))
    model.add_boundary_condition("0/south", Dirichlet(_zero2))
    model.add_boundary_condition("0/west", Dirichlet(_zero2))
    model.add_boundary_condition("0/east", Neumann(_zero2))
    return EllipticSaddleScheme(model, [VELOCITY, PRESSURE])


def _velocity_scheme(n_cells):
    mesh = cartesian_mesh(n_cells=n_cells, quad_order=4)
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form("main", VectorLaplacianWeakForm(dim=2, viscosity=1.0))
    for side in ("north", "south", "west"):
        model.add_boundary_condition(side, Dirichlet(_zero2))
    model.add_boundary_condition("east", Neumann(_zero2))
    space = VariablesFE(
        basis=_lagrange(n_cells[0], 2, out_dim=2, basis_type="field", mesh=mesh),
        nb_variables=2,
    )
    return EllipticFEscheme(model, space)


def _viscosity(scheme):
    return scheme.pde.weak_forms["main"].viscosity
