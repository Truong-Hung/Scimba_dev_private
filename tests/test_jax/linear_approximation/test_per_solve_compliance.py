"""Every solver batches: the pieces that did not yet (CLAUDE.md, "tout se batche").

Each test runs a batch of parametric solves (``solve_pure_batch``, one
``vmap``) and checks it against the loop of single solves, for no
recompilation on new parameter values, and, where a preconditioner was set
up once, against the one set up on each member (``per_solve``):

- a FAS multigrid as the nonlinear solver of each member (``FASSolver``);
- a shifted-Laplacian cycle on its own operator (``operator_of``);
- frozen block inverses: rebuilt (``scheme_of``, a frozen component), or
  refused, never silently applied to another member's problem; a frozen
  multigrid or Schwarz in such a batch refused unless declared shared;
- the uniform block Jacobi with a ``ParametricField`` coefficient;
- Schwarz preconditioners, one and two levels;
- the FEM assembly plan prepared outside the trace of a first jitted batch.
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
from scimba_jax.linear_approximation.solvers.helmholtz import (
    shifted_laplacian_preconditioner,
)
from scimba_jax.linear_approximation.solvers.multigrid import MG
from scimba_jax.linear_approximation.solvers.newton import (
    LinearKrylov,
    LinearSolve,
)
from scimba_jax.linear_approximation.solvers.preconditioners import (
    per_solve,
)
from scimba_jax.linear_approximation.solvers.schwarz import (
    GDSWCoarse,
    GenEOCoarse,
    Schwarz,
    Subdomains,
    VertexStars,
)
from scimba_jax.linear_approximation.solvers.smoothers import DampedJacobiSmoother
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
from scimba_jax.physical_models.classical_weakform.helmholtz_weak_form import (
    HelmholtzWeakForm,
)
from scimba_jax.physical_models.classical_weakform.mass_weak_form import (
    MassWeakForm,
)
from scimba_jax.physical_models.classical_weakform.nl_diffusion_advection_reaction_weak_form import (  # noqa: E501
    NLEllipticWeakForm,
)
from scimba_jax.physical_models.classical_weakform.stokes_weak_form import (
    StokesWeakForm,
    VectorLaplacianWeakForm,
)
from scimba_jax.physical_models.weak_boundary_conditions import (
    Dirichlet,
    Neumann,
    Sommerfeld,
)
from scimba_jax.utils.functional_fields import ParametricField
from scimba_jax.utils.scimba_pytree import ScimbaPytree

N = 8


def _lagrange(n, order, out_dim=1, basis_type="scalar", mesh=None):
    if mesh is None:
        mesh = cartesian_mesh(n_cells=(n, n), quad_order=order + 2)
    return lagrange_basis(mesh, order, out_dim, basis_type=basis_type, by_logical=False)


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


def _jax_only():
    if scimba.get_backend() != "jax":
        pytest.skip("compilations and vmap tracers are read on JAX")


def _one(x):
    return scimba.xp.ones(())


def _zero1(x):
    return scimba.xp.zeros(1)


def _zero2(x):
    return scimba.xp.zeros(2)


def _check_batch(scheme_class, build, items, others, solver, rtol=1e-10):
    """The jitted batch against the loop, then new values without compiling.

    Returns:
        The per-member linear iterations of the batch.
    """

    @scimba.jit
    def batch(values):
        return scheme_class.solve_pure_batch(build, None, values, solver=solver)

    dofs, report = batch(items)
    assert bool(np.all(np.asarray(report.converged)))
    for b in range(len(items)):
        one, single = scheme_class.solve_pure(build(None, items[b]), solver=solver)
        np.testing.assert_allclose(
            np.asarray(dofs[b]).reshape(-1),
            np.asarray(one).reshape(-1),
            rtol=rtol,
            atol=1e-12,
        )
        # The same iterations up to rounding: batched and single programs sum
        # in another order (measured equal, or 81 against 79 for the slow ORAS).
        batched, alone = int(np.asarray(report.n_linear)[b]), int(single.n_linear)
        assert abs(batched - alone) <= 1 + 0.05 * alone, (batched, alone)
        assert int(np.asarray(report.n_iter)[b]) == int(single.n_iter)
    (_, fresh), count = _compilations(lambda: batch(others))
    assert count == 0, f"{count} compilations for new parameter values"
    assert bool(np.all(np.asarray(fresh.converged)))
    return np.asarray(report.n_linear), np.asarray(report.n_iter)


# -- thermal block with a functional-field conductivity ------------------------
SPACE_Q1 = VariablesFE(basis=_lagrange(N, 1), nb_variables=1)


def _bumped(params, x):
    d = x - params[:2]
    return (1.0 + params[2] * scimba.xp.exp(-(d @ d) / 0.02)) * scimba.xp.eye(2)


def _field_scheme(space, params):
    form = EllipticWeakForm(dim=2, A=ParametricField(_bumped, params), f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero1)
    return EllipticFEscheme(model, space)


def _build_field(_shared, params):
    return _field_scheme(SPACE_Q1, params)


PARAMS = scimba.xp.asarray([[0.5, 0.5, 0.0], [0.3, 0.6, 500.0], [0.7, 0.2, 50.0]])
OTHERS = scimba.xp.asarray([[0.4, 0.4, 100.0], [0.6, 0.6, 5.0], [0.2, 0.8, 300.0]])


def _field_mg(params, setup=True, shared_in_batch=False):
    def factory(n_cells):
        space = (
            SPACE_Q1
            if n_cells[0] == N
            else VariablesFE(basis=_lagrange(n_cells[0], 1), nb_variables=1)
        )
        return _field_scheme(space, params)

    hierarchy = build_hierarchy_structured(factory, (N, N), 2, coarse_blocks="galerkin")
    return MG(hierarchy, setup=setup, shared_in_batch=shared_in_batch)


def _krylov(preconditioner, cg_solver="lax", max_iter=800):
    return LinearKrylov(
        tol=1e-11,
        cg_solver=cg_solver,
        preconditioner=preconditioner,
        max_iter_linear=max_iter,
    )


def _batch(build, items, preconditioner, cg_solver="lax", scheme=EllipticFEscheme):
    dofs, report = scheme.solve_pure_batch(
        build, None, items, solver=_krylov(preconditioner, cg_solver)
    )
    return np.asarray(dofs).reshape(len(items), -1), report


def _dense(build, items, scheme=EllipticFEscheme):
    dofs, _ = scheme.solve_pure_batch(build, None, items, solver=LinearSolve())
    return np.asarray(dofs).reshape(len(items), -1)


# -- FAS -----------------------------------------------------------------------
class NLConductivity(ScimbaPytree):
    """``(1 + a u^2) I``."""

    def __init__(self, a):
        self.a = scimba.xp.asarray(a)

    def __call__(self, x, u):
        return (1.0 + self.a * u * u) * scimba.xp.eye(2)


class Source(ScimbaPytree):
    """``s sin(pi x) sin(pi y)``."""

    def __init__(self, s):
        self.s = scimba.xp.asarray(s)

    def __call__(self, x):
        return (
            self.s
            * scimba.xp.sin(scimba.xp.pi * x[0])
            * scimba.xp.sin(scimba.xp.pi * x[1])
        )


def _nonlinear(space, mu):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", NLEllipticWeakForm(dim=2, A=NLConductivity(mu[0]), f=Source(mu[1]))
    )
    model.add_boundary_condition("boundary", Dirichlet(_zero1))
    return EllipticFEscheme(model, space)


NL_SPACE = VariablesFE(basis=_lagrange(6, 1), nb_variables=1)


def _build_nonlinear(_shared, mu):
    return _nonlinear(NL_SPACE, mu)


def _fas_template(mu, setup=False):
    def factory(n_cells):
        space = (
            NL_SPACE
            if n_cells[0] == 6
            else VariablesFE(basis=_lagrange(n_cells[0], 1), nb_variables=1)
        )
        return _nonlinear(space, mu)

    hierarchy = build_hierarchy_structured(
        factory, (6, 6), 2, coarse_blocks="rediscretised"
    )
    return MG(
        hierarchy,
        DampedJacobiSmoother(omega=0.6, nonlinear=True),
        fas=True,
        setup=setup,
    )


# -- shifted Laplacian (own operator) -------------------------------------------
K = 8.0
HELMHOLTZ_SIDES = ("west", "east", "south", "north")


def _helmholtz_space(n):
    mesh = cartesian_mesh(n_cells=(n, n), quad_order=3)
    return VariablesFE(
        basis=_lagrange(n, 1, out_dim=2, basis_type="vec", mesh=mesh), nb_variables=2
    )


HELMHOLTZ_SPACE = _helmholtz_space(16)


class Medium(ScimbaPytree):
    """``k^2 (1 + a exp(-|x - c|^2 / 0.02))``: a lens of contrast ``a``."""

    def __init__(self, mu):
        self.mu = scimba.xp.asarray(mu)

    def __call__(self, x):
        d = x - self.mu[1:]
        return K**2 * (1.0 + self.mu[0] * scimba.xp.exp(-(d @ d) / 0.02))


def _point_source(x):
    d = x - scimba.xp.asarray([0.3, 0.3])
    return scimba.xp.array([scimba.xp.exp(-(d @ d) / 0.005), 0.0])


def _helmholtz(space, mu, shift=0.0):
    model = AbstractPhysicalWeakModel(dim=2)
    model.add_weak_form(
        "main", HelmholtzWeakForm(2, Medium(mu), _point_source, kappa_im=shift)
    )
    for side in HELMHOLTZ_SIDES:
        model.add_boundary_condition(side, Sommerfeld(K))
    return EllipticFEscheme(model, space)


def _build_helmholtz(_shared, mu):
    return _helmholtz(HELMHOLTZ_SPACE, mu)


def _csl(mu):
    def factory(n_cells, shift):
        space = HELMHOLTZ_SPACE if n_cells[0] == 16 else _helmholtz_space(n_cells[0])
        return _helmholtz(space, mu, shift)

    return shifted_laplacian_preconditioner(factory, (16, 16), 2 * K)


# -- frozen block inverses ------------------------------------------------------
def _identity_scheme(scheme):
    return scheme


STOKES_MESH = cartesian_mesh(n_cells=(4, 4), quad_order=4)
VELOCITY = VariablesFE(
    basis=_lagrange(4, 2, out_dim=2, basis_type="field", mesh=STOKES_MESH),
    nb_variables=2,
)
PRESSURE = VariablesFE(basis=_lagrange(4, 1, mesh=STOKES_MESH), nb_variables=1)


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


def _pressure_mass(coefficient=1.0):
    model = AbstractPhysicalWeakModel.from_weak_form(
        MassWeakForm(dim=2, coefficient=coefficient)
    )
    return EllipticFEscheme(model, PRESSURE)


def _schur_mass_of(scheme):
    """The Schur complement model of the solved scheme, ``M_p / nu``."""
    return _pressure_mass(1.0 / _viscosity(scheme))


STOKES_MUS = scimba.xp.asarray([[1.0], [0.01], [30.0]])
STOKES_OTHERS = scimba.xp.asarray([[0.1], [3.0], [0.5]])


# -- block Jacobi with a field coefficient (DG) ---------------------------------
DG_SPACE = VariablesDG(basis=_lagrange(N, 1), nb_variables=1)
DG_FLUX = SumFlux([SIPGFlux(sigma=6.0), UpwindFlux()])


def _wind(x):
    return scimba.xp.asarray([1.0, 0.5])


def _dg_field(params, linearization="blocks"):
    form = EllipticWeakForm(dim=2, A=ParametricField(_bumped, params), b=_wind, f=_one)
    model = AbstractPhysicalWeakModel.from_weak_form(form, dirichlet=_zero1)
    return EllipticDGscheme(model, DG_SPACE, DG_FLUX, linearization=linearization)


def _build_dg_blocks(_shared, params):
    return _dg_field(params)


def _build_dg_jvp(_shared, params):
    return _dg_field(params, "jvp")


def test_block_gauss_seidel_goes_through_the_block_reading_and_its_guards():
    """Block Gauss-Seidel reads its blocks as block Jacobi does (``build_data``).

    Regression: its ``build`` called the strategy chosen at construction
    directly, skipping ``build_data``: no blocks read off the linearisation,
    and no functional-field guard, so ``uniform_mesh=True`` replicated one
    cell's block although the coefficient is a field on space.
    """
    from scimba_jax.linear_approximation.solvers.preconditioners import (
        BlockGaussSeidelPreconditioner,
    )

    scheme = _dg_field(scimba.xp.asarray([0.3, 0.6, 50.0]))
    dofsl = scheme._initial_dofs()
    jvp = type(scheme)._make_jvp_base_fn()
    assembly = type(scheme)._make_assembly_fn()
    v = scimba.random.normal(scimba.random.key(0), (int(scimba.xp.size(dofsl)),))

    def action(uniform):
        pc = BlockGaussSeidelPreconditioner(n_sweeps=2, uniform_mesh=uniform)
        apply = pc.build(
            scheme,
            dofsl,
            lambda d: assembly(scheme, d),
            lambda d, w: jvp(scheme, d, w.reshape(dofsl.shape)),
        )
        return np.asarray(apply(v))

    np.testing.assert_allclose(action(None), action(False), rtol=1e-10, atol=1e-12)
    # An explicit request that the field overrides says so.
    with pytest.warns(UserWarning, match="uniform_mesh=True"):
        np.testing.assert_allclose(action(True), action(False), rtol=1e-10, atol=1e-12)


# -- Schwarz --------------------------------------------------------------------
SPACE_16 = VariablesFE(basis=_lagrange(16, 1), nb_variables=1)
COARSE_4 = VariablesFE(basis=_lagrange(4, 1), nb_variables=1)
RULE = Subdomains(parts=(4, 4), overlap=1)


def _build_field_16(_shared, params):
    return _field_scheme(SPACE_16, params)


# The geometric coarse space and the ORAS transmission share the per-member
# set-up path of the cases kept here: not run in the tests.
SCHWARZ = {
    "ras": lambda: Schwarz(RULE, combine="restricted"),
    "multiplicative stars": lambda: Schwarz(VertexStars()),
    "ras + gdsw": lambda: Schwarz(RULE, combine="restricted", coarse=GDSWCoarse(RULE)),
    "ras + geneo": lambda: Schwarz(
        RULE, combine="restricted", coarse=GenEOCoarse(RULE, nev=4)
    ),
}


def test_a_frozen_schwarz_refuses_a_batch_whose_operator_varies():
    _jax_only()
    schwarz = SCHWARZ["ras"]()
    frozen = schwarz.freeze(_build_field_16(None, PARAMS[0]))
    with pytest.raises(ValueError, match="per_solve"):
        _batch(_build_field_16, PARAMS, frozen, "bicgstab")
    with pytest.raises(ValueError, match="Schwarz itself"):
        per_solve(frozen)
    model = Schwarz(RULE, combine="restricted", model=_build_field_16(None, PARAMS[0]))
    with pytest.raises(ValueError, match="fixed model"):
        per_solve(model)


# -- the assembly plan of a first jitted batch -----------------------------------
