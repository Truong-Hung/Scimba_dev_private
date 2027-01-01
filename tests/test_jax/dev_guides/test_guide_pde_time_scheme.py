# ruff: noqa: E402
"""Worked examples of ``doc_dev/guide_pde_time_scheme.html``.

Three levels of "a new PDE time scheme":

1. a new Butcher tableau (Ralston, a 2-stage SDIRK), which every tableau-driven
   scheme (``TimeDiscreteFEscheme``, ``TimeDiscreteDGscheme``, ``DiscretePINN``)
   takes without a line of scheme code;
2. a new classical time scheme class, ``DenseHeatScheme``: the three hooks of
   ``AbstractTimeDiscreteLinearSolver`` on a dense semi-discrete heat equation
   ``M u' + K u = b(t)``;
3. a new neural time scheme class, ``MinimalImplicitEulerPINN``: the contract of
   ``AbstractTimeDiscreteNonlinearSolver`` with one ``Projector`` per step.

The code between ``# --8<-- name`` and ``# --8<-- end`` is shown verbatim in
the guide.
"""

from __future__ import annotations

import numpy as np
import pytest

import scimba

if scimba.get_backend() == "jax":
    import jax

    jax.config.update("jax_enable_x64", True)

# --8<-- tableaux
from scimba_jax.time_discrete.butcher_tableau import ButcherTableau


def build_ralston_tableau() -> ButcherTableau:
    """Ralston's explicit RK2 (minimal truncation error among 2-stage methods)."""
    return ButcherTableau(
        "Ralston (2nd order, 2 stage explicit RK)",
        A_exp=[[0, 0], [2 / 3, 0]],  # the zero first row is dropped by the class
        b_exp=[1 / 4, 3 / 4],
        c_exp=[0, 2 / 3],
    )


def build_sdirk2_tableau() -> ButcherTableau:
    """Alexander's 2-stage L-stable SDIRK, ``gamma = 1 - 1/sqrt(2)`` (order 2)."""
    g = 1.0 - 1.0 / 2.0**0.5
    return ButcherTableau(
        "SDIRK2 (2nd order, 2 stage, L-stable)",
        A_imp=[[g, 0], [1 - g, g]],  # no zero first row: all rows are real stages
        b_imp=[1 - g, g],  # b equals the last row: stiffly accurate, no final stage
        c_imp=[g, 1.0],
    )


# --8<-- end


def test_tableau_bookkeeping():
    ral, sdirk = build_ralston_tableau(), build_sdirk2_tableau()
    gauss = ButcherTableau(  # a fully implicit method: rejected by the schemes
        "gauss2", A_imp=[[0.25, 0.25 - 3**0.5 / 6], [0.25 + 3**0.5 / 6, 0.25]],
        b_imp=[0.5, 0.5], c_imp=[0.5 - 3**0.5 / 6, 0.5 + 3**0.5 / 6],
    )  # fmt: skip
    assert ral.explicit_is_lower and sdirk.implicit_is_dirk
    assert not gauss.implicit_is_dirk
    with pytest.raises(ValueError, match="fully implicit"):
        gauss.require_dirk("test")
    # every tableau shipped by scimba passes (shifted forms such as explicit
    # Euler [[1]] or ARS(2,2,2) carry a diagonal in A_exp)
    import inspect

    from scimba_jax.time_discrete import butcher_tableau as bt

    for name, build in inspect.getmembers(bt, inspect.isfunction):
        if name.startswith("build_") and not inspect.signature(build).parameters:
            build().require_dirk(name)
    with pytest.raises(ValueError, match="fully implicit"):
        DenseHeatScheme(np.eye(2), np.eye(2), lambda t: np.zeros(2), gauss, 0.1)
    assert ral.skipped_first_exp_stage and ral.has_final_stage and ral.n_stages == 2
    assert not sdirk.skipped_first_imp_stage and not sdirk.has_final_stage
    assert sdirk.n_stages == 2
    # stage_terms(stage) = (explicit terms, implicit terms), (weight, slot, slot)
    assert ral.stage_terms(1)[0] == [(2 / 3, 0, 0)]  # U1 = u_n + dt 2/3 F(u_n)
    assert ral.stage_terms(2)[0] == [(1 / 4, 0, 0), (3 / 4, 1, 1)]  # final combination
    assert [w for w, _, _ in sdirk.stage_terms(2)[1]] == [1 - sdirk.A_imp[1, 1]]
    assert sdirk.compute_a_imp_ii(1) == pytest.approx(1 - 1 / 2**0.5)
    # equal by value, so two builds share their compiled programs
    assert build_ralston_tableau() == ral and hash(build_ralston_tableau()) == hash(ral)
    # order conditions of order 2: sum b = 1 and sum b_i c_i = 1/2
    for tab in (ral, sdirk):
        b = tab.b_exp if tab.no_implicit else tab.b_imp
        c = (tab.c_exp if tab.no_implicit else tab.c_imp)[: len(b)]
        assert b.sum() == pytest.approx(1.0)
        assert (b * c).sum() == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Level 2: a new scheme class on a dense heat equation
# ---------------------------------------------------------------------------
# --8<-- dense_imports
from scimba_jax.time_discrete.abstract_time_discrete_linear_solver import (
    AbstractTimeDiscreteLinearSolver,
)
from scimba_jax.utils.scimba_pytree import ScimbaPytree

# --8<-- end


# --8<-- dense_heat
class _State:
    """Where ``solve`` leaves the last DOFs (the base class writes ``.dofsl``)."""

    dofsl = None


class DenseHeatScheme(AbstractTimeDiscreteLinearSolver, ScimbaPytree):
    """``M u' + K u = b(t)`` stepped by any explicit or diagonally implicit tableau.

    Stage ``i`` (value form, ``A(u, t) = K u - b(t)``):

        M U_i + a_ii dt A(U_i, t_i) = M u_n - dt sum_j w_j A(U_j, t_j).

    Args:
        mass: ``M``, shape ``(n, n)``.
        stiffness: ``K``, shape ``(n, n)``.
        source: ``t -> b(t)``, shape ``(n,)``.
        butcher_tableau: Purely explicit or purely implicit tableau.
        dt: The fixed time step (a Python float: a compile-time constant).
    """

    def __init__(self, mass, stiffness, source, butcher_tableau, dt):
        self._reject_imex_tableau(butcher_tableau)
        self.mass = scimba.xp.asarray(mass)  # jnp leaves: pytree children
        self.stiffness = scimba.xp.asarray(stiffness)
        self.source = source  # a callable: a static field
        self.butcher_tableau = butcher_tableau  # equal by value: static field
        self.dt = float(dt)
        self.is_implicit = not butcher_tableau.no_implicit
        self.variables = _State()  # read by solve() and by the hook contexts

    # -- hooks ---------------------------------------------------------------
    def _stage_data(self, t, ctx):
        """What a stage needs later as a *known* term: the source at its own time."""
        return self.source(t)

    def _solve_stage(
        self, known, dofsl_n, a_ii, t_i, data_i, ctx, guess, adjoint_init=None
    ):
        """``U_i``; ``known = [(w_j, U_j, data_j)]`` (``u_n`` is slot 0)."""
        rhs = self.mass @ dofsl_n
        for w, dofsl_j, b_j in known:
            rhs = rhs - self.dt * w * (self.stiffness @ dofsl_j - b_j)
        lhs = self.mass
        if a_ii != 0.0:  # a Python float: this branch is resolved at trace time
            rhs = rhs + a_ii * self.dt * data_i
            lhs = self.mass + a_ii * self.dt * self.stiffness
        return scimba.xp.linalg.solve(lhs, rhs)  # linear: no Newton, no adjoint seed

    # -- the second abstract method of AbstractTimeDiscreteSolver ---------------
    def initialize(self, u0):
        """The initial DOFs (already nodal here)."""
        self.variables.dofsl = scimba.xp.asarray(u0)
        return self.variables.dofsl


# --8<-- end


def _heat_matrices(n=20):
    """1D finite differences on (0, 1), Dirichlet: M = I, K = -D2."""
    h = 1.0 / (n + 1)
    stiffness = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2
    x = h * np.arange(1, n + 1)
    return np.eye(n), stiffness, x


def _exact_semidiscrete(stiffness, u0, t):
    """``u(t) = exp(-K t) u0`` by the eigendecomposition of the symmetric ``K``."""
    lam, vec = np.linalg.eigh(stiffness)
    return vec @ (np.exp(-lam * t) * (vec.T @ u0))


def _dense_error(tableau, dt, t_end=0.01):
    mass, stiffness, x = _heat_matrices()
    scheme = DenseHeatScheme(
        mass, stiffness, lambda t: scimba.xp.zeros(len(x)), tableau, dt
    )
    u0 = np.sin(np.pi * x)
    scheme.initialize(u0)
    nt = round(t_end / dt)
    # --8<-- dense_run
    final, history = scheme.solve(scheme.variables.dofsl, 0.0, nt, no_tqdm=True)
    # final: (n,), history: (nt + 1, n), history[0] = u0
    # --8<-- end
    assert history.shape == (nt + 1, len(x))
    return float(np.linalg.norm(final - _exact_semidiscrete(stiffness, u0, t_end)))


@pytest.mark.parametrize(
    "tableau_builder",
    [build_ralston_tableau, build_sdirk2_tableau],
    ids=["ralston", "sdirk2"],
)
def test_dense_scheme_converges_at_order_two(tableau_builder):
    # explicit stability: dt < 2 / lambda_max ~ 2 h^2 / 4 = 5.6e-4 for n = 20
    dts = [4e-4, 2e-4, 1e-4]
    errors = [_dense_error(tableau_builder(), dt) for dt in dts]
    orders = [np.log2(errors[i] / errors[i + 1]) for i in range(2)]
    assert all(1.8 < p < 2.3 for p in orders), (errors, orders)


def test_dense_scheme_with_a_time_dependent_source():
    """``u' = -K u + b(t)``: the stage time ``t_i`` feeds ``_stage_data``."""
    mass, stiffness, x = _heat_matrices(6)
    n = len(x)

    def source(t):
        return scimba.xp.cos(t) * scimba.xp.ones(n)

    errors = []
    for dt in (0.05, 0.025):
        scheme = DenseHeatScheme(mass, stiffness, source, build_sdirk2_tableau(), dt)
        scheme.initialize(np.zeros(n))
        final, _ = scheme.solve(
            scheme.variables.dofsl, 0.0, round(0.5 / dt), no_tqdm=True
        )
        # reference by a much finer sub-stepping of the same scheme
        fine = DenseHeatScheme(mass, stiffness, source, build_sdirk2_tableau(), 1e-3)
        fine.initialize(np.zeros(n))
        ref, _ = fine.solve(fine.variables.dofsl, 0.0, 500, no_tqdm=True)
        errors.append(float(scimba.xp.linalg.norm(final - ref)))
    assert 3.2 < errors[0] / errors[1] < 4.8  # second order


def test_dense_scheme_is_differentiable_through_the_time_loop():
    mass, stiffness, x = _heat_matrices(5)
    u0 = np.sin(np.pi * x)

    def loss(scale):
        scheme = DenseHeatScheme(
            mass,
            scale * stiffness,
            lambda t: scimba.xp.zeros(5),
            build_sdirk2_tableau(),
            0.01,
        )
        final, _ = scheme.solve(scimba.xp.asarray(u0), 0.0, 5, no_tqdm=True)
        return scimba.xp.sum(final)

    s, h = scimba.xp.asarray(1.0), 1e-6
    fd = (loss(s + h) - loss(s - h)) / (2 * h)
    assert scimba.xp.allclose(scimba.grad(loss)(s), fd, rtol=1e-6)


def test_imex_tableau_is_rejected_by_the_contract():
    from scimba_jax.time_discrete.butcher_tableau import build_imex_euler_tableau

    mass, stiffness, _ = _heat_matrices(4)
    with pytest.raises(AssertionError):
        DenseHeatScheme(mass, stiffness, lambda t: 0.0, build_imex_euler_tableau(), 0.1)


# ---------------------------------------------------------------------------
# Level 1 on the real thing: the new tableaux through TimeDiscreteFEscheme
# ---------------------------------------------------------------------------
def _fe_heat(tableau, dt, **options):
    from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_basis
    from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
        TimeDiscreteFEscheme,
    )
    from scimba_jax.linear_approximation.meshes.mesh import Mesh
    from scimba_jax.linear_approximation.quad.gauss_quad import UnitSquareTensorized
    from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
    from scimba_jax.mapping.mapping import InvertibleFunction, Mapping
    from scimba_jax.physical_models.classical_weakform.laplacian_weak_form import (
        LaplacianWeakForm,
    )

    mesh = Mesh(
        dim=1,
        n_cells=[3],
        ref_quad=UnitSquareTensorized(dim=1, order=3),
        mapping=Mapping(mappings=[InvertibleFunction(lambda x: x, lambda y: y)]),
    )
    basis = lagrange_basis(mesh, 1, by_logical=False)
    # --8<-- fe_heat
    scheme = TimeDiscreteFEscheme(
        spatial_weak_form_factory=LaplacianWeakForm(  # a(u, v) = (grad u, grad v)
            dim=1, f=lambda x: scimba.xp.zeros(())
        ),
        variables=VariablesFE(basis=basis, nb_variables=1),
        butcher_tableau=tableau,  # the new tableau: nothing else to write
        dt=dt,
        dirichlet=lambda x: scimba.xp.zeros(1),
        **options,
    )
    u0 = scheme.initialize(lambda x: scimba.xp.sin(scimba.xp.pi * x))
    final, _ = scheme.solve(u0, 0.0, round(0.04 / dt), no_tqdm=True, keep_history=False)
    # --8<-- end
    return final


@pytest.mark.parametrize(
    "tableau_builder",
    [build_ralston_tableau, build_sdirk2_tableau],
    ids=["ralston", "sdirk2"],
)
def test_new_tableau_on_a_fem_heat_equation(tableau_builder):
    ref = _fe_heat(tableau_builder(), 0.04 / 64)
    errors = [
        float(scimba.xp.linalg.norm(_fe_heat(tableau_builder(), 0.04 / n) - ref))
        for n in (4, 8)
    ]
    assert 3.4 < errors[0] / errors[1] < 4.8, errors


def test_linear_operator_and_kept_matrix_options_agree_with_the_default():
    """``linear_operator=True`` assembles M, A once; same answer, new tableau."""
    default = _fe_heat(build_sdirk2_tableau(), 0.01)
    fast = _fe_heat(build_sdirk2_tableau(), 0.01, linear_operator=True)
    assert scimba.xp.allclose(default, fast, atol=1e-10)


# ---------------------------------------------------------------------------
# Level 3: a new neural scheme class (discrete PINN)
# ---------------------------------------------------------------------------
# --8<-- pinn_imports
import copy

from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DEFAULT_N_BC_COLLOC,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import Evaluator
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.time_discrete.abstract_time_discrete_nonlinear_solver import (
    AbstractTimeDiscreteNonlinearSolver,
)

# --8<-- end


# --8<-- minimal_pinn
class MinimalImplicitEulerPINN(AbstractTimeDiscreteNonlinearSolver):
    """Implicit Euler for ``u_t + L u = f``: one stationary PINN per time step.

    Step ``n``: find ``rho`` with ``rho + dt (L rho - f) = u_n`` on the domain
    (and the boundary conditions of ``pde``), by training the network that
    already represents ``u_n``.

    Args:
        main_domain: Spatial domain (labels the interior residual).
        time_domain: ``(t0, t1)``.
        sampler: ``TensorizedSampler`` of the spatial points.
        out_size: Number of components of the field.
        nt: Number of time steps.
        pde: A stationary model whose interior residual is ``L u - f``.
        model_type: ``"x"`` here (no time input: time is the scheme's business).
    """

    def __init__(self, main_domain, time_domain, sampler, out_size, nt, pde,
                 model_type="x"):  # fmt: skip
        # AbstractTimeDiscreteNonlinearSolver.initialize() reads these four
        self.main_domain = main_domain
        self.sampler = sampler
        self.out_size = out_size
        self.model_type = model_type
        self.time_domain, self.nt, self.pde = time_domain, nt, pde
        self.dt = (time_domain[1] - time_domain[0]) / nt

    def _stage_pde(self, space):
        """The stationary problem of one step, a deep copy of ``pde`` modified."""
        pde = copy.deepcopy(self.pde)
        interior = pde.physical_residuals[self.main_domain.get_label()]
        old, dt = interior.construct_residual, self.dt
        # residual(rho) = rho + dt L(rho): a function of ParamFunctions (algebra)
        interior.construct_residual = lambda *v, _old=old: v[0] + dt * _old(*v)
        # right-hand side u_n(x): the current network, evaluated at the points
        u_n = Evaluator.construct_pointwise_evaluation(space.create_variables())
        interior.f_rhs = lambda *args, _space=space: u_n(_space, *args)
        return pde

    def solve(self, key, space, n_epochs, n_colloc, n_bc_colloc=DEFAULT_N_BC_COLLOC,
              **kwargs):  # fmt: skip
        """``nt`` implicit-Euler steps; returns ``(key, new instance)``."""
        histories = []
        for _ in range(self.nt):
            pde = self._stage_pde(space)
            proj = Projector(pde, space, self.sampler, **kwargs)  # kwargs: optimiser
            key, proj = proj.project_scan(key, space, n_epochs, n_colloc, n_bc_colloc)
            space = proj.space  # the new u_{n+1}, immutable update
            histories.append(proj.losses.losses_history["total"])
        solved = self._with_space(space)  # shallow copy carrying the new space
        solved.losses = proj.losses.set_losses_history(
            {"total": scimba.xp.concatenate(histories)}
        )
        return key, solved


# --8<-- end


def _neural_setup():
    from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
    from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
        ApproximationSpace,
    )
    from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
        DomainSampler,
        TensorizedSampler,
    )
    from scimba_jax.nonlinear_approximation.networks.mlp import MLP
    from scimba_jax.physical_models.temporal_pde.heat_equations import SteadyHeatND

    dom_x = Segment1D((0.0, 1.0), is_main_domain=True)
    sampler = TensorizedSampler([DomainSampler(dom_x)], model_type="x")
    net = MLP(in_size=1, out_size=1, hidden_sizes=[3, 3], key=scimba.random.key(1))
    space = ApproximationSpace({"x": 1}, [(net, "scalar", None)], model_type="x")
    pde = SteadyHeatND(dom_x, (0.0, 0.2), bc="strong")
    return dom_x, sampler, space, pde


def test_minimal_neural_scheme_matches_the_library_discrete_pinn():
    """Same stages, same key stream: the library's implicit-Euler ``DiscretePINN``."""
    from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_pinns import (
        DiscretePINN,
    )
    from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau

    dom_x, sampler, space, pde = _neural_setup()
    # --8<-- pinn_run
    mine = MinimalImplicitEulerPINN(dom_x, (0.0, 0.2), sampler, 1, 2, pde)
    key, solved = mine.solve(scimba.random.key(0), space, n_epochs=3, n_colloc=16)
    # solved.space: the network at the final time; solved.losses: every epoch
    # --8<-- end
    assert solved.losses.losses_history["total"].shape == (2 * 3,)
    reference = DiscretePINN(
        dom_x, (0.0, 0.2), sampler, 1, 2,
        butcher_tableau=build_implicit_euler_tableau(), implicit_pde=pde,
    )  # fmt: skip
    _, ref_solved = reference.solve(scimba.random.key(0), space, 3, 16)
    mine_leaves = scimba.tree_util.tree_leaves(solved.space)
    ref_leaves = scimba.tree_util.tree_leaves(ref_solved.space)
    assert all(
        scimba.xp.allclose(a, b, atol=1e-8) for a, b in zip(mine_leaves, ref_leaves)
    )
    # and the network did move
    start = scimba.tree_util.tree_leaves(space)
    assert any(not scimba.xp.allclose(a, b) for a, b in zip(mine_leaves, start))


def test_a_new_tableau_goes_through_discrete_pinn_unchanged():
    from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_pinns import (
        DiscretePINN,
    )

    dom_x, sampler, space, pde = _neural_setup()
    scheme = DiscretePINN(
        dom_x, (0.0, 0.2), sampler, 1, 1,
        butcher_tableau=build_sdirk2_tableau(), implicit_pde=pde,
    )  # fmt: skip
    assert scheme.n_stages == 2
    _, solved = scheme.solve(scimba.random.key(0), space, 2, 16)
    assert solved.losses.losses_history["total"].shape == (
        2 * 2,
    )  # 2 stages x 2 epochs
