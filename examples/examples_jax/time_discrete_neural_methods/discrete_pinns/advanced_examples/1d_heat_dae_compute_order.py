r"""Solves the 1D heat equation written as a **DAE** with a discrete PINN.

.. math::

    \partial_t u & = v + f in \Omega \times (0, T) \\
    v & = \Delta u in \Omega \times (0, T) \\
    u & = 0 on \partial \Omega \times (0, T) \\
    u & = 0 on \Omega \times \{0\}

where :math:`\Omega = (-1, 1)`, :math:`(0, T) = (0, 0.5)`,
and exact solution and source are manufactured from

.. math::

    u(t, x) = \tanh(xt) - x \tanh(t), \qquad
    f(t, x) = \frac{1}{\cosh^2(xt)} \left(x + 2t^2 \tanh(xt)\right)
        - \frac{x}{\cosh^2(t)}.

This file measures the resulting order in time
against the standard (scalar-state) discrete PINN.
"""

import os
import time

import matplotlib.pyplot as plt

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_pinns import (
    DiscretePINN,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import (
    PARAM_FUNC_TYPE,
    BoundaryResidual,
    InteriorResidual,
)
from scimba_jax.physical_models.boundary_residuals import DirichletResidual
from scimba_jax.physical_models.temporal_pde.heat_equations import SteadyHeatND
from scimba_jax.time_discrete.butcher_tableau import (
    ButcherTableau,
    build_alexander_tableau,
    build_crank_nicolson_tableau,
    build_implicit_euler_tableau,
)

# ─────────────────────────────────────────────────────────────────────────────
# Test case (1d_heat_variable_diffusion.py's, with k = 1) and time grid
# ─────────────────────────────────────────────────────────────────────────────

DOM_X = Segment1D((-1.0, 1.0), is_main_domain=True)
DOM_T = (0.0, 0.5)

# The three time steps of the order study: dt = T / nt = 0.1, 0.05, 0.025.
NT_LIST = [5, 10, 20]

SAMPLER = TensorizedSampler([DomainSampler(DOM_X)], model_type="x", bc=True)

# ─────────────────────────────────────────────────────────────────────────────
# Training hyperparameters: low numbers of dofs, strong-Wolfe line search and
# adaptive matrix regularization for every fit (IC and RK stages alike).
# ─────────────────────────────────────────────────────────────────────────────

HIDDEN_SIZES = [12] * 3
N_COLLOC = 500
N_BC_COLLOC = 2
N_EPOCHS_INIT = 1000
#: Per-stage epochs: the per-stage fit bias must stay below the study's
#: finest time error (~3e-5 at dt = 0.025).
N_EPOCHS = 1000
N_ERROR = 100_000

ENG_KWARGS = {
    "linesearch": "strong-wolfe",
    "matrix_regularization": 1e-2,
    "adaptive_matrix_regularization": True,
}

# Smoke-test switch: HEAT_DAE_SMOKE=1 python 1d_heat_dae.py -> tiny fits, few
# time steps, just enough to check the plumbing end to end.
_SMOKE = int(os.environ.get("HEAT_DAE_SMOKE", "0"))
if _SMOKE:
    NT_LIST = [3, 6, 12]
    N_COLLOC = 64
    N_EPOCHS_INIT = 10
    N_EPOCHS = 3

METHODS: dict[str, ButcherTableau] = {
    "implicit Euler": build_implicit_euler_tableau(),
    "Crank-Nicolson": build_crank_nicolson_tableau(),
    "Alexander3": build_alexander_tableau(),
}

#: Diagonal mass of the DAE state (u, v): identity for u, nothing for the
#: algebraic component v (see module docstring).
MASS_DAE = scimba.xp.array([1.0, 0.0])


# ─────────────────────────────────────────────────────────────────────────────
# Manufactured solution and data
# ─────────────────────────────────────────────────────────────────────────────


def exact_sol(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """u(t, x) = tanh(x t) - x tanh(t), the lifted test case (see module docstring)."""
    return scimba.xp.tanh(x * t) - x * scimba.xp.tanh(t)


def exact_v(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """The algebraic variable v(t, x) = Delta u(t, x) = -2 t^2 sech^2(xt) tanh(xt).

    The lift ``-x tanh(t)`` is linear in x, so it does not change Delta u.
    """
    sech = 1.0 / scimba.xp.cosh(x * t)
    return -2.0 * t**2 * sech**2 * scimba.xp.tanh(x * t)


def f_source(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Source of the k = 1 heat equation: f = du/dt - Delta u."""
    sech = 1.0 / scimba.xp.cosh(x * t)
    return (
        sech**2 * (x + 2.0 * t**2 * scimba.xp.tanh(x * t)) - x / scimba.xp.cosh(t) ** 2
    )


def dae_rhs(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Source of the DAE: (f, 0), one row per state component."""
    f = f_source(t, x)
    return scimba.xp.concatenate([f, scimba.xp.zeros_like(f)], axis=-1)


def exact_state(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """The exact DAE state (u, v), stacked component-wise."""
    return scimba.xp.concatenate([exact_sol(t, x), exact_v(t, x)], axis=-1)


def state_init(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Initial DAE state (u_0, v_0) = (tanh(0), Delta u(0)) = (0, 0)."""
    return exact_state(scimba.xp.zeros_like(x), x)


def u_init(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Initial condition of the standard (scalar) approach."""
    return exact_sol(scimba.xp.zeros_like(x), x)


# ─────────────────────────────────────────────────────────────────────────────
# The (u, v) DAE, and a DiscretePINN that knows how to solve it
# ─────────────────────────────────────────────────────────────────────────────


class HeatDAEResidual(InteriorResidual):
    r"""Interior residual of the heat DAE, packed as a 2-vector.

    ``construct_residual`` returns, for the state ``s = (u, v)``::

        L_u = -v                  (steady form of  d_t u = v + f)
        L_v = (v - Delta u) / dt  (the algebraic constraint, see module
                                   docstring for the ``/dt`` scaling)

    so that, wrapped by ``DiscretePINN``'s ``mass=(1, 0)`` stage equation
    ``mass*s + a_ii*dt*L(s) = mass*s_n - dt*sum(...)`` (see
    ``build_implicit_pde_for_stage``/``build_rhs_general_rk`` in
    ``discrete_pinns.py``), the u row is the usual implicit RK update of
    ``d_t u = v + f`` and the v row is exactly the constraint
    ``v = Delta u``, independent of dt.

    Args:
        domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        dt: The (fixed) macro time step, needed by the ``/dt`` scaling of the
            constraint row.
        model_type: The type of the model. Defaults to ``"x"``.
    """

    def __init__(
        self,
        domain,
        time_domain: tuple[float, float],
        dt: float,
        model_type: str = "x",
    ):
        super().__init__(
            domain=domain,
            size=2,
            model_type=model_type,
            f_rhs=dae_rhs,
            time_domain=time_domain,
        )
        self.dt = dt

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        state = vars[0]
        u, v = state.components()
        l_u = -v
        l_v = (v - u.laplacian("x")) / self.dt
        return ParamVecFunction.cat((l_u, l_v))


class DirichletUResidual(BoundaryResidual):
    """Dirichlet condition on the first (u) component of the state only.

    The trace of the algebraic variable v is left free: it is already fully
    determined by the interior constraint, and no boundary data for it exists
    in a genuine DAE setting.

    Args:
        domain: The boundary domain(s) the condition applies to, keyed by label.
        model_type: The variable layout, e.g. ``"x_mu"``.
        f_rhs: Prescribed boundary values of u.
        time_domain: The time domain of the problem, or ``None`` for steady.
    """

    def __init__(
        self,
        domain,
        model_type: str = "x",
        f_rhs=None,
        time_domain: tuple[float, float] | None = None,
    ):
        super().__init__(
            domain=domain,
            size=1,
            model_type=model_type,
            f_rhs=f_rhs,
            time_domain=time_domain,
        )

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        rho = vars[0]
        return rho.components()[0]


class HeatDAE(AbstractPhysicalModel):
    """Physical model wrapping :class:`HeatDAEResidual`.

    Args:
        main_domain: The spatial domain of the problem.
        time_domain: The time domain of the problem.
        dt: The macro time step, forwarded to :class:`HeatDAEResidual`.
        model_type: The type of the model. Defaults to ``"x"``.
    """

    def __init__(
        self,
        main_domain,
        time_domain: tuple[float, float],
        dt: float,
        model_type: str = "x",
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)
        self.physical_residuals = {
            self.main_domain.get_label(): HeatDAEResidual(
                domain=main_domain,
                time_domain=time_domain,
                dt=dt,
                model_type=model_type,
            )
        }


# ─────────────────────────────────────────────────────────────────────────────
# The two PDEs. The Dirichlet data is homogeneous, hence time-independent:
# nothing needs to be rebuilt per stage (unlike 1d_heat_variable_diffusion.py,
# whose boundary data varies in time). The DAE is rebuilt per macro step size
# only because its residual carries dt.
# ─────────────────────────────────────────────────────────────────────────────


def build_standard_pde() -> AbstractPhysicalModel:
    """The steady Poisson problem ``-Delta u = f`` with homogeneous Dirichlet data.

    The interior source is re-evaluated at each stage's own time by
    ``DiscretePINN`` itself, so one fixed PDE serves every run.

    Returns:
        The steady PDE, with a zero Dirichlet residual per boundary label.
    """
    pde = SteadyHeatND(
        main_domain=DOM_X,
        time_domain=DOM_T,
        model_type="x",
        f_rhs=f_source,
        bc="strong",
    )
    for boundary in pde.boundaries:
        pde.physical_residuals[boundary] = DirichletResidual(
            domain=pde.boundaries[boundary],
            model_type="x",
        )
    return pde


def build_dae_pde(dt: float) -> AbstractPhysicalModel:
    """The heat DAE with homogeneous Dirichlet data on u.

    Args:
        dt: The macro time step, baked into the constraint row's ``/dt``
            scaling.

    Returns:
        The DAE, with a zero Dirichlet residual on u per boundary label.
    """
    pde = HeatDAE(DOM_X, DOM_T, dt=dt, model_type="x")
    for boundary in pde.boundaries:
        pde.physical_residuals[boundary] = DirichletUResidual(
            domain=pde.boundaries[boundary],
            model_type="x",
        )
    return pde


# ─────────────────────────────────────────────────────────────────────────────
# Approximation spaces, error measurement, order estimation
# ─────────────────────────────────────────────────────────────────────────────


def build_space(key: scimba.xp.ndarray, out_size: int) -> ApproximationSpace:
    """Build a fresh, untrained space with ``out_size`` output components.

    Args:
        key: The random key seeding the network.
        out_size: 1 for the standard approach (u), 2 for the DAE (u, v).

    Returns:
        The approximation space.
    """
    nn = MLP(in_size=1, out_size=out_size, hidden_sizes=HIDDEN_SIZES, key=key)
    kind = "scalar" if out_size == 1 else "vec"
    return ApproximationSpace(
        {"x": 1}, [(nn, kind, None if out_size == 1 else out_size)], model_type="x"
    )


def rms_error_first_component(
    key: scimba.xp.ndarray, space: ApproximationSpace, f
) -> tuple[scimba.xp.ndarray, float]:
    r"""Absolute RMS error of the first state component against ``f``.

    Used for the initial condition, whose relative error is undefined here:
    the exact solution at :math:`t = 0` is :math:`u_0 \equiv 0`, so there is
    nothing to normalize by.

    Args:
        key: The random key for sampling points.
        space: The approximation space of the solution.
        f: The reference function of ``x`` (e.g. the initial condition).

    Returns:
        The random key and the RMS error of the first component.
    """
    key, subkey = scimba.random.split(key)
    key, sample = SAMPLER.sample(subkey, N_ERROR)
    args = sample[DOM_X.get_label()]

    variables = space.create_variables()
    all_together = ParamVecFunction.cat(variables)
    batched_func = all_together.vmap_on_physical_variables()
    pred = batched_func(space, *args)[..., 0:1]

    reference = f(*args)[..., 0:1]
    return key, float(scimba.xp.sqrt(scimba.xp.mean((pred - reference) ** 2)))


def relative_l2_error_u(
    key: scimba.xp.ndarray, space: ApproximationSpace, t: float
) -> tuple[scimba.xp.ndarray, float]:
    """Relative L2 error of the first state component (u) at time ``t``.

    The DAE's second component is an algebraic byproduct (whose error behaves
    differently, see the Crank-Nicolson caveat of the module docstring), so
    the order is measured on u alone, identically for both approaches.

    Args:
        key: The random key for sampling points.
        space: The approximation space of the solution.
        t: The time at which the error is computed.

    Returns:
        The random key and the relative L2 error of u(., t).
    """
    key, subkey = scimba.random.split(key)
    key, sample = SAMPLER.sample(subkey, N_ERROR)
    args = sample[DOM_X.get_label()]

    variables = space.create_variables()
    all_together = ParamVecFunction.cat(variables)
    batched_func = all_together.vmap_on_physical_variables()
    u_pred = batched_func(space, *args)[..., 0:1]

    t_eval = scimba.xp.ones((N_ERROR, 1)) * t
    u_exact = exact_sol(t_eval, *args)
    error = scimba.xp.sqrt(scimba.xp.mean((u_pred - u_exact) ** 2)) / scimba.xp.sqrt(
        scimba.xp.mean(u_exact**2)
    )
    return key, float(error)


def pairwise_orders(dts: list[float], errors: list[float]) -> list[float]:
    """Orders log(e_coarse/e_fine)/log(dt_coarse/dt_fine) between consecutive runs."""
    return [
        scimba.xp.log(errors[i] / errors[i + 1]).item()
        / scimba.xp.log(dts[i] / dts[i + 1]).item()
        for i in range(len(errors) - 1)
    ]


def fitted_order(dts: list[float], errors: list[float]) -> float:
    """Least-squares slope of log(error) against log(dt)."""
    slope = scimba.xp.polyfit(
        scimba.xp.log(scimba.xp.asarray(dts)),
        scimba.xp.log(scimba.xp.asarray(errors)),
        1,
    )[0]
    return float(slope)


# ─────────────────────────────────────────────────────────────────────────────
# The order study: both approaches, three methods, three time steps
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    approaches = ("standard", "dae")
    standard_pde = build_standard_pde()

    # Learn each approach's initial condition once and for all, with good
    # precision; every (method, nt) run below starts from that shared space.
    spaces_ic = {}
    for approach in approaches:
        out_size = 1 if approach == "standard" else 2
        key, subkey = scimba.random.split(scimba.random.key(0))
        space = build_space(subkey, out_size)

        f_init = u_init if approach == "standard" else state_init
        implicit_pde = (
            standard_pde
            if approach == "standard"
            else build_dae_pde(DOM_T[1] / NT_LIST[0])
        )
        mass = None if approach == "standard" else MASS_DAE
        init_pinn = DiscretePINN(
            DOM_X,
            DOM_T,
            SAMPLER,
            out_size=out_size,
            nt=NT_LIST[0],
            butcher_tableau=METHODS["implicit Euler"],
            implicit_pde=implicit_pde,
            mass=mass,
        )
        print(f"[{approach}] Fitting the initial condition...")
        key, init_pinn = init_pinn.initialize(
            key,
            space,
            f_init,
            N_EPOCHS_INIT,
            N_COLLOC,
            file_name=f"discrete_pinn_1d_heat_dae_init_{approach}",
            retrain=False,
            **ENG_KWARGS,
        )
        spaces_ic[approach] = init_pinn.space
        key, rms_ic = rms_error_first_component(key, init_pinn.space, f_init)
        print(
            f"[{approach}] initial condition: RMS error = {rms_ic:.2e} "
            "(relative error undefined: u_0 = 0)\n"
        )

    dts = [DOM_T[1] / nt for nt in NT_LIST]
    results: dict[tuple[str, str], list[float]] = {}

    for approach in approaches:
        for method, tableau in METHODS.items():
            errors = []
            for nt in NT_LIST:
                out_size = 1 if approach == "standard" else 2
                implicit_pde = (
                    standard_pde
                    if approach == "standard"
                    else build_dae_pde(DOM_T[1] / nt)
                )
                mass = None if approach == "standard" else MASS_DAE
                discrete_pinn = DiscretePINN(
                    DOM_X,
                    DOM_T,
                    SAMPLER,
                    out_size=out_size,
                    nt=nt,
                    butcher_tableau=tableau,
                    implicit_pde=implicit_pde,
                    mass=mass,
                )
                start = time.perf_counter()
                key, discrete_pinn = discrete_pinn.solve(
                    key,
                    spaces_ic[approach],
                    N_EPOCHS,
                    N_COLLOC,
                    n_bc_colloc=N_BC_COLLOC,
                    **ENG_KWARGS,
                )
                key, l2 = relative_l2_error_u(key, discrete_pinn.space, DOM_T[1])
                errors.append(l2)
                print(
                    f"[{approach}] {method}, nt = {nt:3d} (dt = {DOM_T[1] / nt:.2f}): "
                    f"relative L2 error = {l2:.3e} "
                    f"({time.perf_counter() - start:.1f} s)"
                )
            results[(approach, method)] = errors
            print()

    # ── report ──────────────────────────────────────────────────────────────
    header = f"{'approach':<10} {'method':<15} " + " ".join(
        f"{'dt = ' + f'{dt:.2f}':>12}" for dt in dts
    )
    print(header)
    print("-" * len(header))
    for approach in approaches:
        for method in METHODS:
            errors = results[(approach, method)]
            cells = " ".join(f"{err:>12.3e}" for err in errors)
            print(f"{approach:<10} {method:<15} {cells}")
        print()
    print("Estimated order between consecutive (halved) dt, then log-log fit:")
    for approach in approaches:
        for method in METHODS:
            errors = results[(approach, method)]
            orders = pairwise_orders(dts, errors)
            cells = " ".join(f"{o:>8.2f}" for o in orders)
            print(
                f"{approach:<10} {method:<15} {cells}   "
                f"fitted: {fitted_order(dts, errors):.2f}"
            )

    # ── convergence plot ────────────────────────────────────────────────────
    # Each method's measured order (log-log fit over the three dt) is printed
    # in its legend entry, next to a gray reference line of its *design* order
    # anchored at that method's coarsest point (order 1 through Euler's first
    # point, 2 through Crank-Nicolson's, 3 through Alexander's).
    design_orders = {"implicit Euler": 1, "Crank-Nicolson": 2, "Alexander3": 3}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, approach in zip(axes, approaches):
        for method, marker, style in zip(METHODS, "osd", (":", "--", "-.")):
            errors = results[(approach, method)]
            fitted = fitted_order(dts, errors)
            ax.loglog(dts, errors, marker + "-", label=f"{method} (order {fitted:.2f})")
            # reference slope of the design order, starting at the method's own
            # coarsest point
            e0 = errors[0]
            ax.loglog(
                dts,
                [e0 * (dt / dts[0]) ** design_orders[method] for dt in dts],
                style,
                color="gray",
                linewidth=0.8,
            )
        ax.set_xlabel("dt")
        ax.set_title(f"{approach} discrete PINN")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("relative L2 error on u at t = T")
    fig.suptitle(f"Order in time of the discrete-PINN RK loop (T = {DOM_T[1]})")
    fig.tight_layout()

    fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")
    os.makedirs(fig_dir, exist_ok=True)
    fig_path = os.path.join(fig_dir, "1d_heat_dae_convergence.png")
    fig.savefig(fig_path, dpi=150)
    print(f"\nConvergence plot saved to {fig_path}")
    plt.show()
