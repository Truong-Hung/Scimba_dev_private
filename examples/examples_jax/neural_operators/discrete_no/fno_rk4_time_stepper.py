r"""An FNO as the vector field of an RK4 flow, learned from solver trajectories.

The data are SOLVED by scimba: periodic advection-diffusion on the unit torus,

.. math::

    \partial_t u + b \cdot \nabla u - D \Delta u = 0, \qquad b = (1, 1/2),
    \qquad D = 5 \cdot 10^{-3},

discretised by P0 discontinuous Galerkin (upwind plus SIPG fluxes,
``PeriodicEllipticDGscheme``) on a 32 x 32 Cartesian mesh and stepped by an
explicit SSP-RK3 scheme (``ExplicitTimeDiscreteDGscheme``). A P0 DOF is the
value of a cell, so the DOFs reshape straight to a 32 x 32 grid (asserted
below). The initial conditions are random smooth periodic fields; the whole
batch is one ``scimba.vmap`` of the solver.

The model is a DISCRETE flow made of a scheme and a learned field:

.. math::

    u^{n+1} = \Phi^{\mathrm{RK4}}_{\Delta t}[F_\theta](u^n), \qquad
    F_\theta(u) = \mathrm{FNO}_\theta(u),

``Rk4Flow(vector_field=GridStateField(fno, (32, 32)))``. ``GridStateField``
reshapes the flat state of the flow to the grid of the FNO and back, and holds
the FNO as a pytree field so that its weights are trained (a lambda around the
FNO would bake them into the program: the flow warns). The RK4 stages give the
identity part of the step for free: the network only learns the right-hand
side, at the time step of the data (4 solver steps).

Training is one step (pairs ``(u^n, u^{n+1})``) through
``DiscreteBatchedProjector``; the model it receives is a ``LearnedStepper``, a
pytree whose call is the rollout engine (``utils.rollout.rollout_steps``) with
``n_unroll`` steps, here 1. The trained stepper is then iterated over the whole
horizon by the same engine (``keep="all"``) from the test initial conditions,
against the solver.

Measured with the settings below (CPU, data 4 s, training 56 s, 186 617
parameters, 288 training pairs):

                                          train      test
    one-step error, FNO-RK4 flow          1.95e-03   4.26e-03
    one-step error, identity (control)    1.20e-01   1.20e-01
    rollout, 1 / 3 / 6 / 12 steps                    5.8e-03, 1.4e-02,
                                                     2.2e-02, 3.1e-02

The rollout error grows slowly (no blow-up over 12 steps): the RK4 stages
and the FNO's spectral layers keep the learned step close to the solver's.
"""

import time

import jax
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.flux import (
    SIPGFlux,
    SumFlux,
    UpwindFlux,
)
from scimba_jax.linear_approximation.galerkin.dg.periodic_dg_scheme import (
    PeriodicEllipticDGscheme,
)
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    ExplicitTimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.grid_based.fno import FNO
from scimba_jax.nonlinear_approximation.numerical_solvers.discrete_batched_projectors import (  # noqa: E501
    DiscreteBatchedProjector,
)
from scimba_jax.ode_approx.basic_discrete_ode_nets import Rk4Flow
from scimba_jax.ode_approx.grid_state_field import GridStateField
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.time_discrete.butcher_tableau import build_ssprk3_tableau
from scimba_jax.utils.rollout import rollout_steps
from scimba_jax.utils.scimba_pytree import ScimbaPytree

jax.config.update("jax_enable_x64", True)

N = 32  # cells per direction: the grid of the FNO
DIFFUSION = 5e-3
VELOCITY = (1.0, 0.5)
DT_SOLVER, SUBSTEPS = 0.005, 4  # the data step is 4 solver steps
DT = DT_SOLVER * SUBSTEPS
N_STEPS = 12  # data steps per trajectory
N_MODES_IC = 3  # Fourier modes per direction of the initial conditions
N_TRAIN, N_TEST = 24, 8

MODES, HIDDEN, BLOCKS = 8, 16, 3
N_EPOCHS, BATCH_SIZE, LEARNING_RATE = 800, 16, 2e-3

# ── The solver that generates the data ───────────────────────────────────────


def _p0_basis(y, i, m):
    return local_taylor_basis(y, i, m, order=0, out_dim=1)


def _diffusion(_x):
    return DIFFUSION * scimba.xp.eye(2)


def _velocity(_x):
    return scimba.xp.asarray(VELOCITY)


def make_scheme():
    """Periodic P0 DG advection-diffusion, explicit SSP-RK3."""
    mesh = cartesian_mesh(n_cells=(N, N), quad_order=2, bounds=[(0.0, 1.0)] * 2)
    basis = AnalyticBasis(
        nb_basis=1, out_dim=1, mesh=mesh, local_basis=_p0_basis, basis_type="scalar"
    )
    variables = VariablesDG(basis=basis, nb_variables=1)
    form = EllipticWeakForm(dim=2, A=_diffusion, b=_velocity)
    flux = SumFlux([SIPGFlux(sigma=1.0, h=1.0 / N), UpwindFlux()])
    return ExplicitTimeDiscreteDGscheme(
        form,
        variables,
        flux,
        build_ssprk3_tableau(),
        dt=DT_SOLVER,
        scheme_cls=PeriodicEllipticDGscheme,
    )


class PeriodicField(ScimbaPytree):
    """``u0(x) = sum_k a_k cos(2 pi k.x) + b_k sin(2 pi k.x)``, k in [-K, K]^2."""

    def __init__(self, cos_coef, sin_coef):
        self.cos_coef = scimba.xp.asarray(cos_coef)
        self.sin_coef = scimba.xp.asarray(sin_coef)

    def __call__(self, x):
        k = scimba.xp.arange(-N_MODES_IC, N_MODES_IC + 1, dtype=float)
        phase = 2.0 * np.pi * (k[:, None] * x[0] + k[None, :] * x[1])
        return scimba.xp.sum(
            self.cos_coef * scimba.xp.cos(phase) + self.sin_coef * scimba.xp.sin(phase)
        )


def draw_fields(key, n):
    """Random smooth periodic initial conditions, amplitude decaying with |k|."""
    k = np.arange(-N_MODES_IC, N_MODES_IC + 1)
    decay = scimba.xp.asarray(1.0 / (1.0 + k[:, None] ** 2 + k[None, :] ** 2))
    shape = (n, 2 * N_MODES_IC + 1, 2 * N_MODES_IC + 1)
    key_a, key_b = scimba.random.split(key)
    return PeriodicField(
        decay * scimba.random.normal(key_a, shape),
        decay * scimba.random.normal(key_b, shape),
    )


def cell_centres(scheme):
    """The cell centres in DOF order, ``(N * N, 2)``."""
    axis = (np.arange(N) + 0.5) / N
    return np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)


def solve(scheme, fields):
    """Every trajectory by one ``vmap``: ``(n, N_STEPS + 1, N, N)``, u^0 included."""
    centres = scimba.xp.asarray(cell_centres(scheme))
    run = ExplicitTimeDiscreteDGscheme._make_solve_fn(
        N_STEPS * SUBSTEPS, False, True, True
    )

    def one(field):
        dofs0 = scimba.vmap(field)(centres).reshape(N * N, 1, 1)
        _, history = run(scheme, dofs0, 0.0)
        states = scimba.xp.concatenate([dofs0[None], history], axis=0)
        return states[::SUBSTEPS].reshape(N_STEPS + 1, N, N)

    return scimba.vmap(one)(fields)


# ── The learned discrete flow ────────────────────────────────────────────────


class LearnedStepper(ScimbaPytree):
    """``n_unroll`` steps of a flow on a grid state, through the rollout engine.

    One call maps one sample ``(N, N, 1)`` to ``(N, N, 1)``, which is what
    ``DiscreteBatchedProjector`` expects of its model.

    Args:
        flow: The flow, with a ``GridStateField`` vector field.
        n_unroll: Steps per call.
    """

    def __init__(self, flow, n_unroll=1):
        self.flow = flow
        self.n_unroll = int(n_unroll)

    def __call__(self, u):
        flow = self.flow

        def step(_t, state, mu):
            return flow.step(flow, state, mu)

        mu = scimba.xp.zeros((0,))
        out = rollout_steps(step, u.reshape(-1), n=self.n_unroll, mu=mu)
        return out.reshape(u.shape)


def relative_error(prediction, target):
    return float(
        scimba.xp.linalg.norm(prediction - target) / scimba.xp.linalg.norm(target)
    )


if __name__ == "__main__":
    print("=" * 74)
    print("FNO AS THE VECTOR FIELD OF AN RK4 FLOW, FROM PERIODIC DG TRAJECTORIES")
    print("=" * 74)
    key = scimba.random.key(0)
    key_train, key_test, key_net, key_fit = scimba.random.split(key, 4)

    scheme = make_scheme()
    # P0 DOF k is cell (k // N, k % N), x index first: check it on a field
    sin_probe = np.zeros((2 * N_MODES_IC + 1,) * 2)
    sin_probe[N_MODES_IC + 1, N_MODES_IC] = 1.0  # sin(2 pi x): x index first
    probe = PeriodicField(np.zeros_like(sin_probe), sin_probe)
    projected = np.asarray(scheme.initialize(lambda x: probe(x)[None])).reshape(N, N)
    sampled = np.asarray(scimba.vmap(probe)(cell_centres(scheme))).reshape(N, N)
    mismatch = float(np.max(np.abs(projected - sampled)))
    assert mismatch < 2e-2, f"DOF order is not the cell grid order ({mismatch:.1e})"
    print(f"  DOF order = cell grid order (projection vs sampling: {mismatch:.1e})")

    started = time.time()
    u_train = solve(scheme, draw_fields(key_train, N_TRAIN))
    u_test = solve(scheme, draw_fields(key_test, N_TEST))
    scimba.block_until_ready(u_test)
    print(
        f"  {N_TRAIN + N_TEST} trajectories x {N_STEPS * SUBSTEPS} SSP-RK3 steps, "
        f"{N}x{N} P0 DG, one vmap each: {time.time() - started:.1f} s"
    )

    def pairs(u):
        return (
            u[:, :-1].reshape(-1, N, N, 1),
            u[:, 1:].reshape(-1, N, N, 1),
        )

    x_train, y_train = pairs(u_train)
    x_test, y_test = pairs(u_test)

    grid = GridData(2, HypercubeND([(0.0, 1.0)] * 2), (N, N))
    fno = FNO(
        grid,
        1,
        1,
        key_net,
        n_modes=MODES,
        hidden_channels=HIDDEN,
        n_blocks=BLOCKS,
        use_coordinates=False,  # the problem is translation invariant
    )
    flow = Rk4Flow(dim=N * N, vector_field=GridStateField(fno, (N, N)), dt=DT)
    stepper = LearnedStepper(flow, n_unroll=1)
    print(f"  FNO: {fno.ndof()} parameters; flow: {flow.ndof()} trainable")
    print(f"  {x_train.shape[0]} training pairs, {x_test.shape[0]} test pairs")

    projector = DiscreteBatchedProjector(
        stepper, (x_train, y_train), learning_rate=LEARNING_RATE
    )
    started = time.time()
    _, projector = projector.project(
        key_fit, stepper, N_EPOCHS, batch_size=BATCH_SIZE, tqdm_desc="fno-rk4"
    )
    print(f"  training: {time.time() - started:.1f} s")
    trained = projector.operator

    print(f"\n  final loss: {float(projector.best_loss['total']):.3e}")
    print(f"  {'one-step relative error':34s} {'train':>10s} {'test':>10s}")
    for label, fn in [
        ("FNO-RK4 flow", lambda x: projector.evaluate(x)),
        ("identity (control)", lambda x: x),
    ]:
        print(
            f"  {label:34s} {relative_error(fn(x_train), y_train):10.3e} "
            f"{relative_error(fn(x_test), y_test):10.3e}"
        )

    # the whole horizon, by the rollout engine, from the test initial states
    tflow = trained.flow

    def step(_t, state, mu):
        return tflow.step(tflow, state, mu)

    def horizon(u0):
        traj = rollout_steps(
            step, u0.reshape(-1), n=N_STEPS, mu=scimba.xp.zeros((0,)), keep="all"
        )
        return traj.reshape(N_STEPS + 1, N, N)

    rolled = jax.jit(scimba.vmap(horizon))(u_test[:, 0])
    print("\n  rolled out from the test initial states, against the solver:")
    for k in (1, N_STEPS // 4, N_STEPS // 2, N_STEPS):
        print(
            f"    after {k:3d} steps (t = {k * DT:.2f}): relative error "
            f"{relative_error(rolled[:, k], u_test[:, k]):.3e}"
        )

    steps = [0, N_STEPS // 2, N_STEPS]
    fig, axes = plt.subplots(3, len(steps), figsize=(4.2 * len(steps), 11))
    for c, k in enumerate(steps):
        ref, got = np.asarray(u_test[0, k]), np.asarray(rolled[0, k])
        lim = float(np.max(np.abs(np.asarray(u_test[0, 0]))))
        for r, (field, title, cmap, vlim) in enumerate(
            [
                (ref, "DG solver", "RdBu_r", lim),
                (got, "FNO-RK4 rollout", "RdBu_r", lim),
                (got - ref, "difference", "RdBu_r", 0.1 * lim),
            ]
        ):
            image = axes[r, c].imshow(
                field.T,
                origin="lower",
                extent=(0, 1, 0, 1),
                cmap=cmap,
                vmin=-vlim,
                vmax=vlim,
            )
            axes[r, c].set_title(f"{title}, t = {k * DT:.2f}")
            fig.colorbar(image, ax=axes[r, c])
    fig.suptitle("FNO as the vector field of an RK4 flow, rolled out (test sample)")
    fig.tight_layout()
    fig.savefig("fno_rk4_time_stepper.png", dpi=150)
    print("\nfigure written to fno_rk4_time_stepper.png")
    plt.show()
