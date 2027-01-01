r"""Time-dependent inverse problem, FEM: recover a variable diffusivity ``k(x)``.

    du/dt - (k(x) u_x)_x = 0   on  [0, 1],     u = 0 on the boundary,
    u(x, 0) = sin(pi x) + 0.5 sin(3 pi x) + 0.25 sin(5 pi x),
    k(x) = 1 + 0.8 exp(-(x - 0.6)^2 / (2 * 0.1^2)).

The data are a FINE FEM solve at the true ``k`` (``N_CELLS_REF`` cells,
``NT_REF`` steps, through scimba's ``EllipticWeakForm`` with ``A = k I``),
read at ``X_OBS`` at ten times, plus Gaussian noise of standard deviation
``NOISE``; the inversion runs on a coarser mesh and time step, so it does not
see its own discretisation in the data.

``k_theta = softplus(MLP(x))``: an ``ApproximationSpace`` held by the weak
form and read through ``get_fields``, as in
``laplacian_inverse_linear_problem.py``. Nothing else is declared, so the
network's weights are the only active parameters, and the scheme itself is the
optimised pytree (``optimize_pytree`` with ``auto_partition``).

The time scheme is implicit Euler (``TimeDiscreteFEscheme``): every stage is a
Galerkin solve with an adjoint (``custom_vjp``), so ``scimba.grad`` goes
through the whole time loop at the cost of one adjoint solve per step. Near
the Dirichlet ends ``u_x`` is small at late times and ``k`` is only weakly
seen there; the error is reported on ``[0.1, 0.9]``.

Measured (2026-10-23, 321 weights): the relative L2 error of ``k`` goes from
0.52 to 0.057 in 150 L-BFGS steps and 0.041 in 400 (9.5 s); the misfit
levels at 1.5e-5, between the noise floor (5.0e-6) and the misfit of the TRUE
``k`` on the coarse scheme (3.1e-5): the network absorbs part of the
discretisation error. The gradient through the 100 implicit steps equals a
central finite difference to eight digits.

``u0`` does not depend on ``k``: it is projected once, outside the objective.
"""

import copy
import time

import jax
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import lagrange_space
from scimba_jax.linear_approximation.galerkin.fem.time_discrete_fe_scheme import (
    TimeDiscreteFEscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_fe import VariablesFE
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)
from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (
    ScimbaLBfgs,
    optimize_pytree,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.physical_models.classical_weakform.diffusion_advection_reaction_weak_form import (  # noqa: E501
    EllipticWeakForm,
)
from scimba_jax.time_discrete.butcher_tableau import build_implicit_euler_tableau
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

jax.config.update("jax_enable_x64", True)

ORDER = 2
N_CELLS, NT = 20, 100  # the inversion
N_CELLS_REF, NT_REF = 80, 400  # the data
T_FINAL = 0.1
N_OBS_TIMES = 10  # t = 0.01, 0.02, ..., 0.1
X_OBS = np.linspace(0.025, 0.975, 39)[:, None]
NOISE = 1e-3
N_EPOCHS = 400
X_ERROR = np.linspace(0.1, 0.9, 81)[:, None]


def u0(x):
    pi = scimba.xp.pi
    return (
        scimba.xp.sin(pi * x)
        + 0.5 * scimba.xp.sin(3 * pi * x)
        + 0.25 * scimba.xp.sin(5 * pi * x)
    )


def k_true(x):
    return 1.0 + 0.8 * scimba.xp.exp(-((x - 0.6) ** 2) / (2 * 0.1**2))


def positive(*args):
    """``softplus``: the diffusivity stays positive whatever the weights."""
    return scimba.nn.softplus(args[0])


class VariableDiffusionWeakForm(AbstractWeakForm):
    """``du/dt - (k u_x)_x = 0``, ``k`` an approximation space (learned)."""

    def __init__(self, dim: int, k: ApproximationSpace):
        super().__init__(dim=dim)
        self.k = k

    def bilinear_form(self, u, v):
        k = self.get_fields()["k"]
        return k * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        return v * 0.0


def make_variables(n_cells: int) -> VariablesFE:
    mesh = cartesian_mesh(n_cells=[n_cells], quad_order=ORDER + 2)
    return lagrange_space(mesh, ORDER, by_logical=False)


def make_scheme(weak_form, variables, nt) -> TimeDiscreteFEscheme:
    return TimeDiscreteFEscheme(
        spatial_weak_form_factory=weak_form,
        variables=variables,
        butcher_tableau=build_implicit_euler_tableau(),
        dt=T_FINAL / nt,
        dirichlet=lambda x: scimba.xp.zeros(1),
    )


def observe(
    scheme: TimeDiscreteFEscheme, nt: int, dofsl_init: NDARRAY_TYPE
) -> NDARRAY_TYPE:
    """``(N_OBS_TIMES, n_obs)``: the solution at ``X_OBS`` at the observation times."""
    _, history = scheme.solve(dofsl_init, t0=0.0, nt=nt, no_tqdm=True)
    every = nt // N_OBS_TIMES
    readings = []
    for step in range(every, nt + 1, every):
        reader = copy.copy(scheme.variables)
        reader.dofsl = history[step]
        readings.append(reader.evaluate(scimba.xp.asarray(X_OBS))[:, 0])
    return scimba.xp.stack(readings)


def diffusivity(scheme: TimeDiscreteFEscheme, x: np.ndarray) -> np.ndarray:
    k = scheme.spatial_weak_form_factory(0.0).k
    return np.asarray(k.evaluate(scimba.xp.asarray(x)))[:, 0]


# %% The data: a fine solve at the true k, plus noise.
reference = make_scheme(
    EllipticWeakForm(dim=1, A=lambda x: k_true(x) * scimba.xp.eye(1)),
    make_variables(N_CELLS_REF),
    NT_REF,
)
clean = np.asarray(observe(reference, NT_REF, reference.initialize(u0)))
rng = np.random.default_rng(0)
data = scimba.xp.asarray(clean + NOISE * rng.standard_normal(clean.shape))
data_norm = float(np.mean(clean**2))

# %% The inversion: k_theta = softplus(MLP(x)) on the coarse scheme.
network = MLP(in_size=1, out_size=1, hidden_sizes=[16, 16], key=scimba.random.key(0))
k_space = ApproximationSpace(
    {"x": 1}, [(network, "scalar", None)], post_processing=positive
)
variables = make_variables(N_CELLS)
dofsl_init = make_scheme(
    VariableDiffusionWeakForm(dim=1, k=k_space), variables, NT
).initialize(u0)


def misfit(scheme: TimeDiscreteFEscheme) -> NDARRAY_TYPE:
    """Relative mean-square misfit over every observation time and point."""
    return scimba.xp.mean((observe(scheme, NT, dofsl_init) - data) ** 2) / data_norm


objective = misfit


if __name__ == "__main__":
    print(f"noise floor of the misfit: {NOISE**2 / data_norm:.2e}")
    truth = EllipticWeakForm(dim=1, A=lambda x: k_true(x) * scimba.xp.eye(1))
    truth_misfit = float(misfit(make_scheme(truth, variables, NT)))
    print(f"misfit of the TRUE k on the coarse scheme: {truth_misfit:.2e}")

    scheme = make_scheme(VariableDiffusionWeakForm(dim=1, k=k_space), variables, NT)
    active, _ = auto_partition(scheme)
    n_active = sum(int(scimba.xp.size(a)) for a in scimba.tree_util.tree_leaves(active))
    n_network = sum(
        int(scimba.xp.size(a)) for a in scimba.tree_util.tree_leaves(network)
    )
    print(f"active parameters: {n_active} (the network has {n_network})")

    optimizer = optimize_pytree(
        ScimbaLBfgs,
        scheme,
        objective,
        partition=auto_partition,
        combine=auto_combine,
        learning_rate=1.0,
    )

    @scimba.jit
    def step(scheme, optimizer):
        losses, scheme, optimizer = optimizer.update(scheme, {})
        return losses["total"], scheme, optimizer

    k_exact = np.asarray(k_true(scimba.xp.asarray(X_ERROR)))[:, 0]

    def k_error(scheme):
        error = diffusivity(scheme, X_ERROR) - k_exact
        return np.linalg.norm(error) / np.linalg.norm(k_exact)

    print(f"start: k relative L2 error on [0.1, 0.9] {k_error(scheme):.2e}")
    history_loss = []
    start = time.perf_counter()
    for epoch in range(N_EPOCHS):
        loss, scheme, optimizer = step(scheme, optimizer)
        history_loss.append(float(loss))
        if epoch < 3 or (epoch + 1) % 50 == 0:
            print(
                f"  epoch {epoch + 1:4d}: misfit {float(loss):.3e}, "
                f"k error {k_error(scheme):.2e}",
                flush=True,
            )
    seconds = time.perf_counter() - start
    print(
        f"k recovered: relative L2 error {k_error(scheme):.2e} on [0.1, 0.9], "
        f"misfit {history_loss[-1]:.2e}, {N_EPOCHS} L-BFGS steps in {seconds:.1f} s"
    )

    x_plot = np.linspace(0.0, 1.0, 201)[:, None]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    k_plot = np.asarray(k_true(scimba.xp.asarray(x_plot)))
    axes[0].plot(x_plot, k_plot, "k--", label="true k")
    axes[0].plot(x_plot, diffusivity(scheme, x_plot), label="recovered k")
    axes[0].set_xlabel("x")
    axes[0].legend()
    axes[1].semilogy(history_loss)
    axes[1].axhline(NOISE**2 / data_norm, ls="--", c="k", label="noise floor")
    axes[1].set_xlabel("L-BFGS step")
    axes[1].set_ylabel("relative misfit")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig("1d_heat_inverse_variable_coefficient.png", dpi=120)
    plt.show()
