r"""Time-dependent inverse problem, DG: recover a constant diffusivity ``k``.

    du/dt - k u_xx = 0   on  [0, 1],     u = 0 on the boundary,
    u(x, 0) = sin(pi x) + 0.5 sin(3 pi x),

exact solution ``exp(-k pi^2 t) sin(pi x) + 0.5 exp(-9 k pi^2 t) sin(3 pi x)``.
The data are that solution at ``K_TRUE``, read at ``X_OBS`` and at every
``OBS_EVERY``-th step, plus Gaussian noise of standard deviation ``NOISE``
(not the DG solution itself, so the inversion also sees the discretisation
error). From ``K_INIT``, L-BFGS minimises the relative misfit through the
whole time loop. Measured (2026-10-23): ``k = 1.19915`` (relative error
7.1e-4) in three steps from 0.5, the misfit at the noise floor (5.10e-6
against 5.26e-6), 8 steps in 5.2 s.

``k = exp(log_k)``: ``log_k`` is the one field the weak form declares
``trainable(True)``, so the scheme itself is the optimised pytree
(``optimize_pytree`` with ``auto_partition``) and ``k`` stays positive. As in
``1d_heat_equation_parametric.py``, ``get_fields`` hands ``SIPGFlux`` the live
``A = k I``, so the face terms follow ``k`` too.

The scheme is implicit, Crank-Nicolson (``TimeDiscreteDGscheme``): each stage
is a ``GalerkinStage`` solved by the solver of every stationary Galerkin
problem, whose adjoint makes ``scimba.grad`` go through the whole time loop,
as for the FEM time schemes (see
``fem/solve/time_dependent/1d_heat_inverse_variable_coefficient.py``).
"""

import copy
import time

import jax
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.linear_approximation.basis.analytic_bases import local_taylor_basis
from scimba_jax.linear_approximation.basis.general_bases import AnalyticBasis
from scimba_jax.linear_approximation.galerkin.dg.flux import SIPGFlux
from scimba_jax.linear_approximation.galerkin.dg.time_discrete_dg_scheme import (
    TimeDiscreteDGscheme,
)
from scimba_jax.linear_approximation.meshes.cartesian_mesh import cartesian_mesh
from scimba_jax.linear_approximation.variables.variables_dg import VariablesDG
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    auto_combine,
    auto_partition,
)
from scimba_jax.nonlinear_approximation.optimizers.native_optimizers import (
    ScimbaLBfgs,
    optimize_pytree,
)
from scimba_jax.physical_models.abstract_weak_form import AbstractWeakForm
from scimba_jax.time_discrete.butcher_tableau import build_crank_nicolson_tableau
from scimba_jax.utils.scimba_pytree import trainable
from scimba_jax.utils.typing_protocols import NDARRAY_TYPE

jax.config.update("jax_enable_x64", True)

K_TRUE, K_INIT = 1.2, 0.5
N_CELLS, ORDER = 10, 2
T_FINAL, NT = 0.1, 100
DT = T_FINAL / NT
OBS_EVERY = 10  # observations at t = 0.01, 0.02, ..., 0.1
X_OBS = np.linspace(0.1, 0.9, 9)[:, None]
NOISE = 1e-3
N_EPOCHS = 8


def u0(x):
    return scimba.xp.sin(scimba.xp.pi * x) + 0.5 * scimba.xp.sin(3 * scimba.xp.pi * x)


def u_exact(k, t, x):
    return np.exp(-k * np.pi**2 * t) * np.sin(np.pi * x) + 0.5 * np.exp(
        -9 * k * np.pi**2 * t
    ) * np.sin(3 * np.pi * x)


class DiffusionWeakForm(AbstractWeakForm):
    """``du/dt - k u_xx = 0`` with ``k = exp(log_k)``, ``log_k`` learned."""

    log_k: NDARRAY_TYPE = trainable(True)

    def __init__(self, dim: int, log_k: float):
        super().__init__(dim=dim)
        self.log_k = scimba.xp.asarray(log_k)

    def bilinear_form(self, u, v):
        return scimba.xp.exp(self.log_k) * u.gradient("x").dot(v.gradient("x"))

    def linear_form(self, v):
        return v * 0.0

    def get_fields(self, pde_accessor=None):
        log_k, dim = self.log_k, self.dim
        return {
            "A": self._wrap_static_field(
                lambda x: scimba.xp.exp(log_k) * scimba.xp.eye(dim),
                {"x": dim, "mu": 0},
                lambda pytree, x, u_val=None: scimba.xp.exp(log_k) * scimba.xp.eye(dim),
            )
        }


mesh = cartesian_mesh(n_cells=[N_CELLS], quad_order=ORDER + 2)
basis = AnalyticBasis(
    nb_basis=ORDER + 1,
    out_dim=1,
    mesh=mesh,
    local_basis=lambda y, i, m: local_taylor_basis(y, i, m, order=ORDER, out_dim=1),
    basis_type="scalar",
)
variables = VariablesDG(basis=basis, nb_variables=1)


def make_scheme(log_k: float) -> TimeDiscreteDGscheme:
    return TimeDiscreteDGscheme(
        spatial_weak_form_factory=DiffusionWeakForm(dim=1, log_k=log_k),
        variables=variables,
        flux=SIPGFlux(sigma=(ORDER + 1) * (ORDER + 2), h=None),
        butcher_tableau=build_crank_nicolson_tableau(),
        dt=DT,
        dirichlet=lambda x: scimba.xp.zeros(1),
    )


def observe(scheme: TimeDiscreteDGscheme) -> NDARRAY_TYPE:
    """``(n_times, n_obs)``: the DG solution at ``X_OBS``, every ``OBS_EVERY`` steps."""
    _, history = scheme.solve(scheme.initialize(u0), t0=0.0, nt=NT, no_tqdm=True)
    readings = []
    for step in range(OBS_EVERY, NT + 1, OBS_EVERY):
        reader = copy.copy(variables)
        reader.dofsl = history[step]
        readings.append(reader.evaluate(scimba.xp.asarray(X_OBS))[:, 0])
    return scimba.xp.stack(readings)


times = DT * np.arange(OBS_EVERY, NT + 1, OBS_EVERY)
clean = np.stack([u_exact(K_TRUE, t, X_OBS[:, 0]) for t in times])
rng = np.random.default_rng(0)
data = scimba.xp.asarray(clean + NOISE * rng.standard_normal(clean.shape))
data_norm = float(np.mean(clean**2))


def objective(scheme: TimeDiscreteDGscheme) -> NDARRAY_TYPE:
    """Relative mean-square misfit over every observation time and point."""
    return scimba.xp.mean((observe(scheme) - data) ** 2) / data_norm


def diffusivity(scheme: TimeDiscreteDGscheme) -> float:
    return float(scimba.xp.exp(scheme.spatial_weak_form_factory(0.0).log_k))


if __name__ == "__main__":
    # forward check at K_TRUE, against the exact solution (no noise)
    reference = make_scheme(np.log(K_TRUE))
    error = np.max(np.abs(np.asarray(observe(reference)) - clean))
    print(f"forward check at k = {K_TRUE}: max error {error:.2e} at the observations")
    print(f"noise floor of the misfit: {NOISE**2 / data_norm:.2e}")

    scheme = make_scheme(np.log(K_INIT))
    active, _ = auto_partition(scheme)
    n_active = sum(int(scimba.xp.size(a)) for a in scimba.tree_util.tree_leaves(active))
    print(f"active parameters: {n_active} (log k)")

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

    history_k, history_loss = [diffusivity(scheme)], []
    start = time.perf_counter()
    for epoch in range(N_EPOCHS):
        loss, scheme, optimizer = step(scheme, optimizer)
        history_loss.append(float(loss))
        history_k.append(diffusivity(scheme))
        if epoch < 3 or (epoch + 1) % 5 == 0:
            print(
                f"  epoch {epoch + 1:3d}: misfit {float(loss):.3e}, "
                f"k = {history_k[-1]:.6f}"
            )
    seconds = time.perf_counter() - start
    k_found = history_k[-1]
    print(
        f"k recovered: {k_found:.6f} (true {K_TRUE}, start {K_INIT}), relative "
        f"error {abs(k_found - K_TRUE) / K_TRUE:.2e}, {N_EPOCHS} L-BFGS steps "
        f"in {seconds:.1f} s"
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].semilogy(history_loss)
    axes[0].axhline(NOISE**2 / data_norm, ls="--", c="k", label="noise floor")
    axes[0].set_xlabel("L-BFGS step")
    axes[0].set_ylabel("relative misfit")
    axes[0].legend()
    axes[1].plot(history_k, "o-")
    axes[1].axhline(K_TRUE, ls="--", c="k", label="true k")
    axes[1].set_xlabel("L-BFGS step")
    axes[1].set_ylabel("k")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig("1d_heat_inverse_constant_coefficient.png", dpi=120)
    plt.show()
