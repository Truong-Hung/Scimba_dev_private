r"""Nonlinear anisotropic diffusion on the unit disk: overlap sweep for the FBPINN.

Companion to ``anisotropic_diffusion_2d_fbpinn_disk.py``: same problem, same
collocation points and dof-matched networks, but a single FBPINN decomposition
-- the central disk of radius 0.5 plus its ring, one ``[22, 22]`` MLP each --
swept over the whole admissible range of the overlap parameter, against the
plain PINN ``[32, 32]``.

The overlap widens each raised-cosine window past its own cell, in cell
widths (here the cells are the intervals ``[0, 0.25]`` and ``[0.25, 1]`` of
:math:`q = |x|^2`). The admissible range is ``overlap`` in ``[1, 2]``:

- below 1 the two bumps no longer cover the domain: the raw window sum
  vanishes on open sets around the interface ``q = 0.25``, and the
  normalized windows are NaN there;
- at 1 the windows just tile their cells: there is no blending region across
  the interface, so the two subnetwork solutions are stitched without
  smoothing (and the windows vanish on the interface circle, a measure-zero
  set);
- at 2 each bump already spans its own cell plus the neighbouring cell, so
  larger values only push windows past the adjacent cell.

The default used throughout the repository is ``overlap = 1.5``.
"""

# %%
import timeit

import matplotlib.pyplot as plt

import scimba
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.finite_basis_approximation_spaces import (
    FiniteBasisApproximationSpace,
    make_ring_window_function,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_matrix import (
    ParamMatrixFunction,
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_vectorial import (
    ParamVecFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import (
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.plots.plots_nd import (
    plot_abstract_approx_spaces,
)

N_COLLOC = 1000

DECAY = 16.0
K_PAR, K_PERP = 1.0, 0.2
THETA0 = scimba.xp.pi / 4.0
GAMMA = 5.0

# ── the sweep: the whole admissible range of the overlap parameter ──────────
OVERLAPS = [1.0, 1.25, 1.5, 1.75, 2.0]

EPOCHS_PINN = 1200
EPOCHS_FBPINN = 1100  # the "centre + ring" budget of the companion example
MATRIX_REGULARIZATION = {"PINN": 1e-6, "FBPINN": 1e-5}

# ── dof-matched network sizes: 1 185 / 1 190 parameters ────────────────────
HIDDEN_PINN = [32, 32]
HIDDEN_RING2 = [22, 22]


def k_matrix(theta: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """The anisotropy matrix at diffusion-axis angle ``theta``."""
    c, s = scimba.xp.cos(theta), scimba.xp.sin(theta)
    rot = scimba.xp.array([[c, -s], [s, c]])
    return rot @ scimba.xp.diag(scimba.xp.array([K_PAR, K_PERP])) @ rot.T


def u_exact(xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """The manufactured solution, pointwise, ``x`` of shape (2,)."""
    q = xy[0] ** 2 + xy[1] ** 2
    return (1.0 - q) * xy[0] * scimba.xp.exp(-DECAY * q)


def exact_sol(xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """The manufactured solution on a batch, for the plots."""
    q = xy[:, 0:1] ** 2 + xy[:, 1:2] ** 2
    return (1.0 - q) * xy[:, 0:1] * scimba.xp.exp(-DECAY * q)


def f_rhs(xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """``-div(k(u_ex) grad u_ex)`` of the manufactured solution, by autodiff
    (verified against finite differences)."""

    def flux(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
        return k_matrix(THETA0 + GAMMA * u_exact(x)) @ scimba.grad(u_exact)(x)

    return -scimba.xp.array([scimba.xp.trace(scimba.jacfwd(flux)(xy))])


def post_processing(approx: scimba.xp.ndarray, xy: scimba.xp.ndarray):
    x, y = xy[0:1], xy[1:2]
    return approx * (1.0 - x**2 - y**2)


# ── the model: -div(k(rho) grad rho) = f, k nonlinear in rho ─────────────────


class NonlinearAnisotropicResidual(InteriorResidual):
    """Interior residual for ``-div(k(rho) grad(rho))``, with k nonlinear in rho.

    Args:
        domain: interior volumetric domain.
        f_rhs: right-hand side function.
        model_type: variable type string (default ``"x"``).
    """

    def __init__(self, domain, f_rhs=None, model_type="x"):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Construct the ``-div(k(rho) grad rho)`` residual.

        Args:
            *vars: The network variables (rho).

        Returns:
            The residual as a ParamScalarFunction.
        """
        rho = vars[0]

        def _k(m, x):
            value = scimba.xp.squeeze(rho(m, x))
            return k_matrix(THETA0 + GAMMA * value)

        k_of_rho = ParamMatrixFunction(rho.dims, _k, f_type=rho.f_type)
        # anisotropic_laplacian already carries the minus sign; it is wrapped
        # to keep the size-1 shape the evaluators and plots expect.
        lap = rho.anisotropic_laplacian("x", k_of_rho)
        return ParamScalarFunction(
            rho.dims,
            lambda m, *args: scimba.xp.array([lap(m, *args)]),
            f_type=rho.f_type,
        )


class NonlinearAnisotropicDiffusion(AbstractPhysicalModel):
    """``-div(k(u) grad u) = f`` on a domain, with a strong Dirichlet BC.

    Args:
        main_domain: spatial domain.
        f_rhs: right-hand side function.
        model_type: variable type string (default ``"x"``).
    """

    def __init__(self, main_domain: VolumetricDomain, f_rhs=None, model_type="x"):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {
            self.main_domain.get_label(): NonlinearAnisotropicResidual(
                domain=main_domain, f_rhs=f_rhs, model_type=model_type
            ),
        }


dx = Disk2D([0.0, 0.0], 1.0, is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(dx)], model_type="x", bc=False)

# ── the swept decomposition: central disk + ring, one window per overlap ────
WINDOWS = {
    overlap: make_ring_window_function([0.0, 0.5, 1.0], [False, False], overlap=overlap)
    for overlap in OVERLAPS
}  # (window_function, n_subdomains), n_subdomains = 2 for every overlap

# %%
# ── radial profiles of the windows along the sweep ───────────────────────────

# radii off the cell edges (0, 0.5, 1), where the overlap-1 windows vanish
radii = scimba.xp.arange(1, 200) / 199.0
profile_pts = scimba.xp.stack([radii, scimba.xp.zeros_like(radii)], axis=-1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for overlap, (window, n_sub) in WINDOWS.items():
    all_windows = scimba.vmap(lambda p: window.all(p))(profile_pts)
    axes[0].plot(radii, all_windows[:, 0], label=f"overlap {overlap:g}")
    axes[1].plot(radii, all_windows[:, 1], label=f"overlap {overlap:g}")
for ax, name in zip(axes, ["central disk window", "ring window"]):
    ax.axvline(0.5, color="k", linestyle=":", linewidth=1)
    ax.set_xlabel("r")
    ax.set_title(name)
    ax.legend()
axes[0].set_ylabel("window value")
fig.suptitle("normalized windows of the centre + ring decomposition")
fig.tight_layout()
plt.show()

# %%
# ── the approximations ───────────────────────────────────────────────────────


def make_space(window_function, n_subdomains, hidden_sizes):
    if window_function is None:
        nn = MLP(in_size=2, out_size=1, hidden_sizes=hidden_sizes, key=key)
        return ApproximationSpace(
            {"x": 2},
            [(nn, "scalar", None)],
            model_type="x",
            post_processing=post_processing,
        )
    nets = [
        MLP(in_size=2, out_size=1, hidden_sizes=hidden_sizes, key=key)
        for _ in range(n_subdomains)
    ]
    return FiniteBasisApproximationSpace(
        {"x": 2},
        [(nets, "scalar", None)],
        window_function=window_function,
        model_type="x",
        post_processing=post_processing,
    )


RUNS = {
    "PINN": (None, 1, HIDDEN_PINN, EPOCHS_PINN, MATRIX_REGULARIZATION["PINN"]),
}
for overlap in OVERLAPS:
    window, n_sub = WINDOWS[overlap]
    RUNS[f"FBPINN, overlap {overlap:g}"] = (
        window,
        n_sub,
        HIDDEN_RING2,
        EPOCHS_FBPINN,
        MATRIX_REGULARIZATION["FBPINN"],
    )

# %%
# ── training ─────────────────────────────────────────────────────────────────

n_grid = 200
coords = scimba.xp.linspace(-1.0, 1.0, n_grid)
xx, yy = scimba.xp.meshgrid(coords, coords, indexing="ij")
grid_pts = scimba.xp.stack([xx.ravel(), yy.ravel()], axis=-1)
outside = xx.ravel() ** 2 + yy.ravel() ** 2 > 1.0

results = {}
for label, (window, n_sub, hidden, n_epochs, matrix_reg) in RUNS.items():
    model = NonlinearAnisotropicDiffusion(
        dx, f_rhs=lambda *args: f_rhs(*args), model_type="x"
    )
    key = scimba.random.key(0)
    space = make_space(window, n_sub, hidden)
    pinn = Projector(model, space, sampler, matrix_regularization=matrix_reg)

    start = timeit.default_timer()
    key, pinn = pinn.project(key, space, n_epochs, N_COLLOC, verbose=False)
    end = timeit.default_timer()

    # relative L2 error against the manufactured solution, on a grid
    together = ParamVecFunction.cat(pinn.space.create_variables())
    evaluate = together.vmap_on_physical_variables()
    approx = scimba.xp.asarray(evaluate(pinn.space, grid_pts))[:, 0]
    exact = scimba.xp.asarray(exact_sol(grid_pts))[:, 0]
    gap = scimba.xp.where(outside, 0.0, (approx - exact) ** 2)
    mass = scimba.xp.where(outside, 0.0, exact**2)
    l2_err = float(scimba.xp.sqrt(gap.sum() / mass.sum()))

    results[label] = pinn
    print(
        f"{label:24s} {space.compute_ndof():5d} params, "
        f"{end - start:6.1f} s for {n_epochs} epochs, "
        f"relative L2 error {l2_err:.2e}, "
        f"best loss {float(pinn.best_loss['total']):.2e}"
    )

# %%
# ── comparison panel ─────────────────────────────────────────────────────────

plot_abstract_approx_spaces(
    tuple(pinn.space for pinn in results.values()),
    dx,
    loss=tuple(pinn.losses for pinn in results.values()),
    residual=tuple(pinn.model for pinn in results.values()),
    error=exact_sol,
    title="overlap sweep of the centre + ring FBPINN on the disk",
    titles=tuple(results.keys()),
    draw_contours=True,
    n_drawn_contours=20,
)
plt.show()
