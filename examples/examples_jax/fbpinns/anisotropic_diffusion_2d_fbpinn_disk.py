r"""Nonlinear anisotropic diffusion on the unit disk: PINN vs three FBPINN decompositions.

.. math::

    -\operatorname{div}(k(u) \nabla u) = f \text{ in } \Omega,
    \qquad u = 0 \text{ on } \partial\Omega

where :math:`\Omega` is the unit disk,
:math:`k(u) = R(\theta) \operatorname{diag}(1, 0.2) R(\theta)^T` with
:math:`\theta = \pi/4 + 5 u` (a 5:1 anisotropy whose axis rotates with the
solution value), :math:`f` manufactured from :math:`u = (1 - q) x e^{-16 q}`
by automatic differentiation, and the Dirichlet condition enforced strongly
(:math:`u = (1 - q) \tilde u`).

Four dof-matched approximations (1 185 to 1 348 parameters each): a PINN
``[32, 32]``, and three FBPINN decompositions with one MLP per subdomain --
4 quadrants of the bounding box (``[16, 16]`` each), a central disk of
radius 0.5 plus its ring (``[22, 22]`` each), and that disk plus the ring
split into four quadrant cells (``[14, 14]`` each).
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
    make_cartesian_window_function,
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

# ── per-method epochs (under 20 s of training on CPU each) and Gram damping ──
EPOCHS = {
    "PINN": 1200,
    "FBPINN, 4 quadrants": 850,
    "FBPINN, centre + ring": 1100,
    "FBPINN, centre + 4 ring quadrants": 700,
}
MATRIX_REGULARIZATION = {
    "PINN": 1e-6,
    "FBPINN, 4 quadrants": 1e-6,
    "FBPINN, centre + ring": 1e-5,
    "FBPINN, centre + 4 ring quadrants": 1e-6,
}

# ── dof-matched network sizes: 1 185 / 1 348 / 1 190 / 1 335 parameters ──────
HIDDEN_PINN = [32, 32]
HIDDEN_QUAD = [16, 16]
HIDDEN_RING2 = [22, 22]
HIDDEN_RING5 = [14, 14]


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

# ── the three FBPINN decompositions ─────────────────────────────────────────
window_quad, n_quad = make_cartesian_window_function(
    [(-1.0, 1.0), (-1.0, 1.0)], 2
)  # 4 quadrant boxes of the bounding box
window_ring2, n_ring2 = make_ring_window_function(
    [0.0, 0.5, 1.0], [False, False]
)  # central disk + ring
window_ring5, n_ring5 = make_ring_window_function(
    [0.0, 0.5, 1.0], [False, True]
)  # central disk + 4 quadrant ring cells

# %%
# ── the anisotropy over the manufactured solution ───────────────────────────

n_grid = 200
coords = scimba.xp.linspace(-1.0, 1.0, n_grid)
xx, yy = scimba.xp.meshgrid(coords, coords, indexing="ij")
grid_pts = scimba.xp.stack([xx.ravel(), yy.ravel()], axis=-1)
outside = xx.ravel() ** 2 + yy.ravel() ** 2 > 1.0

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.contourf(
    xx,
    yy,
    scimba.xp.where(
        outside,
        scimba.xp.nan,
        scimba.xp.asarray(exact_sol(grid_pts))[:, 0],
    ).reshape(n_grid, n_grid),
    levels=20,
)
plt.colorbar(im, ax=ax, label="u")
step = 8
sub_pts = grid_pts[::step]
theta_grid = scimba.vmap(lambda p: THETA0 + GAMMA * u_exact(p))(sub_pts)
ax.quiver(
    sub_pts[:, 0],
    sub_pts[:, 1],
    scimba.xp.cos(theta_grid),
    scimba.xp.sin(theta_grid),
    color="k",
    scale=35,
    width=0.003,
)
ax.set_title("manufactured solution and the anisotropy principal axis k(u)")
ax.set_aspect("equal")
fig.tight_layout()
plt.show()

# %%
# ── window functions ─────────────────────────────────────────────────────────

fig, axes = plt.subplots(3, 6, figsize=(24, 12), subplot_kw={"aspect": "equal"})
for ax in axes.ravel():
    ax.set_axis_off()
for row, (name, window, n_sub) in enumerate(
    [
        ("4 quadrants", window_quad, n_quad),
        ("centre + ring", window_ring2, n_ring2),
        ("centre + 4 ring quadrants", window_ring5, n_ring5),
    ]
):
    all_windows = scimba.vmap(lambda p: window.all(p))(grid_pts)
    titles = ["sum of windows"] + [f"window {i}" for i in range(n_sub)]
    for col in range(n_sub + 1):
        field = all_windows.sum(-1) if col == 0 else all_windows[:, col - 1]
        im = axes[row, col].contourf(
            xx,
            yy,
            scimba.xp.where(outside, scimba.xp.nan, field).reshape(n_grid, n_grid),
            levels=20,
        )
        axes[row, col].set_axis_on()
        axes[row, col].set_title(titles[col])
        plt.colorbar(im, ax=axes[row, col])
    axes[row, 0].set_ylabel(name)
fig.suptitle("FBPINN window functions on the disk (overlap 1.5)")
fig.tight_layout()
plt.show()

# %%
# ── the four approximations ─────────────────────────────────────────────────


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
    "PINN": (None, 1, HIDDEN_PINN),
    "FBPINN, 4 quadrants": (window_quad, n_quad, HIDDEN_QUAD),
    "FBPINN, centre + ring": (window_ring2, n_ring2, HIDDEN_RING2),
    "FBPINN, centre + 4 ring quadrants": (window_ring5, n_ring5, HIDDEN_RING5),
}

# %%
# ── training ─────────────────────────────────────────────────────────────────

results = {}
for label, (window, n_sub, hidden) in RUNS.items():
    n_epochs = EPOCHS[label]
    model = NonlinearAnisotropicDiffusion(
        dx, f_rhs=lambda *args: f_rhs(*args), model_type="x"
    )
    key = scimba.random.key(0)
    space = make_space(window, n_sub, hidden)
    pinn = Projector(
        model,
        space,
        sampler,
        matrix_regularization=MATRIX_REGULARIZATION[label],
    )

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
        f"{label:36s} {space.compute_ndof():5d} params, "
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
    title="learning a localized nonlinear-anisotropic solution on the disk",
    titles=tuple(results.keys()),
    draw_contours=True,
    n_drawn_contours=20,
)
plt.show()
