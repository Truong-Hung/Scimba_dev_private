r"""Pre-training a parametric PINN on boundary layers, then specialising it to a thin one.

Problem. A convection-diffusion equation with a boundary layer at :math:`x_1 = 1`,

.. math::

    -\varepsilon \Delta u + \partial_{x_1} u = f \text{ in } \Omega = (-1, 1)^2,
    \quad u = 0 \text{ on } \partial\Omega,

with the manufactured solution
:math:`u(x_1, x_2) = \cos(\pi x_2 / 2)\, g_\varepsilon(x_1)`,
:math:`g_\varepsilon(x_1) = \frac{1 + x_1}{2} - \frac{e^{(x_1 - 1)/\varepsilon} - e^{-2/\varepsilon}}{1 - e^{-2/\varepsilon}}`
(a ramp that drops to zero in a layer of width :math:`\varepsilon` at
:math:`x_1 = 1`) and :math:`f = -\varepsilon \Delta u + \partial_{x_1} u` by automatic
differentiation. The parameter is :math:`\mu = \log_{10} \varepsilon`. Boundary
conditions are weak. The residual is the scimba ``GeneralElliptic`` model
(diffusion ``A``, advection ``b``); nothing is hand-written.

Why training from scratch is hard. The layer is thin (:math:`\varepsilon = 0.015`
at the target, :math:`g' \sim 1/\varepsilon \approx 70`, :math:`g'' \sim 4500`): the
strong residual is dominated by a few collocation points inside the layer, and a
small network trained from the default initialisation first fits the smooth ramp
and fails to concentrate its features in the layer.

What is pre-trained. One MLP :math:`(x, \mu) \mapsto u` on the whole range
:math:`\varepsilon \in [0.03, 0.3]` (thicker layers, easier), with ENG
(``second_order_options("ENG")``). It carries the structure shared by all the
layers (ramp, layer at :math:`x_1 = 1`, profile in :math:`x_2`).

What is fine-tuned. At :math:`\mu^* = \log_{10} 0.015` (a layer thinner than any
pre-training one, an extrapolation) the same ``Projector`` with a degenerate
parameter box (every sample is :math:`\mu^*`), on:

* PiSSA adapters (``fine_tune(space, "pissa", r=...)``): the base weights are
  frozen, only the low-rank factors are trained. PiSSA starts from the dominant
  singular directions of each layer, which is the natural choice to move the
  existing features (here: sharpen the layer) with few weights;
* the same start with all the weights trained (full fine-tuning);
* a small non-parametric PINN trained from scratch at :math:`\mu^*`, with the same
  optimizer (ENG), the same collocation points and the same number of epochs.

What to look at in the output: the relative :math:`L^2` error of each row after the
same number of epochs, the number of trained weights (``n_theta``), the run time
(compilation reported apart), and ``adapter_summary`` (which layers are adapted,
the gauge kernel of the Gram matrix handled by the damping). Single seed, float64,
CPU.

Run:  python boundary_layer_specialisation.py   (a few minutes)
"""

# %%
import sys
import timeit

import jax
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.fine_tuning import (
    adapter_summary,
    fine_tune,
    second_order_options,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.elliptic_pde.general_elliptic import GeneralElliptic

jax.config.update("jax_enable_x64", True)

# %% Hyperparameters
BOX = [(float(np.log10(0.03)), float(np.log10(0.3)))]  # mu = log10(eps)
EPS_STAR = 0.015
MU_STAR = float(np.log10(EPS_STAR))
N_PRETRAIN = 500
N_FINE_TUNE = 100
CHUNK = 20
N_COLLOC = 2000
N_BC_COLLOC = 2000
WEIGHTS = {"interior": [1.0], "boundary": [40.0]}
PI = scimba.xp.pi


# %% Exact solution and PDE data
def exact_sol(xy, mu):
    x, y = xy[..., 0:1], xy[..., 1:2]
    eps = 10.0 ** mu[0]
    layer = (scimba.xp.exp((x - 1.0) / eps) - scimba.xp.exp(-2.0 / eps)) / (
        1.0 - scimba.xp.exp(-2.0 / eps)
    )
    return scimba.xp.cos(0.5 * PI * y) * (0.5 * (1.0 + x) - layer)


def f_rhs(xy, mu):
    grad = jax.grad(lambda z: exact_sol(z, mu)[0])(xy)
    hess = jax.hessian(lambda z: exact_sol(z, mu)[0])(xy)
    eps = 10.0 ** mu[0]
    return (-eps * (hess[0, 0] + hess[1, 1]) + grad[0])[None]


def diffusion(x, mu):
    return 10.0 ** mu[0] * scimba.xp.eye(2)


def advection(x, mu):
    return scimba.xp.array([1.0, 0.0])


def make_model(dx, mu_fixed=None):
    """Convection-diffusion model, parametric (``x_mu``) or at one fixed mu."""
    if mu_fixed is None:
        return GeneralElliptic(
            dx,
            model_type="x_mu",
            f_rhs=f_rhs,
            bc="weak",
            A=diffusion,
            b=advection,
            alpha=0.0,
            beta=1.0,
        )
    mu_f = scimba.xp.asarray([mu_fixed])
    return GeneralElliptic(
        dx,
        model_type="x",
        f_rhs=lambda xy: f_rhs(xy, mu_f),
        bc="weak",
        A=10.0**mu_fixed * scimba.xp.eye(2),
        b=lambda x: scimba.xp.array([1.0, 0.0]),
        alpha=0.0,
        beta=1.0,
    )


def rel_l2_error(space, mu, n=60):
    t = scimba.xp.linspace(-1.0, 1.0, n)
    xy = scimba.xp.stack(scimba.xp.meshgrid(t, t), -1).reshape(-1, 2)
    if space.dims.get("mu", 0):
        mus = scimba.xp.tile(scimba.xp.asarray([mu])[None, :], (xy.shape[0], 1))
        u = space.evaluate(xy, mus)
    else:
        u = space.evaluate(xy)
    ex = scimba.xp.stack([exact_sol(p, scimba.xp.asarray([mu]))[0] for p in xy])[
        :, None
    ]
    return float(scimba.xp.linalg.norm(u - ex) / scimba.xp.linalg.norm(ex))


def train_by_chunks(projector, key, n_epochs, mu):
    """Runs the projector by chunks; returns the error curve and the timings."""
    times, errors = [], []
    for _ in range(n_epochs // CHUNK):
        start = timeit.default_timer()
        key, projector = projector.project(
            key, projector.space, CHUNK, N_COLLOC, N_BC_COLLOC
        )
        times.append(timeit.default_timer() - start)
        errors.append(rel_l2_error(projector.space, mu))
    compile_time = max(times[0] - float(np.median(times[1:])), 0.0)
    run_time = float(np.sum(times)) - compile_time
    return key, projector, errors, run_time, compile_time


ROWS = []


def report(label, n_theta, errors, run_time, compile_time):
    ROWS.append((label, n_theta, errors[0], errors[-1], run_time, compile_time))


# %% Pre-training over the range of layer widths
dx = Square2D([(-1.0, 1.0), (-1.0, 1.0)], is_main_domain=True)
model = make_model(dx)
eng = second_order_options("ENG")

print("@@@@@@@@@@@@@@@ parametric pre-training with ENG @@@@@@@@@@@@@@@@@@@@@")
key = scimba.random.key(0)
key, key_net = scimba.random.split(key)
nn = MLP(in_size=3, out_size=1, hidden_sizes=[32, 32, 32], key=key_net)
space = ApproximationSpace({"x": 2, "mu": 1}, [(nn, "scalar", 3)], model_type="x_mu")
sampler = TensorizedSampler([DomainSampler(dx), UniformParametricSampler(BOX)], bc=True)
pre = Projector(model, space, sampler, optimizer="ENG", weights=WEIGHTS, **eng)
start = timeit.default_timer()
for _ in range(N_PRETRAIN // 100):
    key, pre = pre.project(key, pre.space, 100, N_COLLOC, N_BC_COLLOC)
    print("  epochs %d" % ((_ + 1) * 100), flush=True)
t_pre = timeit.default_timer() - start
base = pre.space
print("n_theta %d, %d epochs, %.1f s" % (n_trainable(base), N_PRETRAIN, t_pre))
for eps in (0.3, 0.1, 0.03):
    print(
        "pre-trained, eps = %.3f (in the range): error %.1e"
        % (eps, rel_l2_error(base, float(np.log10(eps))))
    )
err_before = rel_l2_error(base, MU_STAR)
print("pre-trained, eps = %.3f (target, outside): error %.1e" % (EPS_STAR, err_before))

# %% Specialisation at the thin layer
print("\n@@@@@@@@@@@@@@@ fine-tuning at eps = %.3f @@@@@@@@@@@@@@@@@@@@@" % EPS_STAR)
point_sampler = TensorizedSampler(
    [DomainSampler(dx), UniformParametricSampler([(MU_STAR, MU_STAR)])], bc=True
)
for label, targets, cfg in [
    ("PiSSA r=2 (layers 1, 2)", [1, 2], {"r": 2}),
    ("PiSSA r=4 (all layers)", None, {"r": 4}),
]:
    adapted = fine_tune(base, "pissa", targets=targets, key=key, **cfg)
    if label.startswith("PiSSA r=4"):
        print(adapter_summary(adapted))
    ft = Projector(
        model, adapted, point_sampler, optimizer="ENG", weights=WEIGHTS, **eng
    )
    key, ft, e, t, c = train_by_chunks(ft, key, N_FINE_TUNE, MU_STAR)
    report(label, n_trainable(adapted), e, t, c)

full = Projector(model, base, point_sampler, optimizer="ENG", weights=WEIGHTS, **eng)
key, full, e, t, c = train_by_chunks(full, key, N_FINE_TUNE, MU_STAR)
report("all weights, same start", n_trainable(base), e, t, c)

# %% The reference: a small PINN from scratch at mu*
small_model = make_model(dx, MU_STAR)
small_sampler = TensorizedSampler([DomainSampler(dx)], bc=True)
for n_epochs in (N_FINE_TUNE, N_PRETRAIN):
    key, key_net = scimba.random.split(key)
    small_nn = MLP(in_size=2, out_size=1, hidden_sizes=[22, 22, 16], key=key_net)
    small = ApproximationSpace({"x": 2}, [(small_nn, "scalar", None)], model_type="x")
    scratch = Projector(
        small_model, small, small_sampler, optimizer="ENG", weights=WEIGHTS, **eng
    )
    key, scratch, e, t, c = train_by_chunks(scratch, key, n_epochs, MU_STAR)
    report("small PINN from scratch, %d epochs" % n_epochs, n_trainable(small), e, t, c)

# %% Summary
print(
    "\nrelative L2 error at eps = %.3f (parametric network before: %.1e)"
    % (EPS_STAR, err_before)
)
print(
    "%-36s %8s %12s %12s %10s %9s"
    % ("row", "n_theta", "err @20 ep", "err final", "run [s]", "comp [s]")
)
for label, n_theta, e0, e1, rt, ct in ROWS:
    print("%-36s %8d %12.1e %12.1e %10.2f %9.2f" % (label, n_theta, e0, e1, rt, ct))

# %% Optional figure: python boundary_layer_specialisation.py --plot
if "--plot" in sys.argv:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FormatStrFormatter

    n = 160
    t = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(t, t)
    xy = scimba.xp.asarray(np.stack([X.ravel(), Y.ravel()], 1))
    mu_star = scimba.xp.asarray([MU_STAR])
    exact = np.asarray(scimba.xp.stack([exact_sol(p, mu_star)[0] for p in xy]))
    exact = exact.reshape(n, n)

    def evaluate(sp):
        if sp.dims.get("mu", 0):
            mus = scimba.xp.tile(mu_star[None, :], (xy.shape[0], 1))
            return np.asarray(sp.evaluate(xy, mus)).reshape(n, n)
        return np.asarray(sp.evaluate(xy)).reshape(n, n)

    before, after = evaluate(base), evaluate(ft.space)  # ft: the last PiSSA row (r=4)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    i = n // 2
    ax[0].plot(t, exact[i], "k-", lw=2, label="exact")
    ax[0].plot(t, before[i], "C3--", lw=1.8, label="pre-trained (before)")
    ax[0].plot(t, after[i], "C0-", lw=1.4, label="fine-tuned (after)")
    ax[0].set_xlabel("$x_1$")
    ax[0].set_title("Section at $x_2 = 0$, $\\varepsilon = 0.015$")
    ax[0].legend(fontsize=8, loc="upper left")
    errors = [np.abs(before - exact), np.abs(after - exact)]
    titles = ("|error| before (pre-trained)", "|error| after (PiSSA adapters)")
    for a, e, title in zip(ax[1:], errors, titles):
        vmax = e.max()
        vmin = max(e[e > 0].min(), vmax * 1e-4)  # four decades at most
        image = a.pcolormesh(
            X,
            Y,
            np.maximum(e, vmin),
            norm=LogNorm(vmin=vmin, vmax=vmax),
            cmap="magma_r",
        )
        a.set_title(title + ", log scale")
        a.set_aspect("equal")
        colorbar = fig.colorbar(image, ax=a)
        colorbar.formatter = FormatStrFormatter("%.0e")
        colorbar.update_ticks()
    plt.tight_layout()
    plt.savefig("boundary_layer_specialisation.png", dpi=110)
