r"""FNO: learning the source -> solution map, with and without a parameter.

Exactly the SAME two cases as ``unet_source_to_solution.py`` (same
manufactured solutions, same draws, same dataset sizes), so that the two
architectures can be compared line by line. The solution :math:`u` is given,
the source is DEDUCED from it analytically, and the inverse map
:math:`f \mapsto u` is learned. No finite differences are involved, so no
discretisation error pollutes the measurement.

**1. 2D Laplacian, no parameter.** On :math:`(0,1)^2`,

.. math::

    u(x,y) = \sum_{k,l} a_{kl}\,\sin(k\pi x)\sin(l\pi y),
    \qquad -\Delta u = \sum_{k,l} a_{kl}\,(k^2+l^2)\pi^2 \sin(k\pi x)\sin(l\pi y).

A plain :class:`FNO` learns :math:`f \mapsto u`. This is the most favourable
case for it: the solution family IS spanned by the first Fourier modes, and
the inverse operator is exactly diagonal there, with symbol
:math:`1/((k^2+l^2)\pi^2)`. In principle the FNO only has to learn that symbol,
which a U-Net must rebuild from stacked local convolutions.

**2. 1D advection-diffusion, parametrised by eps.** On :math:`(0,1)`,

.. math::

    -\varepsilon u'' + u' = f,
    \qquad u(x) = \sum_k a_k \sin(k\pi x),

hence :math:`f = \varepsilon\sum_k a_k (k\pi)^2 \sin(k\pi x)
+ \sum_k a_k\,k\pi\cos(k\pi x)`.

The operator to invert CHANGES with :math:`\varepsilon`: for large
:math:`\varepsilon` diffusion dominates, for small :math:`\varepsilon`
transport does. A :class:`FNOModulated` receives :math:`\mu = \log_{10}\varepsilon`
and modulates :math:`W\cdot\varphi(\mu)` EVERYWHERE: lifting, mode weighting,
channel mixing, projection.

To tell whether the modulation really helps, the same data is also learned by
a plain :class:`FNO`, which does not see :math:`\varepsilon`: the control. It
is WIDENED to a comparable parameter budget, otherwise the comparison would
measure the size of the networks and not the contribution of the parameter.

The example prints the TRAINING and TEST errors for both: their gap is what
separates a network short of capacity from one that overfits, and the two look
alike if only the test error is read.
"""

import jax
import matplotlib.pyplot as plt
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.discrete_no.grid_based.fno import (
    FNO,
    FNOModulated,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.no_projectors import (
    NOProjector,
)

jax.config.update("jax_enable_x64", True)

N_MODES = 4  # Fourier modes of the solution family
N_TRAIN, N_TEST = 256, 64
HIDDEN_CHANNELS = 8  # a small network, on purpose
FNO_MODES = 8  # modes KEPT by the network, twice those of the signal
N_BLOCKS = 3
N_EPOCHS, BATCH_SIZE, LEARNING_RATE = 1200, 32, 3.0e-3


def relative_error(prediction: scimba.xp.ndarray, target: scimba.xp.ndarray) -> float:
    """Relative L2 error over the whole set.

    Args:
        prediction: the predicted values,
        target: the target values.

    Returns:
        the relative error.
    """
    return float(
        scimba.xp.linalg.norm(prediction - target) / scimba.xp.linalg.norm(target)
    )


def train(operator, data, key, label):
    """Train an operator and return the trained projector.

    Args:
        operator: the operator to train,
        data: the dataset passed to NOProjector,
        key: the generator state,
        label: the name displayed in the progress bar.

    Returns:
        the trained projector.
    """
    projector = NOProjector(operator, data, learning_rate=LEARNING_RATE)
    _, projector = projector.project(
        key, operator, N_EPOCHS, batch_size=BATCH_SIZE, tqdm_desc=label
    )
    return projector


# ══════════════════════════════════════════════════════════════════════════════
# 1. 2D Laplacian: -Delta u = f, no parameter
# ══════════════════════════════════════════════════════════════════════════════

N_2D = 64  # fine grid
grid_2d = GridData(2, HypercubeND([(0.0, 1.0), (0.0, 1.0)]), (N_2D, N_2D))
x_2d, y_2d = grid_2d.grid[..., 0], grid_2d.grid[..., 1]

modes = scimba.xp.arange(1, N_MODES + 1)
sin_x = scimba.xp.sin(scimba.xp.pi * modes[:, None, None] * x_2d[None])  # (k, n, n)
sin_y = scimba.xp.sin(scimba.xp.pi * modes[:, None, None] * y_2d[None])  # (l, n, n)
eigenvalues = scimba.xp.pi**2 * (modes[:, None] ** 2 + modes[None, :] ** 2)  # (k, l)


def laplacian_dataset(key, n_samples):
    """Draw solutions and deduce the exact sources.

    Args:
        key: the generator state,
        n_samples: the number of samples.

    Returns:
        the pair (sources, solutions), of shape (n, N, N, 1).
    """
    coefficients = scimba.random.normal(key, (n_samples, N_MODES, N_MODES))
    coefficients = coefficients / (modes[None, :, None] * modes[None, None, :])
    basis = sin_x[:, None] * sin_y[None, :]  # (k, l, n, n)
    solution = scimba.xp.einsum("skl,klxy->sxy", coefficients, basis)
    source = scimba.xp.einsum("skl,kl,klxy->sxy", coefficients, eigenvalues, basis)
    return source[..., None], solution[..., None]


key = scimba.random.key(0)
key, key_train, key_test, key_net, key_fit = scimba.random.split(key, 5)


f_train, u_train = laplacian_dataset(key_train, N_TRAIN)
f_test, u_test = laplacian_dataset(key_test, N_TEST)
# A single constant, read on the training set: the sources are ~100 times
# larger than the solutions (the eigenvalues of the Laplacian).
scale = float(scimba.xp.std(f_train))

print("\n" + "=" * 74)
print("1. 2D LAPLACIAN   -Delta u = f   (plain FNO)")
print("=" * 74)

fno = FNO(
    grid_2d,
    1,
    1,
    key_net,
    n_modes=FNO_MODES,
    hidden_channels=HIDDEN_CHANNELS,
    n_blocks=N_BLOCKS,
    use_coordinates=True,
)
print(f"  grid {N_2D}x{N_2D}, {fno.ndof()} parameters, {N_TRAIN} samples")

projector_2d = train(fno, (f_train / scale, u_train), key_fit, "2D Laplacian")
prediction_2d = projector_2d.evaluate(f_test / scale)

print(f"\n  final loss              : {float(projector_2d.best_loss['total']):.3e}")
print(f"  relative error (test)   : {relative_error(prediction_2d, u_test):.3e}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. 1D advection-diffusion: -eps u'' + u' = f, eps is THE parameter
# ══════════════════════════════════════════════════════════════════════════════

N_1D = 64
grid_1d = GridData(1, HypercubeND([(0.0, 1.0)]), (N_1D,))
x_1d = grid_1d.grid[..., 0]

sin_1d = scimba.xp.sin(scimba.xp.pi * modes[:, None] * x_1d[None])  # (k, n)
cos_1d = scimba.xp.cos(scimba.xp.pi * modes[:, None] * x_1d[None])  # (k, n)
EPS_MIN, EPS_MAX = 1.0e-2, 1.0


def advection_diffusion_dataset(key, n_samples):
    """Draw (solution, eps) and deduce the exact source.

    Args:
        key: the generator state,
        n_samples: the number of samples.

    Returns:
        the triple (sources, parameters, solutions).
    """
    key_a, key_eps = scimba.random.split(key)
    coefficients = scimba.random.normal(key_a, (n_samples, N_MODES)) / modes[None, :]
    # eps drawn log-uniformly: two decades, hence both regimes.
    log_eps = scimba.random.uniform(
        key_eps,
        (n_samples,),
        minval=scimba.xp.log10(EPS_MIN),
        maxval=scimba.xp.log10(EPS_MAX),
    )
    eps = 10.0**log_eps

    solution = scimba.xp.einsum("sk,kx->sx", coefficients, sin_1d)
    diffusion = scimba.xp.einsum(
        "sk,k,kx->sx", coefficients, (scimba.xp.pi * modes) ** 2, sin_1d
    )
    advection = scimba.xp.einsum(
        "sk,k,kx->sx", coefficients, scimba.xp.pi * modes, cos_1d
    )
    source = eps[:, None] * diffusion + advection
    return source[..., None], log_eps[:, None], solution[..., None]


key, key_train, key_test, key_mod, key_plain, key_fit = scimba.random.split(key, 6)

f1_train, mu_train, u1_train = advection_diffusion_dataset(key_train, N_TRAIN)
f1_test, mu_test, u1_test = advection_diffusion_dataset(key_test, N_TEST)
scale_1d = float(scimba.xp.std(f1_train))

print("\n" + "=" * 74)
print("2. 1D ADVECTION-DIFFUSION   -eps u'' + u' = f   (eps = parameter)")
print("=" * 74)

modulated = FNOModulated(
    grid_1d,
    1,
    1,
    key_mod,
    n_modes=FNO_MODES,
    hidden_channels=HIDDEN_CHANNELS,
    n_blocks=N_BLOCKS,
    param_size=1,
    latent_size=8,
    # No coordinates: they come from the declared grid and would fix the
    # resolution, which would forbid section 3.
    use_coordinates=False,
)
# ⚠ The control is WIDENED on purpose. The modulation multiplies each mode
# tensor by latent_size, so at equal hidden_channels the modulated network
# would have ~8 times more weights: its win would then say nothing about the
# modulation, only about the size. The control is widened to a comparable
# budget, and the only remaining difference is that one sees eps and the other
# does not.
plain = FNO(
    grid_1d,
    1,
    1,
    key_plain,
    n_modes=FNO_MODES,
    hidden_channels=3 * HIDDEN_CHANNELS,
    n_blocks=N_BLOCKS,
    use_coordinates=False,
)
print(f"  modulated : {modulated.ndof():6d} parameters (sees eps)")
print(
    f"  control   : {plain.ndof():6d} parameters (does NOT see eps, comparable budget)"
)

projector_mod = train(
    modulated, (f1_train / scale_1d, mu_train, u1_train), key_fit, "modulated"
)
projector_plain = train(plain, (f1_train / scale_1d, u1_train), key_fit, "control")

# Errors on the training AND test sets: their GAP tells what is going on, not
# the test error alone.
train_mod = relative_error(
    projector_mod.evaluate(f1_train / scale_1d, mu_train), u1_train
)
train_plain = relative_error(projector_plain.evaluate(f1_train / scale_1d), u1_train)
error_mod = relative_error(projector_mod.evaluate(f1_test / scale_1d, mu_test), u1_test)
error_plain = relative_error(projector_plain.evaluate(f1_test / scale_1d), u1_test)

print("\n                        training            test      test/training")
print(
    f"  FNO MODULATED:       {train_mod:.3e}    {error_mod:.3e}"
    f"        {error_mod / train_mod:5.1f}x"
)
print(
    f"  FNO control  :        {train_plain:.3e}    {error_plain:.3e}"
    f"        {error_plain / train_plain:5.1f}x"
)
print(
    f"\n  ratio of the TEST errors, control / modulated : {error_plain / error_mod:.1f}x"
)
print(
    "\n  => Read the last column before concluding. If the control fits the\n"
    "     training set AS WELL as or BETTER than the modulated network while\n"
    "     failing on the test set, it is not short of capacity: it OVERFITS. The\n"
    "     modulation then acts as a regularisation: the modulated weights are not\n"
    "     free, they are tied by phi(mu).\n"
    "     Note: eps can in principle be READ from f, the sine modes carrying\n"
    "     eps*a_k*(k.pi)^2 and the cosine modes a_k*k.pi, orthogonal to each\n"
    "     other. The control's task is not ambiguous, only harder."
)

# ══════════════════════════════════════════════════════════════════════════════
# 3. What a U-Net cannot do: change resolution
# ══════════════════════════════════════════════════════════════════════════════

# The weights are indexed by MODE, not by grid point: the same network answers
# on a grid twice as fine, WITHOUT retraining. This is checked on the 1D case,
# by resampling the same solution family.
N_FINE = 128
x_fine = scimba.xp.linspace(0.0, 1.0, N_FINE)
sin_fine = scimba.xp.sin(scimba.xp.pi * modes[:, None] * x_fine[None])
cos_fine = scimba.xp.cos(scimba.xp.pi * modes[:, None] * x_fine[None])

key, key_fine = scimba.random.split(key)
key_a, key_eps = scimba.random.split(key_fine)
coefficients = scimba.random.normal(key_a, (N_TEST, N_MODES)) / modes[None, :]
log_eps_fine = scimba.random.uniform(
    key_eps, (N_TEST,), minval=scimba.xp.log10(EPS_MIN), maxval=scimba.xp.log10(EPS_MAX)
)
eps_fine = 10.0**log_eps_fine
u_fine = scimba.xp.einsum("sk,kx->sx", coefficients, sin_fine)[..., None]
f_fine = (
    eps_fine[:, None]
    * scimba.xp.einsum(
        "sk,k,kx->sx", coefficients, (scimba.xp.pi * modes) ** 2, sin_fine
    )
    + scimba.xp.einsum("sk,k,kx->sx", coefficients, scimba.xp.pi * modes, cos_fine)
)[..., None]

# The TRAINED model lives in the projector, not in "modulated": it is
# projector_mod.operator (or .evaluate(), used everywhere else).
prediction_fine = projector_mod.evaluate(f_fine / scale_1d, log_eps_fine[:, None])
print("\n" + "=" * 74)
print("3. SAME WEIGHTS, GRID TWICE AS FINE (no retraining)")
print("=" * 74)
print(f"  trained on {N_1D} points, evaluated on {N_FINE}:")
print(f"  relative error           : {relative_error(prediction_fine, u_fine):.3e}")
print(
    "  => to compare with the test error above. A U-Net cannot even be\n"
    "     called here: its weights are indexed by pixel."
)

# ══════════════════════════════════════════════════════════════════════════════
# Plots
# ══════════════════════════════════════════════════════════════════════════════

# --- 2D: exact solution, prediction, error, on three samples ----------------

samples_2d = (0, 1, 2)
figure_2d, axes_2d = plt.subplots(
    3, len(samples_2d), figsize=(4.5 * len(samples_2d), 11)
)
X, Y = np.array(x_2d), np.array(y_2d)

for column, sample in enumerate(samples_2d):
    exact = np.array(u_test[sample, ..., 0])
    predicted = np.array(prediction_2d[sample, ..., 0])
    error = np.abs(predicted - exact)
    relative = np.linalg.norm(error) / np.linalg.norm(exact)

    # Exact and predicted share their scale, otherwise the eye compares two
    # different colormaps and sees nothing.
    low = min(exact.min(), predicted.min())
    high = max(exact.max(), predicted.max())
    shared_levels = np.linspace(low, high, 21)

    for row, (field, title, cmap) in enumerate(
        (
            (exact, "exact u", "viridis"),
            (predicted, "predicted u", "viridis"),
            (error, f"|error|  (rel. {relative:.1e})", "magma"),
        )
    ):
        axis = axes_2d[row, column]
        levels = shared_levels if row < 2 else 20
        image = axis.contourf(X, Y, field, levels=levels, cmap=cmap, extend="both")
        figure_2d.colorbar(image, ax=axis, fraction=0.046)
        axis.set_title(f"{title}  (sample {sample})", fontsize=10)
        axis.set_aspect("equal")

figure_2d.suptitle(
    f"FNO, 2D Laplacian, mean relative error over {N_TEST} test cases: "
    f"{relative_error(prediction_2d, u_test):.2e}"
)
plt.tight_layout()
plt.show()

# --- 1D: the three curves, then the pointwise errors -------------------------

prediction_mod = projector_mod.evaluate(f1_test / scale_1d, mu_test)
prediction_plain = projector_plain.evaluate(f1_test / scale_1d)

order = np.argsort(np.array(mu_test[:, 0]))
samples_1d = (order[0], order[len(order) // 2], order[-1])  # small, medium, large eps
figure_1d, axes_1d = plt.subplots(2, len(samples_1d), figsize=(5 * len(samples_1d), 8))
abscissa = np.array(x_1d)

for column, sample in enumerate(samples_1d):
    eps_value = 10.0 ** float(mu_test[sample, 0])
    exact = np.array(u1_test[sample, :, 0])
    modulated_prediction = np.array(prediction_mod[sample, :, 0])
    plain_prediction = np.array(prediction_plain[sample, :, 0])

    top = axes_1d[0, column]
    top.plot(abscissa, exact, "k", lw=2, label="exact")
    top.plot(abscissa, modulated_prediction, "--", lw=1.8, label="FNO modulated")
    top.plot(abscissa, plain_prediction, ":", lw=1.8, label="FNO control")
    top.set_title(rf"$\varepsilon$ = {eps_value:.3f}")
    top.legend(fontsize=8)
    top.grid(alpha=0.3)

    bottom = axes_1d[1, column]
    bottom.semilogy(
        abscissa, np.abs(modulated_prediction - exact) + 1e-16, "--", label="modulated"
    )
    bottom.semilogy(
        abscissa, np.abs(plain_prediction - exact) + 1e-16, ":", label="control"
    )
    bottom.set_title("pointwise |error|", fontsize=10)
    bottom.set_xlabel("x")
    bottom.legend(fontsize=8)
    bottom.grid(alpha=0.3, which="both")

figure_1d.suptitle(
    f"FNO, 1D advection-diffusion, mean relative error over {N_TEST} test "
    f"cases: modulated {error_mod:.2e}   control {error_plain:.2e}"
)
plt.tight_layout()
plt.show()
