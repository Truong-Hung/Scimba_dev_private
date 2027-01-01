r"""Physics fine-tuning of a pre-trained FNO on ONE new input, with adapters.

Setting (what a user does with a physics-informed operator):

1. **Pre-training on a dataset.** A ``PhysicInformedFNO`` (sine basis, unbiased
   projection: ``u = 0`` on the boundary exactly) learns the source -> solution
   map of ``-Delta u = f`` on the unit square from 128 (source, solution) pairs,
   a supervised data loss. The sources are sums of ``sin(k pi x) sin(l pi y)``,
   ``k, l`` in ``{1, 2, 3}``.
2. **Fine-tuning on one new input, with the PHYSICS loss only.** The strong
   residual ``-Delta u - f`` at collocation points, like a PINN: no solution is
   given. The boundary condition is exact (basis), so there is no boundary term.
   Only the adapters of ``fine_tune`` (spectral Tucker) are trained, through the
   batched projector ``ContinuousBatchedProjector``, with ENG (``second_order_options``)
   and, for contrast, SS-BFGS.

Two new inputs: one in the distribution (modes 1-3) and one clearly out of it
(modes 3-5: higher frequencies and a source ~ 10 times larger, so the
pre-trained output has the wrong magnitude).

The comparison rows (full Adam, L-BFGS, FNO from scratch, small PINN, other
adapters, three seeds) are not run here: they are in
``nonlinear_approximation/fine_tuning/doc_math/05_test_cases.html`` and in the
README of this folder.

Run:  python fno_pretrain_then_physics.py   (about 2 minutes on CPU)
"""

# %%
import functools
import sys
import timeit

import jax
import jax.numpy as jnp
import numpy as np

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.neural_operator.data_for_no.grid_data import GridData
from scimba_jax.neural_operator.physic_no.grid_based.field_encoding import (
    interior_rhs_callables,
)
from scimba_jax.neural_operator.physic_no.grid_based.physic_informed_fno import (
    PhysicInformedFNO,
)
from scimba_jax.nonlinear_approximation.approximation_spaces.physic_no_approximation_spaces import (  # noqa: E501
    PhysicNOApproximationSpace,
)
from scimba_jax.nonlinear_approximation.fine_tuning import (
    adapter_summary,
    fine_tune,
    merge_adapters,
    second_order_options,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.continuous_batched_projectors import (
    ContinuousBatchedProjector,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.evaluators import Evaluator
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    n_trainable,
)
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import InteriorResidual
from scimba_jax.physical_models.data_residuals import CollocDataResidual
from scimba_jax.utils.functional_fields import ParametricField
from scimba_jax.utils.scimba_pytree import ScimbaPytree, trainable

jax.config.update("jax_enable_x64", True)

N_GRID, N_MODES_FNO, CHANNELS, N_LAYERS = 32, 8, 8, 4
IN_MODES, OOD_MODES = (1, 2, 3), (3, 4, 5)
N_TRAIN, N_EPOCHS_PRE = 128, 600
N_COLLOC, N_EPOCHS = 200, 30

domain = HypercubeND([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
grid_data = GridData(2, HypercubeND([(0.0, 1.0), (0.0, 1.0)]), (N_GRID, N_GRID))
sensors = grid_data.grid.reshape(-1, 2)
side = scimba.xp.linspace(0.0, 1.0, 41)
EVAL = scimba.xp.stack(scimba.xp.meshgrid(side, side, indexing="ij"), -1).reshape(-1, 2)


# %% The PDE family, the physical model and the network


class StrongLaplacianResidual(InteriorResidual):
    """``-Delta u = f`` pointwise (the sine series is smooth: autodiff to order 2)."""

    def __init__(self, domain, f_rhs=None, model_type="x"):
        super().__init__(domain=domain, size=1, model_type=model_type, f_rhs=f_rhs)

    def construct_residual(self, *variables):
        return -variables[0].laplacian("x")


class LaplacianStrong(AbstractPhysicalModel):
    """Strong residual, plus an optional data loss (pre-training only).

    No boundary residual: the sine basis makes the expansion vanish on it.
    """

    def __init__(self, main_domain, f_rhs=None, data=None, model_type="x"):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {
            main_domain.get_label(): StrongLaplacianResidual(
                main_domain, f_rhs, model_type
            )
        }
        if data is not None:
            self.add_data_residual(
                "data",
                CollocDataResidual(
                    size=1, model_type=model_type, data=data, batchable_args=False
                ),
            )


class UnbiasedProjection(ScimbaPytree):
    """``Q`` without bias, so that ``Q(0) = 0`` and ``u = 0`` on the boundary."""

    weight = trainable(True)

    def __init__(self, in_channels, out_channels, key):
        self.weight = scimba.random.normal(
            key, (in_channels, out_channels)
        ) / scimba.xp.sqrt(in_channels)

    def __call__(self, value):
        return value @ self.weight


def family(modes):
    """``(solution, source)`` of ``sum c_kl sin(k pi x) sin(l pi y)``, c as data."""
    mj = scimba.xp.asarray(np.asarray(modes))
    eig = scimba.xp.pi**2 * (mj[:, None] ** 2 + mj[None, :] ** 2)

    def basis(x):
        return (
            scimba.xp.sin(scimba.xp.pi * mj * x[0])[:, None]
            * scimba.xp.sin(scimba.xp.pi * mj * x[1])[None, :]
        )

    def solution(c, x):
        return scimba.xp.sum(c * basis(x))[None]

    def source(c, x):
        return scimba.xp.sum(c * eig * basis(x))[None]

    return solution, source


def draw(key, n, modes):
    """Series coefficients, decaying as ``1 / (k l)``."""
    mj = scimba.xp.asarray(np.asarray(modes))
    c = scimba.random.normal(key, (n, len(modes), len(modes)))
    return c / (mj[None, :, None] * mj[None, None, :])


def new_fno(key, scale):
    """A fresh ``PhysicInformedFNO`` in its approximation space."""
    key_net, key_projection = scimba.random.split(key)
    operator = PhysicInformedFNO(
        grid_data,
        1,
        1,
        key_net,
        channels=CHANNELS,
        n_modes=N_MODES_FNO,
        n_layers=N_LAYERS,
        basis="sine",
        input_scale=scale,
        projection=UnbiasedProjection(CHANNELS, 1, key_projection),
        final_channel_mlp=False,
        final_activation=False,
    )
    return PhysicNOApproximationSpace(
        dims={"x": 2}, list_models=[operator], model_type="x"
    )


# %% Pre-training on the dataset (supervised, data loss only)


def pretrain():
    """Returns ``(space, sampler, input_scale)``."""
    solution, source = family(IN_MODES)
    coeffs = draw(scimba.random.key(1), N_TRAIN, IN_MODES)
    models = [
        LaplacianStrong(
            domain,
            ParametricField(source, coeffs[i]),
            data=(
                sensors,
                scimba.vmap(functools.partial(solution, coeffs[i]))(sensors),
            ),
        )
        for i in range(N_TRAIN)
    ]
    scale = float(
        scimba.xp.std(
            scimba.xp.stack(
                [
                    scimba.vmap(f)(sensors)
                    for model in models
                    for f in interior_rhs_callables(model)
                ]
            )
        )
    )
    space = new_fno(scimba.random.key(0), scale)
    sampler = TensorizedSampler([DomainSampler(domain)], model_type="x", bc=False)
    projector = ContinuousBatchedProjector(
        models,
        space,
        sampler,
        optimizer="Adam",
        learning_rate=3.0e-3,
        only_data=True,
        weights={"data": [1.0]},
    )
    _, projector = projector.project(
        scimba.random.key(2), space, N_EPOCHS_PRE, 32, n_colloc=0, n_bc_colloc=0,
        n_dl_colloc=sensors.shape[0],
    )  # fmt: skip
    return projector.space, sampler, scale


# %% One new input, and the error measure


class NewInput:
    """One source of the family, its exact solution, and the model solving it."""

    def __init__(self, modes, seed=0):
        self.solution, self.source = family(modes)
        self.c = draw(scimba.random.key(1000 + seed), 1, modes)[0]
        self.reference = scimba.vmap(functools.partial(self.solution, self.c))(EVAL)
        self.fno_model = LaplacianStrong(domain, ParametricField(self.source, self.c))

    def fno_error(self, space):
        betas = space.get_intermediate_values(self.fno_model)
        values = Evaluator(self.fno_model, space).evaluate_variables(
            space, EVAL, *betas
        )
        return float(
            jnp.linalg.norm(values - self.reference) / jnp.linalg.norm(self.reference)
        )


def fine_tune_row(space, sampler, new_input, optimizer, **options):
    """Physics fine-tuning of an adapted space on ``new_input``.

    Returns:
        ``(n_theta, compile seconds, epoch seconds, final space)``.
    """
    projector = ContinuousBatchedProjector(
        [new_input.fno_model], space, sampler, optimizer=optimizer, **options
    )
    counts = dict(n_colloc=N_COLLOC, n_bc_colloc=0, n_dl_colloc=0)
    keys = scimba.random.split(scimba.random.key(100), 2)
    start = timeit.default_timer()
    projector.project(keys[0], space, 1, 1, **counts)  # compilation, discarded
    compile_time = timeit.default_timer() - start
    start = timeit.default_timer()
    _, projector = projector.project(keys[1], space, N_EPOCHS, 1, **counts)
    jax.block_until_ready(jax.tree_util.tree_leaves(projector.space))
    run_time = timeit.default_timer() - start
    return projector.optimizer.n_theta, compile_time, run_time, projector.space


# %% The experiment

if __name__ == "__main__":
    start = timeit.default_timer()
    pre_space, sampler, scale = pretrain()
    print(
        f"pre-training: {N_TRAIN} PDEs, {N_EPOCHS_PRE} Adam epochs, "
        f"{timeit.default_timer() - start:.0f}s, n_theta = {n_trainable(pre_space)}"
    )
    leaves_before = [jnp.array(a) for a in jax.tree_util.tree_leaves(pre_space)]
    adapted = fine_tune(pre_space, None, spectral="spectral_tucker")
    print(adapter_summary(adapted))
    rows = [
        ("spectral_tucker, ENG", "ENG", second_order_options("ENG")),
        ("spectral_tucker, SS-BFGS", "SS-BFGS", {}),
    ]

    finals = {}
    for label, modes in (
        ("OUT of distribution", OOD_MODES),
        ("IN distribution", IN_MODES),
    ):
        print(f"\n### {label} (modes {modes}), {N_EPOCHS} epochs, {N_COLLOC} points")
        new_input = NewInput(modes)
        print(f"pre-trained FNO error: {new_input.fno_error(pre_space):.2e}")
        print(
            f"{'row':26s} {'n_theta':>7s} {'compile':>8s} {'time[s]':>8s} {'error':>9s}"
        )
        for name, optimizer, options in rows:
            n_theta, c_time, r_time, final = fine_tune_row(
                adapted, sampler, new_input, optimizer, **options
            )
            finals[(label, optimizer)] = final
            print(
                f"{name:26s} {n_theta:7d} {c_time:7.1f}s {r_time:8.2f} "
                f"{new_input.fno_error(final):9.2e}",
                flush=True,
            )

    # %% Base untouched, merge reproduces the adapted output
    same = all(
        bool((a == b).all())
        for a, b in zip(leaves_before, jax.tree_util.tree_leaves(pre_space))
    )
    print("\npre-trained FNO untouched:", same)
    new_input = NewInput(OOD_MODES)
    final = finals[("OUT of distribution", "ENG")]
    merged = merge_adapters(final)
    print(
        f"merge (OUT, ENG): n_theta {n_trainable(final)} -> {n_trainable(merged)}, "
        f"error {new_input.fno_error(final):.2e} vs {new_input.fno_error(merged):.2e}"
    )

    # %% Optional figure: python fno_pretrain_then_physics.py --plot
    if "--plot" in sys.argv:
        import matplotlib.pyplot as plt

        n = 41
        reference = np.asarray(new_input.reference).reshape(n, n)

        def predict(sp):
            betas = sp.get_intermediate_values(new_input.fno_model)
            values = Evaluator(new_input.fno_model, sp).evaluate_variables(
                sp, EVAL, *betas
            )
            return np.asarray(values).reshape(n, n)

        before, after = predict(pre_space), predict(final)
        axis = np.linspace(0.0, 1.0, n)
        scale = np.abs(reference).max()
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        panels = (
            (reference, "Exact solution (new input)"),
            (before, f"Pre-trained FNO, error {new_input.fno_error(pre_space):.1e}"),
            (
                after,
                f"After physics fine-tuning, error {new_input.fno_error(final):.1e}",
            ),
        )
        for a, (field, title) in zip(ax, panels):
            image = a.pcolormesh(
                axis, axis, field.T, cmap="RdBu_r", vmin=-scale, vmax=scale
            )
            a.set_title(title)
            a.set_aspect("equal")
            fig.colorbar(image, ax=a)
        plt.tight_layout()
        plt.savefig("fno_pretrain_then_physics.png", dpi=110)
