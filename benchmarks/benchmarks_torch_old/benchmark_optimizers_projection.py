"""Benchmarks several optimizers for a simple function fit."""

from typing import Tuple

import matplotlib.pyplot as plt
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
    NaturalGradientProjector,
)
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.plots.plots_nd import plot_abstract_approx_spaces
from scimba_torch.utils.scimba_tensors import LabelTensor

N_EPOCHS = 500
N_COLLOC = 1000
TITLES = ["Adam", "LBFGS", "ssBFGS", "ssBroyden", "ENG"]


def f(x: LabelTensor, mu: LabelTensor) -> Tuple[torch.Tensor]:
    """Function to be fitted by the projection methods."""
    x = x.get_components()
    th_p = torch.tanh(5 * (x + torch.pi / 2))
    th_m = torch.tanh(5 * (x - torch.pi / 2))
    return (th_p - th_m) / 2


def create_projs(
    i: int = 0, architecture: list = [32]
) -> list[CollocationProjector | NaturalGradientProjector]:
    """Creates and solves projection problems with different optimizers.

    Args:
        i: The index of the training run.
        architecture: The architecture of the neural network.

    Returns:
        A list of optimized projectors with different optimizers.
    """
    torch.manual_seed(42 + i)

    domain_mu = []
    domain_x = Segment1D((-torch.pi, torch.pi), is_main_domain=True)

    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )

    def create_projector(opt: dict) -> CollocationProjector:
        """Creates a CollocationProjector with the specified optimizer."""
        space = NNxSpace(1, 0, GenericMLP, domain_x, sampler, layer_sizes=architecture)

        return CollocationProjector(
            space, f, optimizers=OptimizerData(opt), bool_preconditioner=False
        )

    def create_eng_projector() -> NaturalGradientProjector:
        """Creates a NaturalGradientProjector with the ENG optimizer."""
        space = NNxSpace(1, 0, GenericMLP, domain_x, sampler, layer_sizes=architecture)

        return NaturalGradientProjector(
            space,
            f,
            matrix_regularization=1e-6,
            adaptive_matrix_regularization=True,
            use_lstsq=False,
        )

    proj_adam = create_projector({"name": "adam", "optimizer_args": {"lr": 1e-2}})
    proj_adam.solve(epochs=N_EPOCHS * 2, n_collocation=N_COLLOC)

    proj_lbfgs = create_projector({"name": "lbfgs"})
    proj_lbfgs.solve(epochs=N_EPOCHS, n_collocation=N_COLLOC)

    proj_ssbfgs = create_projector({"name": "ssbfgs"})
    proj_ssbfgs.solve(epochs=N_EPOCHS, n_collocation=N_COLLOC)

    proj_ssbroyden = create_projector({"name": "ssbroyden"})
    proj_ssbroyden.solve(epochs=N_EPOCHS, n_collocation=N_COLLOC)

    proj_eng = create_eng_projector()
    proj_eng.solve(epochs=N_EPOCHS // 2, n_collocation=N_COLLOC)

    projs = [proj_adam, proj_lbfgs, proj_ssbfgs, proj_ssbroyden, proj_eng]

    if i == 0:
        plot_abstract_approx_spaces(
            [proj.space for proj in projs],
            domain_x,
            domain_mu,
            loss=[proj.losses for proj in projs],
            solution=lambda x, mu: torch.cat([f(x, mu)], dim=-1),
            error=lambda x, mu: torch.cat([f(x, mu)], dim=-1),
            components=[0],
            titles=TITLES,
        )
        plt.show()

    return projs


if __name__ == "__main__":
    n_trainings = 10
    architecture = [6, 6]

    loss_histories = torch.full((n_trainings, 5, 2 * N_EPOCHS), torch.nan)

    for i in range(n_trainings):
        projs = create_projs(i, architecture)
        for i_proj, prof in enumerate(projs):
            history = torch.tensor(prof.losses.loss_history)
            n_epochs = len(history)
            loss_histories[i, i_proj, :n_epochs] = history

    log_data = torch.log10(loss_histories.clamp(min=1e-15))

    log_mean = log_data.mean(dim=0).numpy()
    log_std = log_data.std(dim=0).numpy()

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.tab10.colors

    for i_proj in range(5):
        x = range(2 * N_EPOCHS)
        m = log_mean[i_proj]
        s = log_std[i_proj]

        ax.plot(x, m, color=colors[i_proj], lw=2.5, label=f"{TITLES[i_proj]}")
        ax.fill_between(x, m - s, m + s, color=colors[i_proj], alpha=0.2)

    ax.set_title(f"loss histories (mean ± std) over {n_trainings} trainings")
    ax.legend(loc="lower right", fontsize="small")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    if save_data_files := True:

        import os

        import numpy as np

        os.makedirs("benchmark_data", exist_ok=True)

        arch_str = "".join(map(str, architecture))

        for i, mean in enumerate(log_mean):
            mean_ = mean[~np.isnan(mean)]
            n = np.arange(0, len(mean_))
            np.savetxt(
                f"benchmark_data/proj_log_mean_{TITLES[i]}_{arch_str}.csv",
                np.c_[n, mean_],
                header="epoch,loss",
                delimiter=",",
                comments="",
            )

        for i, (mean, std) in enumerate(zip(log_mean, log_std)):
            mean_ = mean[~np.isnan(mean)]
            std_ = std[~np.isnan(mean)]
            n = np.arange(0, len(mean_))
            np.savetxt(
                f"benchmark_data/proj_log_std_{TITLES[i]}_{arch_str}.csv",
                np.c_[n, mean_ - std_, mean_ + std_],
                header="epoch,low,high",
                delimiter=",",
                comments="",
            )
