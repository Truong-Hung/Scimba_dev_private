r"""Benchmarks several optimizers for a simple 1D Poisson problem.

The PDE reads

.. math::

    -\mu \Delta u(x) = f(x), \quad x \in (0, 1), \quad \mu \in (0.5, 1.5),

with homogeneous Dirichlet boundary conditions.

"""

import matplotlib.pyplot as plt
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    NaturalGradientPinnsElliptic,
    PinnsElliptic,
)
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.physical_models.elliptic_pde.linear_order_2 import LinearOrder2PDE
from scimba_torch.plots.plots_nd import plot_abstract_approx_spaces
from scimba_torch.utils.scimba_tensors import LabelTensor

N_EPOCHS = 500
N_COLLOC = 1000
TITLES = ["Adam", "LBFGS", "ssBFGS", "ssBroyden", "ENG"]


def exact_solution(x: LabelTensor, mu: LabelTensor) -> torch.Tensor:
    r"""Exact solution of the PDE.

    It is defined by

    .. math::

        u(x) = \sin(\pi x) \exp(-\mu^2/2).

    Args:
        x: spatial coordinate
        mu: parameter coordinate (not used in this example)

    Returns:
        The exact solution evaluated at (x, mu).
    """
    x_ = x.get_components()
    mu_ = mu.get_components()
    return torch.sin(torch.pi * x_) * torch.exp(-(mu_**2) / 2)


def f_rhs(x: LabelTensor, mu: LabelTensor) -> torch.tensor:
    r"""Right-hand side of the residual.

    It corresponds to the exact solution

    .. math::

        u(x) = \sin(\pi x) \exp(-\mu^2/2).

    Args:
        x: spatial coordinate
        mu: parameter coordinate

    Returns:
        f(x, mu)
    """
    x_ = x.get_components()
    mu_ = mu.get_components()
    return torch.pi**2 * torch.sin(torch.pi * x_) * torch.exp(-(mu_**2) / 2) * mu_


def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
    """Post-processing function to enforce homogeneous Dirichlet boundary conditions.

    Args:
        inputs: The output of the neural network before post-processing.
        x: spatial coordinate
        mu: parameter coordinate (not used in this example)

    Returns:
        The post-processed output, which satisfies the boundary conditions.
    """
    x_ = x.get_components()
    return inputs * x_ * (1 - x_)


def functional_post_processing(
    func, x: torch.Tensor, mu: torch.Tensor, theta: torch.Tensor
) -> torch.Tensor:
    """Post-processing function to enforce homogeneous Dirichlet boundary conditions.

    Args:
        func: The output of the neural network before post-processing.
        x: spatial coordinate
        mu: parameter coordinate (not used in this example)
        theta: parameters of the neural network

    Returns:
        The post-processed output, which satisfies the boundary conditions.
    """
    x_ = x[0]
    return func(x, mu, theta) * x_ * (1 - x_)


def create_pinns(
    i: int = 0, architecture: list = [32]
) -> list[PinnsElliptic | NaturalGradientPinnsElliptic]:
    """Creates and solves projection problems with different optimizers.

    Args:
        i: The index of the training run.
        architecture: The architecture of the neural network.

    Returns:
        A list of optimized PINNs with different optimizers.
    """
    torch.manual_seed(i)

    domain_mu = [[0.5, 1.5]]
    domain_x = Segment1D((0.0, 1.0), is_main_domain=True)

    sampler = TensorizedSampler(
        [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
    )

    def create_space() -> NNxSpace:
        return NNxSpace(
            1,
            1,
            GenericMLP,
            domain_x,
            sampler,
            layer_sizes=architecture,
            post_processing=post_processing,
        )

    def create_pde() -> LinearOrder2PDE:
        return LinearOrder2PDE(create_space(), 1, f=f_rhs)

    def create_pinn(opt: dict) -> PinnsElliptic:
        """Creates a CollocationProjector with the specified optimizer."""
        return PinnsElliptic(create_pde(), optimizers=OptimizerData(opt))

    def create_eng_pinn() -> NaturalGradientPinnsElliptic:
        """Creates a NaturalGradientProjector with the ENG optimizer."""
        return NaturalGradientPinnsElliptic(
            create_pde(), functional_post_processing=functional_post_processing
        )

    pinn_adam = create_pinn({"name": "adam", "optimizer_args": {"lr": 1e-2}})
    pinn_adam.solve(epochs=N_EPOCHS * 2, n_collocation=N_COLLOC)

    pinn_lbfgs = create_pinn({"name": "lbfgs"})
    pinn_lbfgs.solve(epochs=N_EPOCHS, n_collocation=N_COLLOC)

    pinn_ssbfgs = create_pinn({"name": "ssbfgs"})
    pinn_ssbfgs.solve(epochs=N_EPOCHS, n_collocation=N_COLLOC)

    pinn_ssbroyden = create_pinn({"name": "ssbroyden"})
    pinn_ssbroyden.solve(epochs=N_EPOCHS, n_collocation=N_COLLOC)

    pinn_eng = create_eng_pinn()
    pinn_eng.solve(epochs=N_EPOCHS // 2, n_collocation=N_COLLOC)

    projs = [pinn_adam, pinn_lbfgs, pinn_ssbfgs, pinn_ssbroyden, pinn_eng]

    if i == 0:
        plot_abstract_approx_spaces(
            [proj.space for proj in projs],
            domain_x,
            domain_mu,
            loss=[proj.losses for proj in projs],
            error=exact_solution,
            components=[0],
            titles=TITLES,
        )
        plt.show()

    return projs


if __name__ == "__main__":
    n_trainings = 10
    architecture = [16, 16]

    loss_histories = torch.full((n_trainings, 5, 2 * N_EPOCHS), torch.nan)

    for i in range(n_trainings):
        projs = create_pinns(i, architecture)
        for i_proj, prof in enumerate(projs):
            history = torch.tensor(prof.losses.loss_history)
            n_epochs = len(history)
            loss_histories[i, i_proj, :n_epochs] = history

    log_data = torch.log10(loss_histories.clamp(min=1e-9))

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

        for i, mean in enumerate(log_mean):
            mean_ = mean[~np.isnan(mean)]
            n = np.arange(0, len(mean_))
            np.savetxt(
                f"benchmark_data/pinn_log_mean_{TITLES[i]}_{architecture}.csv",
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
                f"benchmark_data/pinn_log_std_{TITLES[i]}_{architecture}.csv",
                np.c_[n, mean_ - std_, mean_ + std_],
                header="epoch,low,high",
                delimiter=",",
                comments="",
            )
