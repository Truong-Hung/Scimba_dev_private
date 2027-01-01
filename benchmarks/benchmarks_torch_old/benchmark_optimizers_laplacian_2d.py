r"""Benchmark several optimizers.

Problem: 2D Poisson PDE with Dirichlet boundary conditions using PINNs.

.. math::

    -\delta u & = f in \Omega \\
    u & = g on \partial \Omega

where :math:`x = (x_1, x_2) \in \Omega = (0, 1) \times (0, 1)`,
:math:`f` such that :math:`u(x_1, x_2) = \sin(\pi x_1) \sin(\pi x_2)`,
and :math:`g = 0`.

Boundary conditions are enforced weakly.

The neural network used is a simple MLP (Multilayer Perceptron),
and the optimization is done using:
- Adam,
- LBFGS,
- ssBFGS,
- ssBroyden,
- or the energy natural gradient preconditioning of the classical SGD.
"""

import gc

import matplotlib.pyplot as plt
import numpy as np
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    NaturalGradientPinnsElliptic,
    PinnsElliptic,
)
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.physical_models.elliptic_pde.linear_order_2 import LinearOrder2PDE
from scimba_torch.utils.scimba_tensors import LabelTensor

hidden_layer_sizes = [[32], [64], [32, 32], [64, 64]]
# hidden_layer_sizes = [[32], [32, 32], [32, 32, 32]]
n_collocations = [1000]
n_epochs = 1000
n_epochs_ng = 500
nn = 10
algos = ["adam", "lbfgs", "ssbfgs", "ssbroyden", "eng"]
# colors = ["m", "b", "g", "r"]
colors = ["m", "b", "g", "y", "r"]
bc_weight = 40.0

machine = "macm3"

torch.manual_seed(0)


def f_rhs(x: LabelTensor, mu: LabelTensor) -> torch.tensor:
    r"""Right-hand side of the residual.

    Corresponds to the exact solution

    .. math::

        u(x_1,x_2,\mu) = \mu\sin(\pi x_1)\sin(\pi x_2)`.

    Args:
        x: x
        mu: mu

    Returns:
        f(x, mu)
    """
    x1, x2 = x.get_components()
    mu1 = mu.get_components()
    return 2 * mu1 * torch.pi**2 * torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)


domain_x = Square2D([(0.0, 1), (0.0, 1)], is_main_domain=True)
sampler = TensorizedSampler(
    [DomainSampler(domain_x), UniformParametricSampler([(1.0, 1.0 + 1e-5)])]
)


def _postfix_from_parameters(
    layer_sizes=[40, 40], epochs=100, n_collocation=1000, algo="eng"
):
    res = algo[:]
    for size in layer_sizes:
        res += "_%d" % size
    if not n_collocation == 100:
        res += "_%d" % n_collocation
    res += "_%s" % machine
    return res


def _make_pinn(layer_sizes, algo, **kwargs):
    space = NNxSpace(
        1,
        1,
        GenericMLP,
        domain_x,
        sampler,
        layer_sizes=layer_sizes,
        # post_processing=post_processing,
    )
    # pde = Laplacian2DDirichletStrongForm(space, f=f_rhs)
    pde = LinearOrder2PDE(space, 2, f=f_rhs)
    if algo == "adam":
        opt_1 = {
            "name": "adam",
            "optimizer_args": {"lr": 1.8e-2, "betas": (0.9, 0.999)},
        }
        pinn = PinnsElliptic(
            pde, bc_type="weak", optimizers=OptimizerData(opt_1), bc_weight=bc_weight
        )
    elif algo == "lbfgs":
        opt_1 = {
            "name": "lbfgs",
        }
        pinn = PinnsElliptic(
            pde, bc_type="weak", optimizers=OptimizerData(opt_1), bc_weight=bc_weight
        )
    elif algo == "ssbfgs":
        opt_1 = {
            "name": "ssbfgs",
        }
        pinn = PinnsElliptic(
            pde, bc_type="weak", optimizers=OptimizerData(opt_1), bc_weight=bc_weight
        )
    elif algo == "ssbroyden":
        opt_1 = {
            "name": "ssbroyden",
        }
        pinn = PinnsElliptic(
            pde, bc_type="weak", optimizers=OptimizerData(opt_1), bc_weight=bc_weight
        )
    elif algo == "eng":
        pinn = NaturalGradientPinnsElliptic(pde, bc_type="weak", bc_weight=bc_weight)
    else:
        raise NotImplementedError
    return pinn, pde, space


def _solve_laplacian_2d_weak_boundary_conditions(
    layer_sizes=[40, 40],
    epochs=100,
    nn=1,
    n_collocation=1000,
    algo="eng",
    new_solving=False,
    save=True,
    **kwargs,
):
    postfix = _postfix_from_parameters(layer_sizes, epochs, n_collocation, algo)
    print(postfix)
    loss_histories = []
    time_histories = []
    for n in range(nn):
        postfix_n = postfix + "_%d" % n
        pinn, pde, space = _make_pinn(layer_sizes, algo, **kwargs)
        try_load = not new_solving
        load_ok = try_load and pinn.load(__file__, postfix_n)
        solve = (not load_ok) or new_solving
        if solve:
            pinn.solve(
                epochs=epochs,
                n_collocation=n_collocation,
                n_bc_collocation=n_collocation,
                n_ic_collocation=n_collocation,
                verbose=False,
                bool_time=True,
            )
            if save:
                pinn.save(__file__, postfix_n)
            print(postfix_n)
            print(f"Training time: {pinn.training_time:.2f} seconds")
            print(f"Best Loss    : {pinn.best_loss:.2e}")
        loss_histories.append(pinn.losses.loss_history)
        time_histories.append(pinn.training_times)

        dof = pinn.space.ndof

        del pinn
        del pde
        del space

        gc.collect()

    return np.array(loss_histories), np.array(time_histories), dof


def _plot_losses_times(
    axe, losses, times, colors, algo, title, with_legend, with_times=True
):
    for i, lh in enumerate(losses):
        lh_min, lh_average, lh_max = (
            np.min(lh, axis=0),
            np.mean(lh, axis=0),
            np.max(lh, axis=0),
        )
        axe.semilogy(lh_average, label="loss " + algo[i], color=colors[i])
        axe.fill_between(range(len(lh_min)), lh_min, lh_max, alpha=0.2, color=colors[i])

    if with_times:
        axt = axe.twinx()
        for i, th in enumerate(times):
            th_min, th_average, th_max = (
                np.min(th, axis=0),
                np.mean(th, axis=0),
                np.max(th, axis=0),
            )
            axt.plot(
                range(len(th_min)), th_average, label="time " + algo[i], color=colors[i]
            )
            axt.fill_between(
                range(len(th_min)), th_min, th_max, alpha=0.2, color=colors[i]
            )

    if with_legend:
        axe.legend()
        if with_times:
            axt.legend()
    axe.set_title(title)


def _get_and_plot_data_for_benchmark(
    algos,
    n_collocations,
    hidden_layer_sizes,
    n_epochs,
    n_epochs_ng,
    nn,
    colors,
    new_solving=False,
    save=True,
    with_times=True,
    save_fig=True,
    show_fig=False,
):
    nblines = len(n_collocations)
    nbcols = len(hidden_layer_sizes)

    sizeofobjects = [4, 3]
    fig = plt.figure(
        figsize=(sizeofobjects[0] * nbcols, sizeofobjects[1] * nblines),
        layout="constrained",
    )

    index_of_axe = 1

    for nc in n_collocations:
        for hls in hidden_layer_sizes:
            lhs, ths = [], []
            for algo in algos:
                lh, th, dof = _solve_laplacian_2d_weak_boundary_conditions(
                    layer_sizes=hls,
                    epochs=n_epochs_ng if algo in ["eng"] else n_epochs,
                    nn=nn,
                    n_collocation=nc,
                    algo=algo,
                    new_solving=new_solving,
                    save=save,
                )
                lhs.append(lh)
                ths.append(th)

            axe = fig.add_subplot(nblines, nbcols, index_of_axe)

            title = "h. l.: "
            for h in hls:
                title += "%d, " % h
            title += "(%d params), " % dof
            title += "n = %d" % nc

            _plot_losses_times(
                axe,
                lhs,
                ths,
                colors,
                algos,
                title,
                with_legend=(index_of_axe == 1),
                with_times=with_times,
            )

            index_of_axe += 1

    if save_fig:
        figfilename = "benchmark_optimizers_laplacian_2d.png"
        plt.savefig(figfilename, bbox_inches="tight")
        print(f"Figure saved at {figfilename}")

    if show_fig:
        plt.show()

    return fig


fig = _get_and_plot_data_for_benchmark(
    algos,
    n_collocations,
    hidden_layer_sizes,
    n_epochs,
    n_epochs_ng,
    nn,
    colors,
    new_solving=False,
    save=True,
    with_times=False,
    save_fig=True,
    show_fig=False,
)
