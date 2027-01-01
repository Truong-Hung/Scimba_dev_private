r"""Benchmark natural gradients algorithms on 2D Poisson PDE.

.. math::

    -\delta u & = f in \Omega

where :math:`x = (x_1, x_2) \in \Omega = (0, 1) \times (0, 1)`,
:math:`f` such that :math:`u(x_1, x_2) = \sin(2\pi x_1) \sin(2\pi x_2)`,
and :math:`g = 0`.

The optimization is done using:
- Natural Gradient Descent,
- Sketchy Natural Gradient Descent,
- Anagram.

Hidden layer sizes of the MLP and number of sample points vary.
"""

# %%
import gc

import matplotlib.pyplot as plt
import numpy as np
import torch

import scimba_torch
from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    AnagramPinnsElliptic,
    NaturalGradientPinnsElliptic,
    NystromNaturalGradientPinnsElliptic,
    SketchyNaturalGradientPinnsElliptic,
)
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian2DDirichletStrongForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

hidden_layer_sizes = [[32], [64], [32, 32], [64, 64]]
# hidden_layer_sizes = [[32], [64]]
n_collocations = [100, 1000]
N = 10
N_EPOCHS_NG = 100

SAVE_FIG = True
SHOW_FIG = False

device = "macm3"
# device="v100"
# device="mi210"

scimba_torch.set_verbosity(True)
scimba_torch.set_verbosity(False)

torch.manual_seed(0)


def f_rhs(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    return 2 * torch.pi**2 * torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)


def f_bc(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return x1 * 0.0


def exact_sol(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    return torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)


class Laplacian2DDirichletStrongFormNoParam(Laplacian2DDirichletStrongForm):
    def operator(self, w, x, mu):
        u = w.get_components()
        u_x, u_y = self.grad(u, x)
        u_xx, _ = self.grad(u_x, x)
        _, u_yy = self.grad(u_y, x)
        return -(u_xx + u_yy)

    def functional_operator(self, func, x, mu, theta):
        grad_u = torch.func.jacrev(func, 0)
        hessian_u = torch.func.jacrev(grad_u, 0, chunk_size=None)(x, mu, theta)
        return -(hessian_u[..., 0, 0] + hessian_u[..., 1, 1])


domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(domain_x), UniformParametricSampler([])])


def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    return inputs * (x1 + 1) * (1 - x1) * (x2 + 1) * (1 - x2)


def functional_post_processing(u, xy, mu, theta):
    return u(xy, mu, theta) * (xy[0] + 1) * (1 - xy[0]) * (xy[1] + 1) * (1 - xy[1])


def postfix_from_parameters(
    layer_sizes=[40, 40], epochs=100, n_collocation=1000, algo="ENG"
):
    res = algo[:]
    for size in layer_sizes:
        res += "_%d" % size
    if not n_collocation == 100:
        res += "_%d" % n_collocation
    res += "_%s" % device
    return res


def make_pinn(layer_sizes, algo, single_pass=False, diagonalize=True):
    space = NNxSpace(
        1,
        0,
        GenericMLP,
        domain_x,
        sampler,
        layer_sizes=layer_sizes,
        post_processing=post_processing,
    )
    pde = Laplacian2DDirichletStrongFormNoParam(space, f=f_rhs, g=f_bc)
    if algo == "ENG":
        pinn = NaturalGradientPinnsElliptic(
            pde, bc_type="strong", functional_post_processing=functional_post_processing
        )
    elif algo == "ANA":
        pinn = AnagramPinnsElliptic(
            pde, bc_type="strong", functional_post_processing=functional_post_processing
        )
    elif algo == "SNG":
        pinn = SketchyNaturalGradientPinnsElliptic(
            pde,
            bc_type="strong",
            functional_post_processing=functional_post_processing,
            single_pass=single_pass,
            diagonalize=diagonalize,
        )
    else:
        pinn = NystromNaturalGradientPinnsElliptic(
            pde,
            bc_type="strong",
            functional_post_processing=functional_post_processing,
        )
    return pinn, pde, space


def solve_laplacian_2d_strong_boundary_conditions(
    layer_sizes=[40, 40],
    epochs=100,
    n_solves=1,
    n_collocation=1000,
    algo="ENG",
    single_pass=False,
    diagonalize=True,
    new_solving=False,
    save=True,
):
    postfix = postfix_from_parameters(layer_sizes, epochs, n_collocation, algo)
    # print(postfix)
    loss_histories = []
    time_histories = []
    for n in range(n_solves):
        postfix_n = postfix + "_%d" % n
        pinn, pde, space = make_pinn(layer_sizes, algo, single_pass, diagonalize)
        try_load = not new_solving
        load_ok = try_load and pinn.load(__file__, postfix_n)
        solve = (not load_ok) or new_solving
        if solve:
            pinn.solve(
                epochs=epochs,
                n_collocation=n_collocation,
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


def plot_losses_times(axe, losses, times, colors, algo, title, with_legend):
    for i, lh in enumerate(losses):
        lh_min, lh_average, lh_max = (
            np.min(lh, axis=0),
            np.mean(lh, axis=0),
            np.max(lh, axis=0),
        )
        axe.semilogy(lh_average, label="loss " + algo[i], color=colors[i])
        axe.fill_between(range(len(lh_min)), lh_min, lh_max, alpha=0.2, color=colors[i])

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
        axt.fill_between(range(len(th_min)), th_min, th_max, alpha=0.2, color=colors[i])

    if with_legend:
        axe.legend()
        axt.legend()
    axe.set_title(title)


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
        lh_nng, th_nng, dof = solve_laplacian_2d_strong_boundary_conditions(
            layer_sizes=hls,
            epochs=N_EPOCHS_NG,
            n_solves=N,
            n_collocation=nc,
            algo="NNG",
            new_solving=False,
        )

        lh_sng, th_sng, dof = solve_laplacian_2d_strong_boundary_conditions(
            layer_sizes=hls,
            epochs=N_EPOCHS_NG,
            n_solves=N,
            n_collocation=nc,
            algo="SNG",
        )

        lh_ana, th_ana, _ = solve_laplacian_2d_strong_boundary_conditions(
            layer_sizes=hls,
            epochs=N_EPOCHS_NG,
            n_solves=N,
            n_collocation=nc,
            algo="ANA",
        )

        if (len(hls) >= 2) and (hls[0] == 64):
            N = 2
        lh_ENG, th_ENG, _ = solve_laplacian_2d_strong_boundary_conditions(
            layer_sizes=hls,
            epochs=N_EPOCHS_NG,
            n_solves=N,
            n_collocation=nc,
            algo="ENG",
        )

        axe = fig.add_subplot(nblines, nbcols, index_of_axe)

        title = "h. l.: "
        for h in hls:
            title += "%d, " % h
        title += "(%d params), " % dof
        title += "n = %d" % nc

        plot_losses_times(
            axe,
            [lh_nng, lh_sng, lh_ENG, lh_ana],
            [th_nng, th_sng, th_ENG, th_ana],
            ["m", "b", "g", "r"],
            ["NNG", "SNG", "ENG", "ANA"],
            title,
            with_legend=(index_of_axe == 1),
        )

        index_of_axe += 1

if SAVE_FIG:
    figfilename = "benchmark_preconditioners_laplacian_2d_" + device + ".png"
    plt.savefig(figfilename, bbox_inches="tight")
    print(f"Figure saved at {figfilename}")
if SHOW_FIG:
    plt.show()

hidden_layer_sizes = [[64, 64]]
# hidden_layer_sizes = [[64]]
n_collocations = [100, 1000]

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
        lh_nng, th_nng, dof = solve_laplacian_2d_strong_boundary_conditions(
            layer_sizes=hls,
            epochs=N_EPOCHS_NG,
            n_solves=N,
            n_collocation=nc,
            algo="NNG",
            new_solving=False,
        )

        lh_sng, th_sng, dof = solve_laplacian_2d_strong_boundary_conditions(
            layer_sizes=hls,
            epochs=N_EPOCHS_NG,
            n_solves=N,
            n_collocation=nc,
            algo="SNG",
        )

        lh_ana, th_ana, _ = solve_laplacian_2d_strong_boundary_conditions(
            layer_sizes=hls,
            epochs=N_EPOCHS_NG,
            n_solves=N,
            n_collocation=nc,
            algo="ANA",
        )

        axe = fig.add_subplot(nblines, nbcols, index_of_axe)

        title = "h. l.: "
        for h in hls:
            title += "%d, " % h
        title += "(%d params), " % dof
        title += "n = %d" % nc

        plot_losses_times(
            axe,
            [lh_nng, lh_sng, lh_ana],
            [th_nng, th_sng, th_ana],
            ["m", "b", "r"],
            ["NNG", "SNG", "ANA"],
            title,
            with_legend=(index_of_axe == 1),
        )

        index_of_axe += 1

if SAVE_FIG:
    figfilename = "benchmark_preconditioners_laplacian_2d_" + device + "_details.png"
    plt.savefig(figfilename, bbox_inches="tight")
    print(f"Figure saved at {figfilename}")
if SHOW_FIG:
    plt.show()

# pinn_SNG = make_pinn([32], "SNG")
# pinn_SNG.load(__file__, "SNG_32_1")
#
# pinn_ANA = make_pinn([32], "ANA")
# pinn_ANA.load(__file__, "ANA_32_1")
#
# pinn_ENG = make_pinn([32], "ENG")
# pinn_ENG.load(__file__, "ENG_32_1")
#
# plot_abstract_approx_spaces(
#     (
#         pinn_SNG.space,
#         pinn_ANA.space,
#         pinn_ENG.space,
#     ),
#     domain_x,
#     loss=(
#         pinn_SNG.losses,
#         pinn_ANA.losses,
#         pinn_ENG.losses,
#     ),
#     residual=(
#         pinn_SNG.pde,
#         pinn_ANA.pde,
#         pinn_ENG.pde,
#     ),
#     error=exact_sol,
#     draw_contours=True,
#     n_drawn_contours=20,
# )
#
# plt.show()
