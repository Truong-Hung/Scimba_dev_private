r"""Solves the heat equation in 1D using a PINN.

.. math::

    \partial_t u - \partial_{xx} u & = f in \Omega \times (0, T) \\
    u & = g on \partial \Omega \times (0, T) \\
    u & = u_0 on \Omega \times {0}

where :math:`u: \partial \Omega \times (0, T) \to \mathbb{R}` is the unknown function, :math:`\Omega \subset \mathbb{R}` is the spatial domain and :math:`(0, T) \subset \mathbb{R}` is the time domain. Dirichlet boundary conditions are prescribed, and the initial condition is smooth.

The equation is solved on a segment domain; weak boundary and initial conditions are used.
Three training strategies are compared: standard PINNs, PINNs with energy natural gradient preconditioning, PINNs with Anagram preconditioning and PINNs with Sketchy Natural Gradient preconditioning.
"""

# %%

import matplotlib.pyplot as plt
import torch

from scimba_torch.approximation_space.nn_space import NNxtSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.temporal_pde.pinns import (
    NaturalGradientTemporalPinns,
    TemporalPinns,
)
from scimba_torch.physical_models.temporal_pde.heat_equation import (
    HeatEquation1DDirichletStrongForm,
)
from scimba_torch.plots.plots_nd import plot_abstract_approx_spaces
from scimba_torch.utils.scimba_tensors import LabelTensor

# %%

bc_weight = 50.0
ic_weight = 500.0


def exact(t, x, mu):
    x1 = x.get_components()
    t1 = t.get_components()

    return torch.exp(-(t1 * torch.pi**2) / 4.0) * torch.sin(torch.pi * x1)


def f_ini(x, mu):
    t = LabelTensor(torch.zeros_like(x.x))
    return exact(t, x, mu)


domain_x = Segment1D((0, 1), is_main_domain=True)

t_min, t_max = 0.0, 1.0

sampler = TensorizedSampler(
    [
        UniformTimeSampler((t_min, t_max)),
        DomainSampler(domain_x),
        UniformParametricSampler([(0.25, 0.25 + 1e-5)]),
    ]
)

torch.manual_seed(0)

# weak BC #
space = NNxtSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[20, 40, 20])
pde = HeatEquation1DDirichletStrongForm(space, init=f_ini)

opt = {
    "name": "adam",
    "optimizer_args": {"lr": 1.8e-2, "betas": (0.9, 0.999)},
}

pinn = TemporalPinns(
    pde,
    bc_type="weak",
    ic_type="weak",
    optimizers=opt,
    bc_weight=bc_weight,
    ic_weight=ic_weight,
)

new_solve = False
if new_solve or not pinn.load(__file__, "no_precond"):
    pinn.solve(
        epochs=1000,
        n_collocation=2000,
        n_bc_collocation=50,
        n_ic_collocation=1500,
        verbose=False,
    )
    pinn.save(__file__, "no_precond")

print(f"Adam Training time: {pinn.training_time:.2f} seconds")
print(f"Adam Best Loss    : {pinn.best_loss:.2e}")

torch.manual_seed(0)

space2 = NNxtSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[64])
pde2 = HeatEquation1DDirichletStrongForm(space2, init=f_ini)
pinn2 = NaturalGradientTemporalPinns(
    pde2,
    bc_type="weak",
    ic_type="weak",
    bc_weight=bc_weight,
    ic_weight=ic_weight,
    matrix_regularization=1e-10,
)

new_solve = True
if new_solve or not pinn2.load(__file__, "ENG"):
    pinn2.solve(
        epochs=200,
        n_collocation=900,
        n_bc_collocation=60,
        n_ic_collocation=30,
        verbose=False,
        # loss_target=1e-5,
    )
    pinn2.save(__file__, "ENG")

print(f"ENG Training time: {pinn2.training_time:.2f} seconds")
print(f"ENG Best Loss    : {pinn2.best_loss:.2e}")

torch.manual_seed(0)

space3 = NNxtSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[64])
pde3 = HeatEquation1DDirichletStrongForm(space3, init=f_ini)
pinn3 = NaturalGradientTemporalPinns(
    pde3,
    bc_type="weak",
    ic_type="weak",
    bc_weight=bc_weight,
    ic_weight=ic_weight,
    ng_algo="ANaGRAM",
    svd_threshold=5e-5,
)

new_solve = True
if new_solve or not pinn3.load(__file__, "Anagram"):
    pinn3.solve(
        epochs=200,
        n_collocation=900,
        n_bc_collocation=60,
        n_ic_collocation=30,
        verbose=False,
    )
    pinn3.save(__file__, "Anagram")

print(f"ANaGRAM Training time: {pinn3.training_time:.2f} seconds")
print(f"ANaGRAM Best Loss    : {pinn3.best_loss:.2e}")

torch.manual_seed(0)

space4 = NNxtSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[64])
pde4 = HeatEquation1DDirichletStrongForm(space4, init=f_ini)
pinn4 = NaturalGradientTemporalPinns(
    pde4,
    bc_type="weak",
    ic_type="weak",
    bc_weight=bc_weight,
    ic_weight=ic_weight,
    ng_algo="sketchy",
)

new_solve = True
if new_solve or not pinn4.load(__file__, "SketchyNG"):
    pinn4.solve(
        epochs=200,
        n_collocation=900,
        n_bc_collocation=60,
        n_ic_collocation=30,
        verbose=False,
    )
    pinn4.save(__file__, "SketchyNG")

print(f"SNG Training time: {pinn4.training_time:.2f} seconds")
print(f"SNG Best Loss    : {pinn4.best_loss:.2e}")

torch.manual_seed(0)

space5 = NNxtSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[64])
pde5 = HeatEquation1DDirichletStrongForm(space5, init=f_ini)
pinn5 = NaturalGradientTemporalPinns(
    pde5,
    bc_type="weak",
    ic_type="weak",
    bc_weight=bc_weight,
    ic_weight=ic_weight,
    ng_algo="Nyström",
    diagonalize=False,
    # matrix_free=True,
    debug=True,
)

new_solve = True
if new_solve or not pinn5.load(__file__, "NystromNG"):
    pinn5.solve(
        epochs=100,
        n_collocation=900,
        n_bc_collocation=60,
        n_ic_collocation=30,
        verbose=False,
    )
    pinn5.save(__file__, "NystromNG")

print(f"NNG Training time: {pinn5.training_time:.2f} seconds")
print(f"NNG Best Loss    : {pinn5.best_loss:.2e}")

plot_abstract_approx_spaces(
    (pinn2.space, pinn3.space, pinn4.space, pinn5.space),
    domain_x,
    ([(0.25, 0.25 + 1e-5)],),
    ((0.0, 1.0),),
    parameters_values=([0.25],),
    time_values=([t_max]),
    loss=(pinn2.losses, pinn3.losses, pinn4.losses, pinn5.losses),
    residual=(pde2, pde3, pde4, pde5),
    solution=exact,
    error=exact,
    title="Solving 1+1D heat equation with Natural Gradient Descent",
    titles=[
        "Energy Natural Gradient",
        "ANaGRAM",
        "Sketchy Natural Gradient",
        "Nystrom Natural Gradient",
    ],
)

plt.show()
