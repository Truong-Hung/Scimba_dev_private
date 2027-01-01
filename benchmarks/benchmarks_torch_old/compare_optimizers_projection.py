"""Compares several optimizers for a simple function fit."""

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


def f(x: LabelTensor, mu: LabelTensor) -> Tuple[torch.Tensor]:
    """Function to be fitted by the projection methods."""
    x = x.get_components()
    D = 0.02
    coeff = 1 / (4 * torch.pi * D) ** 0.5
    p_plus_u = coeff * torch.exp(-((x - 1) ** 2) / (4 * D))
    p_minus_u = coeff * torch.exp(-((x - 1) ** 2) / (4 * D))
    p = (p_plus_u + p_minus_u) / 2
    u = (p_plus_u - 2 * p_minus_u) / 2
    return torch.cat((p, u), dim=-1)


domain_mu = []
domain_x = Segment1D((-1.0, 3.0), is_main_domain=True)

t_min, t_max = 0.0, 0.5
domain_t = (t_min, t_max)

sampler = TensorizedSampler(
    [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
)

nbepochs = 500


opt_3 = {"name": "lbfgs"}
space3 = NNxSpace(2, 0, GenericMLP, domain_x, sampler, layer_sizes=[32])
proj3 = CollocationProjector(
    space3,
    f,
    optimizers=OptimizerData(opt_3),
    bool_preconditioner=False,
    nb_components=2,
)
proj3.solve(epochs=nbepochs, n_collocation=1000)

opt_4 = {"name": "ssbfgs"}
space4 = NNxSpace(2, 0, GenericMLP, domain_x, sampler, layer_sizes=[32])
proj4 = CollocationProjector(
    space4,
    f,
    optimizers=OptimizerData(opt_4),
    bool_preconditioner=False,
    nb_components=2,
)
proj4.solve(epochs=nbepochs, n_collocation=1000)

opt_5 = {"name": "ssbroyden"}
space5 = NNxSpace(2, 0, GenericMLP, domain_x, sampler, layer_sizes=[32])
proj5 = CollocationProjector(
    space5,
    f,
    optimizers=OptimizerData(opt_5),
    bool_preconditioner=False,
    nb_components=2,
)
proj5.solve(epochs=nbepochs, n_collocation=1000)

space6 = NNxSpace(2, 0, GenericMLP, domain_x, sampler, layer_sizes=[32])
proj6 = NaturalGradientProjector(space6, f, nb_components=2, matrix_regularization=1e-6)
proj6.solve(
    epochs=100,
    n_collocation=1000,
)

plot_abstract_approx_spaces(
    (
        proj3.space,
        proj4.space,
        proj5.space,
        proj6.space,
    ),
    domain_x,
    domain_mu,
    loss=(proj3.losses, proj4.losses, proj5.losses, proj6.losses),
    solution=lambda x, mu: torch.cat([f(x, mu)], dim=-1),
    error=lambda x, mu: torch.cat([f(x, mu)], dim=-1),
    components=[0],
    titles=("LBFGS", "ssBFGS", "ssBroyden", "ENG + SGD"),
)

plt.show()
