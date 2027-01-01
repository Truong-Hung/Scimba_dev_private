import matplotlib.pyplot as plt
import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.collocation_projector import (
    CollocationProjector,
)
from scimba_torch.numerical_solvers.temporal_pde.discrete_pinn import (
    DiscretePINN,
)
from scimba_torch.physical_models.temporal_pde.transport_equation import Transport1D
from scimba_torch.plots.plot_time_discrete_scheme import plot_time_discrete_scheme
from scimba_torch.utils.scimba_tensors import LabelTensor


def f_rhs(w, t, x, mu):
    x_ = x.get_components()
    return 0 * x_


def f_bc(w, t, x, n, mu):
    x_ = x.get_components()
    return 0 * x_


def f_ini(x, mu):
    return exact(LabelTensor(torch.zeros_like(x.x)), x, mu)


def exact(t, x, mu):
    x_ = x.get_components()
    t_ = t.get_components()

    x_ = (x_ - (t_ + 1) * torch.log(t_ + 1)) % 1

    return torch.sin(2 * torch.pi * x_)


def exact_foot(t, x, mu, dt):
    x_ = x.get_components()
    x_n = (1 + t) * torch.log(1 + t)
    x_np1 = (1 + t + dt) * torch.log(1 + t + dt)
    return x_ + x_n - x_np1


def a(t, x, mu):
    return 1 + torch.log(1 + t)


def compute_error(scheme, T, n_error=10):
    x, mu = scheme.pde.space.integrator.sample(n_error)

    predictions = scheme.pde.space.evaluate(x, mu).w

    T_ = LabelTensor(torch.ones_like(x.x) * T)
    expected = exact(T_, x)

    error = torch.mean(predictions.detach().cpu() - expected.detach().cpu())
    return torch.mean(error**2) ** 0.5


# %%


def create_discrete_pinn(**kwargs) -> DiscretePINN:
    domain_x = Segment1D((0, 1), is_main_domain=True)
    x_sampler = DomainSampler

    sampler = TensorizedSampler(
        [
            x_sampler(domain_x),
            UniformParametricSampler([]),
        ]
    )

    space = NNxSpace(1, 0, GenericMLP, domain_x, sampler, layer_sizes=[15, 15])
    pde = Transport1D(space, init=f_ini, f=f_rhs, g=f_bc)
    projector = CollocationProjector(space, rhs=f_ini)
    scheme = DiscretePINN(pde, projector)

    return scheme


def test_plot_time_discrete_scheme():
    pinn = create_discrete_pinn()

    plot_time_discrete_scheme(
        pinn,
        solution=exact,
    )
    plt.close()

    pinn.initialization(epochs=1, verbose=False, n_collocation=1)

    plot_time_discrete_scheme(
        pinn,
        solution=exact,
    )
    plt.close()

    dt = 0.1
    T = 1.0
    pinn.solve(dt, T, epochs=1, verbose=False, n_collocation=1)

    plot_time_discrete_scheme(
        pinn,
        solution=exact,
    )
    plt.close()

    pinn.pde = "dummy"
    with pytest.raises(AttributeError, match="scheme.pde must have an attribute space"):
        plot_time_discrete_scheme(
            pinn,
            solution=exact,
        )
