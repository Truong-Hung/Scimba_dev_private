r"""Solves a 2D reaction-diffusion equation.

.. math::::
    \partial_t u - D \Delta u - u = 0

The equation is solved using an explicit discrete PINN, and a Natural Gradient optimizer.
"""

from typing import Callable

import matplotlib.pyplot as plt
import torch

from scimba_torch.approximation_space.abstract_space import AbstractApproxSpace
from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.collocation_projector import (
    NaturalGradientProjector,
)
from scimba_torch.numerical_solvers.temporal_pde.discrete_pinn import (
    DiscretePINN,
)
from scimba_torch.numerical_solvers.temporal_pde.time_discrete import (
    TimeDiscreteNaturalGradientProjector,
)
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian2DDirichletStrongForm,
)
from scimba_torch.physical_models.temporal_pde.abstract_temporal_pde import (
    GenericFirstOrderTemporalPDE,
)
from scimba_torch.plots.plot_time_discrete_scheme import plot_time_discrete_scheme
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor
from scimba_torch.utils.typing_protocols import VarArgCallable


def zeros(x: LabelTensor, mu: LabelTensor, nb_func: int = 1) -> torch.Tensor:
    """Function returning zeros.

    Args:
        x: Spatial coordinates tensor.
        mu: Parameter tensor.
        nb_func: Number of functions to return (default is 1).

    Returns:
        A tensor of zeros with shape (number of points, nb_func).
    """
    return torch.zeros(x.shape[0], nb_func)


class SteadyReactionDiffusion2DNeumannStrongForm(Laplacian2DDirichletStrongForm):
    """Implementation of a 2D steady reaction-diffusion problem with Neumann BCs in strong form.

    Args:
        space: The approximation space for the problem.
        f: Callable, represents the source term f(x, μ) (default: f=1).
        g: Callable, represents the Neumann boundary condition g(x, μ) (default: g=0).
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        space: AbstractApproxSpace,
        f: Callable = zeros,
        g: Callable = zeros,
        **kwargs,
    ):
        super().__init__(space, f, g, **kwargs)

    def operator(
        self, w: MultiLabelTensor, x: LabelTensor, mu: LabelTensor
    ) -> torch.Tensor:
        """Compute the differential operator of the PDE.

        Args:
            w: State tensor.
            x: Spatial coordinates tensor.
            mu: Parameter tensor.

        Returns:
            The result of applying the operator to the state.
        """
        u = w.get_components()
        D = mu.get_components()
        u_x, u_y = self.grad(u, x)
        u_xx, _ = self.grad(u_x, x)
        _, u_yy = self.grad(u_y, x)
        return -D * (u_xx + u_yy) - u

    def functional_operator(
        self,
        func: VarArgCallable,
        x: torch.Tensor,
        mu: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the functional operator for the differential equation.

        Args:
            func: The callable function to apply.
            x: Spatial coordinates tensor.
            mu: Parameter tensor.
            theta: Theta parameter tensor.

        Returns:
            The result of applying the functional operator.
        """
        u = func(x, mu, theta)
        D = mu[0]
        grad_u = torch.func.jacrev(func, 0)
        hessian_u = torch.func.jacrev(grad_u, 0, chunk_size=None)(x, mu, theta)
        return -D * (hessian_u[..., 0, 0] + hessian_u[..., 1, 1]) - u


class ReactionDiffusion2D(GenericFirstOrderTemporalPDE):
    r"""Implementation of a 2D reaction-diffusion problem with Dirichlet BCs in strong form.

    Args:
        space: The approximation space for the problem
        init: Callable for the initial condition
        **kwargs: Additional keyword arguments
    """

    def __init__(self, space, init, **kwargs):
        space_component = SteadyReactionDiffusion2DNeumannStrongForm(space)
        super().__init__(space, space_component, init, **kwargs)


def f_exact(t: LabelTensor, x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    D = mu.get_components()
    t_ = t.get_components()
    cos = torch.cos(torch.pi * x1) * torch.cos(torch.pi * x2)
    exp = torch.exp((1 - 2 * D * torch.pi**2) * t_)
    return cos * exp


def f_ini(x: LabelTensor, mu):
    t = LabelTensor(torch.zeros((x.shape[0], 1)), x.labels)
    return f_exact(t, x, mu)


def phi_neumann(x: torch.tensor) -> torch.Tensor:
    return 3 * x**2 - 2 * x**3


def pre_processing(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    D = mu.get_components()
    return torch.cat([phi_neumann(x1), phi_neumann(x2), D], dim=-1)


def functional_pre_processing(*args):
    x1, x2 = args[0].split(1, dim=-1)
    D = args[1]
    return torch.cat([phi_neumann(x1), phi_neumann(x2), D], dim=-1)


domain_x = Square2D([(0, 1), (0, 1)], is_main_domain=True)
domain_mu = [(0.1, 0.1 + 1e-5)]
sampler = TensorizedSampler(
    [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
)

space = NNxSpace(
    1,
    1,
    GenericMLP,
    domain_x,
    sampler,
    layer_sizes=[16, 16],
    parameters_bounds=domain_mu,
    pre_processing=pre_processing,
)

pde = ReactionDiffusion2D(space, init=f_ini)
projector_init = NaturalGradientProjector(
    space,
    rhs=pde.initial_condition,
    functional_pre_processing=functional_pre_processing,
)
projector = TimeDiscreteNaturalGradientProjector(
    pde,
    rhs=f_ini,
    functional_pre_processing=functional_pre_processing,
)
scheme = DiscretePINN(pde, projector, projector_init=projector_init, scheme="rk2")

dt = 1e-2
T = 20 * dt

scheme.initialization(epochs=500, n_collocation=5_000)
scheme.solve(dt=dt, final_time=T, n_collocation=2_000, epochs=15)

plot_time_discrete_scheme(
    scheme,
    solution=f_exact,
    error=f_exact,
    derivatives=["ux", "uy"],
    draw_contours=True,
)

plt.show()
