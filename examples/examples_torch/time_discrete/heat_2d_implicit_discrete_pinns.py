r"""Solves a 2D heat equation using an explicit or implicit discrete PINNs.

.. math::::
    \partial_t u - \partial_{xx} u - \partial_{yy} u = 0

The equation is solved using an explicit or implicit discrete PINN, and a Natural Gradient optimizer.
"""

import math

import matplotlib.pyplot as plt
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.features import PeriodicMLP
from scimba_torch.numerical_solvers.temporal_pde.discrete_pinn import (
    DiscretePINNImplicit,
)
from scimba_torch.numerical_solvers.temporal_pde.time_discrete import (
    TimeDiscreteImplicitNaturalGradientProjector,
    TimeDiscreteNaturalGradientProjector,
)
from scimba_torch.physical_models.temporal_pde.heat_equation import (
    HeatEquation2DStrongForm,
    HeatEquation2DStrongFormImplicit,
)
from scimba_torch.plots.plot_time_discrete_scheme import plot_time_discrete_scheme
from scimba_torch.utils.scimba_tensors import LabelTensor


def f_ini(x: LabelTensor, mu):
    x1, x2 = x.get_components()
    f = torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)
    return f


def f_exact(t: LabelTensor, x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    D = torch.tensor(0.02)
    f = (
        torch.exp(-2 * D * torch.pi**2 * t.x)
        * torch.sin(torch.pi * x1)
        * torch.sin(torch.pi * x2)
    )
    return f


domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
domain_mu = [(0.02, 0.02 + 1e-5)]
sampler = TensorizedSampler(
    [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
)

space = NNxSpace(
    1,
    1,
    PeriodicMLP,
    domain_x,
    sampler,
    layer_sizes=[20] * 2,
    parameters_bounds=domain_mu,
)

gamma_sdirk2 = 1.0 - 1.0 / math.sqrt(2.0)

dt = 1e-2
alpha = gamma_sdirk2
type_scheme = "implicit"

pde = HeatEquation2DStrongForm(space, init=f_ini)
pde_imp = HeatEquation2DStrongFormImplicit(space, init=f_ini, dt=dt, alpha=alpha)

if type_scheme == "explicit":
    projector = TimeDiscreteNaturalGradientProjector(pde, rhs=f_ini)
else:
    projector = TimeDiscreteImplicitNaturalGradientProjector(
        pde_imp, rhs=f_ini, dt=dt, alpha=alpha
    )

scheme = DiscretePINNImplicit(
    pde, pde_imp, projector, type_scheme=type_scheme, scheme="sdirk2"
)

retrain = True

if retrain:
    scheme.initialization(epochs=100, verbose=True, n_collocation=3000)
    scheme.projector.save("ini_heat2D_imp")
else:
    scheme.projector.load("ini_heat2D_imp")

T = 1e-1
scheme.solve(dt=dt, final_time=T, n_collocation=3000, epochs=10, verbose=True)

plot_time_discrete_scheme(
    scheme,
    solution=f_exact,
    error=f_exact,
    draw_contours=True,
)

plt.show()
