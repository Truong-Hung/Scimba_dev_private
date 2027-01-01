r"""Solves a 2D Poisson PDE with Dirichlet boundary conditions using PINNs,
comparing several optimizers.

.. math::

    -\Delta u & = f in \Omega

where :math:`x = (x_1, x_2) \in \Omega = (-1, 1) \times (-1, 1)` and :math:`f`
such that :math:`u(x_1, x_2) = \sin(\pi x_1) \sin(\pi x_2)`, and :math:`g = 0`.

Same problem and parameters as the JAX example
``examples/examples_jax/pinns/stationary_pdes/elliptic_pdes/laplacian_2d_square.py``,
implemented here on the ``scimba_torch`` backend.

The boundary conditions are either homogeneous Dirichlet conditions enforced
strongly (post-processing of the network output) or weakly (a boundary loss
with weight 40).

The neural network is a simple MLP (Multilayer Perceptron) with hidden sizes
[32, 32].

The optimization is done using either Energy Natural Gradient Descent, Adam
or SS-BFGS.
"""

import timeit

import matplotlib.pyplot as plt
import torch

import scimba_torch
from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    NaturalGradientPinnsElliptic,
    PinnsElliptic,
)
from scimba_torch.physical_models.elliptic_pde.laplacians import (
    Laplacian2DDirichletStrongForm,
)
from scimba_torch.plots.plots_nd import (
    plot_abstract_approx_space,
    plot_abstract_approx_spaces,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

scimba_torch.set_verbosity(True)
scimba_torch.set_verbosity(False)

torch.manual_seed(0)

N_COLLOC = 1000
N_BC_COLLOC = 2000
N_EPOCHS = 50  # energy natural gradient
N_EPOCHS_ADAM = 1000
N_EPOCHS_SSBFGS = 100


def f_rhs(x: LabelTensor, mu: LabelTensor):
    x1, x2 = x.get_components()
    return 2 * torch.pi**2 * torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)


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


def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
    # hard constraint u = 0 on the boundary of (-1, 1)^2
    x1, x2 = x.get_components()
    return inputs * (x1 + 1) * (1 - x1) * (x2 + 1) * (1 - x2)


def functional_post_processing(u, xy, mu, theta):
    # functional form of post_processing, used by the natural gradient preconditioner
    return u(xy, mu, theta) * (xy[0] + 1) * (1 - xy[0]) * (xy[1] + 1) * (1 - xy[1])


domain_x = Square2D([(-1, 1), (-1, 1)], is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(domain_x), UniformParametricSampler([])])


def make_space(strong_bc: bool) -> NNxSpace:
    torch.manual_seed(0)  # same initial network for every optimizer
    kwargs = {"post_processing": post_processing} if strong_bc else {}
    return NNxSpace(1, 0, GenericMLP, domain_x, sampler, layer_sizes=[32, 32], **kwargs)


def make_pde(space: NNxSpace) -> Laplacian2DDirichletStrongFormNoParam:
    return Laplacian2DDirichletStrongFormNoParam(space, f=f_rhs)


CUTS = [
    ([0.0, 0.0], [-0.5, 0.5]),
    ([0.0, 0.2], [0.0, 1.0]),
]

print("\n\n")
print("@@@@@@@@@@@@@@@ strong boundary conditions @@@@@@@@@@@@@@@")

print("\n@@@@@@@@@@@@@@@ train with Energy Natural Gradient @@@@@@@@@@@@@@@")
space_ng = make_space(strong_bc=True)
pde_ng = make_pde(space_ng)
pinn_ng = NaturalGradientPinnsElliptic(
    pde_ng, bc_type="strong", functional_post_processing=functional_post_processing
)
start = timeit.default_timer()
pinn_ng.solve(epochs=N_EPOCHS, n_collocation=N_COLLOC)
end = timeit.default_timer()
print("best loss: ", pinn_ng.best_loss)
print("time for %d epochs: " % N_EPOCHS, end - start)

print("\n@@@@@@@@@@@@@@@ train with Adam @@@@@@@@@@@@@@@")
space_adam = make_space(strong_bc=True)
pde_adam = make_pde(space_adam)
pinn_adam = PinnsElliptic(
    pde_adam,
    bc_type="strong",
    optimizers={"name": "adam", "optimizer_args": {"lr": 1e-2}},
)
start = timeit.default_timer()
pinn_adam.solve(epochs=N_EPOCHS_ADAM, n_collocation=N_COLLOC)
end = timeit.default_timer()
print("best loss: ", pinn_adam.best_loss)
print("time for %d epochs: " % N_EPOCHS_ADAM, end - start)

print("\n@@@@@@@@@@@@@@@ train with SS-BFGS @@@@@@@@@@@@@@@")
space_ssbfgs = make_space(strong_bc=True)
pde_ssbfgs = make_pde(space_ssbfgs)
pinn_ssbfgs = PinnsElliptic(
    pde_ssbfgs,
    bc_type="strong",
    optimizers={"name": "ssbfgs"},
)
start = timeit.default_timer()
pinn_ssbfgs.solve(epochs=N_EPOCHS_SSBFGS, n_collocation=N_COLLOC)
end = timeit.default_timer()
print("best loss: ", pinn_ssbfgs.best_loss)
print("time for %d epochs: " % N_EPOCHS_SSBFGS, end - start)

plot_abstract_approx_spaces(
    (pinn_ng.space, pinn_adam.space, pinn_ssbfgs.space),  # the spaces
    domain_x,  # the spatial domain
    [],  # the parameter's domain
    loss=(pinn_ng.losses, pinn_adam.losses, pinn_ssbfgs.losses),  # the losses
    residual=(pde_ng, pde_adam, pde_ssbfgs),  # the pdes
    solution=exact_sol,  # for plot of the exact sol: sol
    error=exact_sol,  # for plot of the error with respect to a func: the func
    cuts=CUTS,
    draw_contours=True,
    n_drawn_contours=20,
)
plt.show()

print("\n\n")
print("@@@@@@@@@@@@@@@ weak boundary conditions (bc weight 40) @@@@@@@@@@@@@@@")

space_weak = make_space(strong_bc=False)
pde_weak = make_pde(space_weak)
pinn_weak = NaturalGradientPinnsElliptic(pde_weak, bc_type="weak", bc_weight=40.0)

print("\n@@@@@@@@@@@@@@@ train with Energy Natural Gradient @@@@@@@@@@@@@@@")
start = timeit.default_timer()
pinn_weak.solve(epochs=N_EPOCHS, n_collocation=N_COLLOC, n_bc_collocation=N_BC_COLLOC)
end = timeit.default_timer()
print("best loss: ", pinn_weak.best_loss)
print("time for %d epochs: " % N_EPOCHS, end - start)

plot_abstract_approx_space(
    pinn_weak.space,  # the approximation space
    domain_x,  # the spatial domain
    [],  # the parameter's domain
    loss=pinn_weak.losses,  # for plot of the loss: the losses
    residual=pde_weak,  # for plot of the residual: the pde
    solution=exact_sol,  # for plot of the exact sol: sol
    error=exact_sol,  # for plot of the error with respect to a func: the func
    cuts=CUTS,
    draw_contours=True,
    n_drawn_contours=20,
)
plt.show()
