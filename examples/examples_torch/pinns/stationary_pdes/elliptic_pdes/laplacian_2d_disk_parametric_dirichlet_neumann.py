r"""Solves a 2D Poisson PDE with Dirichlet BCs using PINNs.

.. math::

    -\mu \delta u & = f in \Omega \times M

where :math:`x = (x_1, x_2) \in \Omega = \mathcal{D}` (with \mathcal{D} being the disk with center :math:`(x_1^0, x_2^0) = (-0.5, 0.5)`), :math:`f` such that :math:`u(x_1, x_2, \mu) = \mu \exp{- \frac 1 4 (x_1^2 + x_2^2)}`, :math:`g = 0` and :math:`\mu \in M = [1, 2]`.

The mixed boundary conditions (Dirichlet on the top boundary of the disk, Neumann on its bottom boundary) are enforced weakly.

The neural network used is a simple MLP (Multilayer Perceptron), and the optimization is done using either Adam, Natural Gradient Descent, or Anagram.
"""

from collections import OrderedDict

import matplotlib.pyplot as plt
import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import ArcCircle2D, Disk2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    NaturalGradientPinnsElliptic,
    PinnsElliptic,
)
from scimba_torch.physical_models.elliptic_pde.abstract_elliptic_pde import (
    StrongFormEllipticPDE,
)
from scimba_torch.plots.plots_nd import plot_abstract_approx_spaces
from scimba_torch.utils.scimba_tensors import LabelTensor, MultiLabelTensor


class Laplacian2DMixedBCStrongForm(StrongFormEllipticPDE):
    def __init__(self, space, f, g, **kwargs):
        super().__init__(
            space, residual_size=1, bc_residual_size=2, linear=True, **kwargs
        )
        self.f = f
        self.g = g

    def rhs(self, w, x, mu):
        return self.f(x, mu)

    def operator(self, w, x, mu):
        u = w.get_components()
        alpha = mu.get_components()
        u_x, u_y = self.grad(u, x)
        u_xx, _ = self.grad(u_x, x)
        _, u_yy = self.grad(u_y, x)
        return -alpha * (u_xx + u_yy)

    def bc_rhs(self, w, x, n, mu):
        return self.g(x, mu)

    def bc_operator(
        self, w: MultiLabelTensor, x: LabelTensor, n: LabelTensor, mu: LabelTensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Dirichlet Condition on top
        u_up = w.restrict_to_labels(labels=[0])
        # Neumann Condition on bottom
        u = w.get_components()
        u_x, u_y = self.grad(u, x)
        u_x_do = w.restrict_to_labels(u_x, labels=[1])
        u_y_do = w.restrict_to_labels(u_y, labels=[1])
        nx, ny = n.get_components(label=1)
        # return a tuple
        return u_up, u_x_do * nx + u_y_do * ny

    def functional_operator(
        self,
        func,
        x: torch.Tensor,
        mu: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        grad_u = torch.func.jacrev(func, 0)
        hessian_u = torch.func.jacrev(grad_u, 0, chunk_size=None)(x, mu, theta)
        return -mu[0] * (hessian_u[..., 0, 0] + hessian_u[..., 1, 1])

    def functional_operator_bc_0(
        self,
        func,
        x: torch.Tensor,
        n: torch.Tensor,
        mu: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        return func(x, mu, theta)

    def functional_operator_bc_1(
        self,
        func,
        x: torch.Tensor,
        n: torch.Tensor,
        mu: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        grad_u = torch.func.jacrev(func, 0)(x, mu, theta)
        grad_u_dot_n = grad_u @ n
        return grad_u_dot_n

    def functional_operator_bc(self) -> OrderedDict:
        return OrderedDict(
            [(0, self.functional_operator_bc_0), (1, self.functional_operator_bc_1)]
        )


def f_rhs(x: LabelTensor, mu: LabelTensor):
    x1, _ = x.get_components()
    return torch.ones_like(x1)


def f_bc(x: LabelTensor, mu: LabelTensor):
    x1_up, _ = x.get_components(label=0)
    x1_do, _ = x.get_components(label=1)
    return x1_up * 0.0, x1_do * 0.0


domain_mu = [[1.0, 2.0]]
domain_x = Disk2D((0.0, 0.0), 1, is_main_domain=True)
disk_up = ArcCircle2D((0.0, 0.0), 1, 0.0, torch.pi)
disk_do = ArcCircle2D((0.0, 0.0), 1, torch.pi, 2 * torch.pi)
domain_x.add_bc_domain(disk_up)
domain_x.add_bc_domain(disk_do)

sampler = TensorizedSampler(
    [DomainSampler(domain_x), UniformParametricSampler(domain_mu)]
)


# xnbc, mubc = sampler.bc_sample(60, index_bc=0)
# xbc, nbc = xnbc[0], xnbc[1]
# print("len(xnbc): ", len(xnbc))
# print("xbc: ", xbc)
# print("nbc: ", nbc)
# print("mubc: ", mubc)


space = NNxSpace(
    1,
    1,
    GenericMLP,
    domain_x,
    sampler,
    layer_sizes=[40, 40],
)

pde = Laplacian2DMixedBCStrongForm(space, f=f_rhs, g=f_bc)

pinns = PinnsElliptic(
    pde,
    bc_type="weak",
    bc_weight=30.0,
    optimizers="ssbfgs",
    one_loss_by_equation=True,
)

new_solve = False
if new_solve or not pinns.load(__file__, "ssbfgs"):
    pinns.solve(epochs=1500, n_collocation=6000, n_bc_collocation=6000, verbose=False)
    pinns.save(__file__, "ssbfgs")

# plot_AbstractApproxSpaces(
#     (pinns.space,), domain_x, domain_mu, loss=(pinns.losses,), residual=(pinns.pde,),
#     draw_contours=True,
#     n_drawn_contours=20,
#     parameters_values="mean",
#     title=r"Solving $-\mu\nabla^2 u = 1.$ on the unit disk with mixed boundary conditions",
#     # titles=("no preconditioning", "ENG", "Anagram"),
# )
# plt.show()

space2 = NNxSpace(
    1,
    1,
    GenericMLP,
    domain_x,
    sampler,
    layer_sizes=[32, 32],
)

pde2 = Laplacian2DMixedBCStrongForm(space2, f=f_rhs, g=f_bc)

pinns2 = NaturalGradientPinnsElliptic(
    pde2,
    bc_type="weak",
    bc_weight=30.0,
    one_loss_by_equation=True,
)

new_solve = True
if new_solve or not pinns2.load(__file__, "ENG"):
    pinns2.solve(epochs=200, n_collocation=2000, n_bc_collocation=2000)
    pinns2.save(__file__, "ENG")


# plot_AbstractApproxSpaces(
#     (pinns.space, pinns2.space,), domain_x, domain_mu, loss=(pinns.losses,pinns2.losses,), residual=(pinns.pde, pinns2.pde,),
#     draw_contours=True,
#     n_drawn_contours=20,
#     parameters_values="mean",
#     title="Solving $-\mu\nabla^2 u = 1.$ on the unit disk with mixed boundary conditions",
#     titles=("no preconditioning", "ENG"),
# )
# plt.show()


space3 = NNxSpace(
    1,
    1,
    GenericMLP,
    domain_x,
    sampler,
    layer_sizes=[32, 32],
)

pde3 = Laplacian2DMixedBCStrongForm(space3, f=f_rhs, g=f_bc)

pinns3 = NaturalGradientPinnsElliptic(
    pde3,
    bc_type="weak",
    bc_weight=30.0,
    one_loss_by_equation=True,
    ng_algo="ANaGRAM",
    svd_threshold=1e-3,
)

resume_solve = True
if resume_solve or not pinns3.load(__file__, "ANaGRAM"):
    pinns3.solve(epochs=200, n_collocation=2000, n_bc_collocation=2000)
    pinns3.save(__file__, "ANaGRAM")

plot_abstract_approx_spaces(
    (
        pinns.space,
        pinns2.space,
        pinns3.space,
    ),
    domain_x,
    domain_mu,
    loss=(
        pinns.losses,
        pinns2.losses,
        pinns3.losses,
    ),
    residual=(
        pinns.pde,
        pinns2.pde,
        pinns3.pde,
    ),
    draw_contours=True,
    n_drawn_contours=20,
    parameters_values="mean",
    title=r"Solving $-\mu\nabla^2 u = 1.$ on the unit disk with mixed boundary conditions",
    titles=("SS-BFGS", "ENG", "ANaGRAM"),
)
plt.show()
