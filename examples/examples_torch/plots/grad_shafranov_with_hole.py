r"""Solves the Grad-Shafranov equation in 2D on a tokamak-like geometry using PINNs.

.. math::

    \partial_{xx} \psi + \partial_{yy} \psi - \frac 1 {x_1} \partial_x \psi & = (k_1^2 x_1^2 + k_2^2) in \Omega \\
    \psi & = 0 on \partial \Omega

where :math:`x = (x_1, x_2) \in \Omega` (with :math:`\Omega` resembling a tokamak cross-section), and where :math:`k_1 = 1.05`, :math:`k_2 = 1`.

The boundary conditions are enforced weakly.

The neural network used is a simple MLP (Multilayer Perceptron); the optimization is done using Adam.

Two tokamak-like geometries are considered: one with a hole and one without hole.
"""

import matplotlib.pyplot as plt
import torch

from scimba_torch.approximation_space.abstract_space import AbstractApproxSpace
from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Disk2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    NaturalGradientPinnsElliptic,
)
from scimba_torch.physical_models.elliptic_pde.abstract_elliptic_pde import (
    StrongFormEllipticPDE,
)
from scimba_torch.plots.plots_nd import plot_abstract_approx_spaces
from scimba_torch.utils.mapping import Mapping
from scimba_torch.utils.scimba_tensors import LabelTensor

shape = {}
shape["amin"] = 0.6
shape["R_axis"] = 0.93
shape["Z_axis"] = 0.0
shape["GS_shift"] = 0.06
shape["ellip"] = 1.8
shape["rect_u"] = -0.2
shape["tria_u"] = 0.5
shape["rect_l"] = -0.2
shape["tria_l"] = 0.5
shape["symmetry"] = 0.0


def mapping_tokamak(x):
    x1, x2 = x[:, 0], x[:, 1]
    R0 = shape["R_axis"] - shape["GS_shift"]
    Z0 = shape["Z_axis"]
    theta = torch.atan2(x2 - Z0, x1 - R0)

    r = ((x1 - R0) ** 2 + (x2 - Z0) ** 2) ** 0.5

    R1 = (
        r
        * torch.cos(
            theta
            + shape["tria_u"] * torch.sin(theta)
            - shape["rect_u"] * torch.sin(2.0 * theta)
        )
        + R0
    )

    R2 = (
        r
        * torch.cos(
            theta
            + shape["tria_l"] * torch.sin(theta)
            - shape["rect_l"] * torch.sin(2.0 * theta)
        )
        + R0
    )

    R = torch.where(theta < torch.pi, R1, R2)

    Z = shape["ellip"] * r * torch.sin(theta) + Z0

    res = torch.cat([R[:, None], Z[:, None]], dim=1)
    return res


class GradShafranovStrongForm(StrongFormEllipticPDE):
    def __init__(self, space: AbstractApproxSpace, **kwargs):
        super().__init__(space, residual_size=1, bc_residual_size=1, **kwargs)

    def rhs(self, w, x, mu):
        # psi = w.get_components()
        x1, _ = x.get_components()
        k1 = 1.05
        k2 = 1
        return k1**2 * x1**2 + k2**2

    def operator(self, w, x, mu):
        x1, _ = x.get_components()
        psi = w.get_components()
        # alpha = mu.get_components()
        psi_x, psi_y = self.grad(psi, x)
        psi_xx, _ = self.grad(psi_x, x)
        _, psi_yy = self.grad(psi_y, x)
        return psi_xx + psi_yy - (1 / x1) * psi_x

    def bc_rhs(self, w, x, n, mu):
        psi = w.get_components()
        # psi_0 = 0
        return psi * 0

    def bc_operator(self, w, x, n, mu):
        u = w.get_components()
        return u

    def functional_operator(self, func, x, mu, theta):
        x1 = x[0]
        grad_u = torch.func.jacrev(func, 0)
        psi_x = grad_u(x, mu, theta)[0]
        hessian_u = torch.func.jacrev(grad_u, 0)(x, mu, theta)
        laplacian = hessian_u[..., 0, 0] + hessian_u[..., 1, 1]
        return laplacian - (1.0 / x1) * psi_x

    def functional_operator_bc(self, func, x, n, mu, theta):
        return func(x, mu, theta)


R0 = 2.0
mapping = Mapping(2, 2, map=mapping_tokamak)
domain_x = Disk2D(
    (shape["R_axis"] - shape["GS_shift"], 0.0),
    shape["amin"],
    is_main_domain=True,
)
# add a hole
domain_x.add_hole(Disk2D([1.0, 0.0], 0.3))
domain_x.set_mapping(mapping, bounds_postmap=[(0.25, 1.5), (-1.1, 1.1)], to_holes=True)

sampler = TensorizedSampler(
    [DomainSampler(domain_x), UniformParametricSampler([(1.0, 1.000001)])]
)

domain_x_no_hole = Disk2D(
    (shape["R_axis"] - shape["GS_shift"], 0.0),
    shape["amin"],
    is_main_domain=True,
)
# add a hole
domain_x_no_hole.set_mapping(mapping, bounds_postmap=[(0.25, 1.5), (-1.1, 1.1)])

sampler_no_hole = TensorizedSampler(
    [DomainSampler(domain_x_no_hole), UniformParametricSampler([(1.0, 1.000001)])]
)


def post_processing(inputs: torch.Tensor, x: LabelTensor, mu: LabelTensor):
    R, Z = x.get_components()
    # r = torch.sqrt((x1 - R0) ** 2.0 + x2**2.0)
    psi_0 = 0.5
    k1 = 0.2
    k2 = 1
    R0 = shape["R_axis"] - shape["GS_shift"]
    Z0 = shape["Z_axis"]
    return (
        inputs * psi_0 * torch.cos(k1 / 2 * (R**2 - R0**2) * torch.cos(k2 * (Z - Z0)))
    )


space = NNxSpace(
    1,
    1,
    GenericMLP,
    domain_x,
    sampler,
    layer_sizes=[32, 32],
    # post_processing=post_processing,
)
space_no_hole = NNxSpace(
    1,
    1,
    GenericMLP,
    domain_x_no_hole,
    sampler_no_hole,
    layer_sizes=[32, 32],
    # post_processing=post_processing,
)
pde = GradShafranovStrongForm(space)
pde_no_hole = GradShafranovStrongForm(space_no_hole)

pinns = NaturalGradientPinnsElliptic(pde, bc_type="weak", bc_weight=80.0)
pinns_no_hole = NaturalGradientPinnsElliptic(
    pde_no_hole, bc_type="weak", bc_weight=80.0
)

new_solve = False
if new_solve or not pinns.load(__file__, "hole"):
    pinns.solve(epochs=300, n_collocation=5000, n_bc_collocation=2000)
    pinns.save(__file__, "hole")


new_solve = False
if new_solve or not pinns_no_hole.load(__file__, "no_hole"):
    pinns_no_hole.solve(epochs=100, n_collocation=5000, n_bc_collocation=2000)
    pinns_no_hole.save(__file__, "no_hole")


def norm_of_grad(space, xy, mu):
    xy.x.requires_grad_()
    w = space.evaluate(xy, mu)
    u = w.get_components()
    ux, uy = space.grad(u, xy)
    return torch.sqrt(ux**2 + uy**2)


additional_scalar_functions = {"$\\|\\nabla u\\|_2$": norm_of_grad}

plot_abstract_approx_spaces(
    (pinns.space, pinns_no_hole.space),
    (domain_x, domain_x_no_hole),
    [(1.0, 1.000001)],
    loss=(pinns.losses, pinns_no_hole.losses),
    residual=(pde, pde_no_hole),
    additional_scalar_functions=additional_scalar_functions,
    cuts=[
        ([0.0, 0.5], [-0.5, 0.5]),
        ([0.0, 0.5], [0.5, 0.5]),
    ],
    draw_contours=True,
    n_drawn_contours=20,
    parameters_values="random",
)

plt.show()
