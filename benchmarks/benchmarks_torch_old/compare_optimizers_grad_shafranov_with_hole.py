r"""Solves the Grad-Shafranov equation in 2D on a tokamak-like geometry using PINNs.

.. math::

    \partial_{xx} \psi + \partial_{yy} \psi - \frac 1 {x_1} \partial_x \psi & = (k_1^2 x_1^2 + k_2^2) in \Omega \\
    \psi & = 0 on \partial \Omega

where :math:`x = (x_1, x_2) \in \Omega` (with :math:`\Omega` resembling a tokamak cross-section), and where :math:`k_1 = 1.05`, :math:`k_2 = 1`.

The boundary conditions are enforced weakly.

The neural network used is a simple MLP (Multilayer Perceptron), and the optimization is done using either lbfgs, ssbfgs, ssbroyeden or energy natural gradient preconditioning of classical gradient descent.
"""

import timeit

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
    PinnsElliptic,
)
from scimba_torch.optimizers.optimizers_data import OptimizerData
from scimba_torch.physical_models.elliptic_pde.abstract_elliptic_pde import (
    StrongFormEllipticPDE,
)
from scimba_torch.plots.plots_nd import plot_abstract_approx_spaces
from scimba_torch.utils.mapping import Mapping

torch.manual_seed(0)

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

bc_weight = 80.0

space = NNxSpace(
    1,
    1,
    GenericMLP,
    domain_x,
    sampler,
    layer_sizes=[32, 32],
)

pde = GradShafranovStrongForm(space)

opt_1 = {
    "name": "lbfgs",
}

pinns = PinnsElliptic(
    pde, bc_type="weak", optimizers=OptimizerData(opt_1), bc_weight=bc_weight
)

start = timeit.default_timer()
pinns.solve(epochs=1000, n_collocation=5000, n_bc_collocation=2000)
end = timeit.default_timer()
time_in_lbfgs = end - start
best_loss_lbfgs = pinns.best_loss

space2 = NNxSpace(
    1,
    1,
    GenericMLP,
    domain_x,
    sampler,
    layer_sizes=[32, 32],
)
pde2 = GradShafranovStrongForm(space2)

opt_2 = {
    "name": "ssbfgs",
}

pinns2 = PinnsElliptic(
    pde2, bc_type="weak", optimizers=OptimizerData(opt_2), bc_weight=bc_weight
)

start = timeit.default_timer()
pinns2.solve(epochs=2000, n_collocation=5000, n_bc_collocation=2000)
end = timeit.default_timer()
time_in_ssbfgs = end - start
best_loss_ssbfgs = pinns2.best_loss

space3 = NNxSpace(
    1,
    1,
    GenericMLP,
    domain_x,
    sampler,
    layer_sizes=[32, 32],
)
pde3 = GradShafranovStrongForm(space3)

opt_3 = {
    "name": "ssbroyden",
}

pinns3 = PinnsElliptic(
    pde3, bc_type="weak", optimizers=OptimizerData(opt_3), bc_weight=bc_weight
)

start = timeit.default_timer()
pinns3.solve(epochs=2000, n_collocation=5000, n_bc_collocation=2000)
end = timeit.default_timer()
time_in_ssbroyden = end - start
best_loss_ssbroyden = pinns3.best_loss

space4 = NNxSpace(
    1,
    1,
    GenericMLP,
    domain_x,
    sampler,
    layer_sizes=[32, 32],
)
pde4 = GradShafranovStrongForm(space4)

pinns4 = NaturalGradientPinnsElliptic(pde4, bc_type="weak", bc_weight=bc_weight)

start = timeit.default_timer()
pinns4.solve(epochs=200, n_collocation=5000, n_bc_collocation=2000)
end = timeit.default_timer()
time_in_ENG = end - start
best_loss_ENG = pinns4.best_loss

plot_abstract_approx_spaces(
    (
        pinns.space,
        pinns2.space,
        pinns3.space,
        pinns4.space,
    ),  # an Iterable of AbstractSpace
    domain_x,  # either a VolumetricDomain, or an Iterable of VolumetricDomain of length 1 or len(first argument)
    ((1.0, 1.0 + 1e-5),),
    loss=(
        pinns.losses,
        pinns2.losses,
        pinns3.losses,
        pinns4.losses,
    ),  # same as previously; if only one is given, it will be used for all spaces
    residual=(
        pinns.pde,
        pinns2.pde,
        pinns3.pde,
        pinns4.pde,
    ),  # same as previously; if only one is given, it will be used for all spaces
    # error=exact_sol,  # same as previously; if only one is given, it will be used for all spaces
    draw_contours=True,
    n_drawn_contours=20,
    parameters_values="random",
    title="Grad Shafranov equation",
    titles=(
        "pinns lbfgs, %.1fs, best loss: %.1e" % (time_in_lbfgs, best_loss_lbfgs),
        "pinns ssbfgs, %.1fs, best loss: %.1e" % (time_in_ssbfgs, best_loss_ssbfgs),
        "pinns ssbroyden, %.1fs, best loss: %.1e"
        % (time_in_ssbroyden, best_loss_ssbroyden),
        "pinns ENG, %.1fs, best loss: %.1e" % (time_in_ENG, best_loss_ENG),
    ),
)

plt.show()
