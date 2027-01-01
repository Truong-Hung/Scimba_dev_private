"""Matern kernel."""

from typing import Any

try:
    import gpytorch
except ImportError as e:
    raise ImportError(
        "This module requires gpytorch, which seems to be unavailable. "
        "Install it by hand. Note: gpytorch does not install on macOS with "
        "Python 3.14."
    ) from e

import torch
import torch.nn as nn


class MaternKernel(nn.Module):
    """Matérn kernel approximation space.

    Args:
        **kwargs: Additional arguments for the Matérn kernel.

            - nu: Smoothness parameter of the Matérn kernel (default: 2.5)
            - eps: Lengthscale parameter of the Matérn kernel (default: 1.0)

    Examples:
        **Matérn kernel**

        .. code-block:: python

            import matplotlib.pyplot as plt

            from scimba_torch.approximation_space.kernelx_space import KernelxSpace
            from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
            from scimba_torch.experimental.approximation_space.matern_kernel import MaternKernel
            from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
            from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
            from scimba_torch.numerical_solvers.collocation_projector import (
                LinearProjector,
            )
            from scismba_torch.plots.plots_nd import plot_abstract_approx_spaces
            from scimba_torch.utils.scimba_tensors import LabelTensor

            torch.set_default_dtype(torch.double)

            torch.manual_seed(0)
            domain_x = Segment1D((-1.0, 1.0), is_main_domain=True)
            sampler = TensorizedSampler([DomainSampler(domain_x), UniformParametricSampler([])])

            def func_test(x: LabelTensor, mu: LabelTensor):
                return torch.cos(x.get_components() * 2 * torch.pi)

            n = 200
            n_centers = 40

            space = KernelxSpace(
                1,
                0,
                kernel_type=MaternKernel,
                nb_centers=n_centers,
                spatial_domain=domain_x,
                beta=0.5,
                integrator=sampler,
            )

            p = LinearProjector(space, func_test)
            p.solve(n_collocation=n, verbose=True)

            plot_abstract_approx_spaces(
                p.space,  # the approximation spaces
                (domain_x),  # the spatial domain
                ((),),  # the parametric domain
                solution=(func_test),  # for plot of the exact sol: sol
                error=(func_test),  # for plot of the error with respect to a func: the func
                draw_contours=True,
                n_drawn_contours=20,
            )

            plt.show()

    """

    def __init__(self, **kwargs: Any):
        super().__init__()
        self.nu = kwargs.get("nu", 2.5)
        self.eps = kwargs.get("eps", 1.0)  # Default to Matern kernel with nu=2.5

    def forward(self, vector_diff: torch.Tensor, aniso: torch.Tensor) -> torch.Tensor:
        """Compute the Matern kernel values.

        Args:
            vector_diff: Tensor of shape (num_samples, num_centers, input_dim)
                representing the difference between input points and kernel centers.
            aniso: Tensor of shape (num_centers, input_dim, input_dim) representing
                the anisotropic transformation matrices for each kernel center.

        Returns:
            Tensor of shape (num_samples, num_centers) containing the Matern kernel
                values.
        """
        distances = torch.sum(torch.abs(vector_diff) ** 2.0, dim=-1)
        matern_kernel = gpytorch.kernels.MaternKernel(lengthscale=self.eps, nu=self.nu)
        return matern_kernel(distances.unsqueeze(-1)).evaluate()
