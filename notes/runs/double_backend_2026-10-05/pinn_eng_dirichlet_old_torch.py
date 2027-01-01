r"""Pure Dirichlet variant on the old scimba_torch: four Dirichlet equations, one per side.

Same formulation as pinn_eng_dirichlet.py (same weighting).

From the mixed case:

Same case as pinn_eng_prototype.py: -Laplacian u = 1 on [0, 1]^2, u = mu on the
east, south and west sides, du/dn = 0 on the north side, mu in [1, 2]; MLP
3 -> 20 x 3 -> 1 (tanh); ENG, 50 epochs, 2000 interior and 3000 boundary
points, boundary weight 30.

Difference: the old package restricts by one label at a time, so the boundary
has four equations (one per side) instead of two groups; the loss weighting
differs, the cost per epoch is comparable.

Run: python pinn_eng_old_torch.py
"""

import os
import timeit
from collections import OrderedDict

import torch

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.numerical_solvers.elliptic_pde.pinns import (
    NaturalGradientPinnsElliptic,
)
from scimba_torch.physical_models.elliptic_pde.abstract_elliptic_pde import (
    StrongFormEllipticPDE,
)

torch.manual_seed(0)
DIRICHLET, NEUMANN = (0, 1, 2, 3), None  # sides south, east, north, west


class MixedLaplacian(StrongFormEllipticPDE):
    def __init__(self, space, **kwargs):
        super().__init__(space, residual_size=1, bc_residual_size=4, linear=True, **kwargs)

    def rhs(self, w, x, mu):
        x1, _ = x.get_components()
        return torch.ones_like(x1)

    def operator(self, w, x, mu):
        u = w.get_components()
        u_x, u_y = self.grad(u, x)
        u_xx, _ = self.grad(u_x, x)
        _, u_yy = self.grad(u_y, x)
        return -(u_xx + u_yy)

    def bc_rhs(self, w, x, n, mu):
        out = []
        for label in range(4):
            mask = x.labels == label
            value = mu.x[mask, 0, None] if label in DIRICHLET else 0.0 * mu.x[mask, 0, None]
            out.append(value)
        return tuple(out)

    def bc_operator(self, w, x, n, mu):
        u = w.get_components()
        u_x, u_y = self.grad(u, x)
        out = []
        for label in range(4):
            if label in DIRICHLET:
                out.append(w.restrict_to_labels(labels=[label]))
            else:
                nx, ny = n.get_components(label=label)
                out.append(
                    w.restrict_to_labels(u_x, labels=[label]) * nx
                    + w.restrict_to_labels(u_y, labels=[label]) * ny
                )
        return tuple(out)

    def functional_operator(self, func, x, mu, theta):
        hessian_u = torch.func.jacrev(torch.func.jacrev(func, 0), 0)(x, mu, theta)
        return -(hessian_u[..., 0, 0] + hessian_u[..., 1, 1])

    def functional_operator_bc(self) -> OrderedDict:
        def dirichlet(func, x, n, mu, theta):
            return func(x, mu, theta)

        def neumann(func, x, n, mu, theta):
            return torch.func.jacrev(func, 0)(x, mu, theta) @ n

        return OrderedDict(
            (label, dirichlet if label in DIRICHLET else neumann) for label in range(4)
        )


domain_x = Square2D([(0.0, 1.0), (0.0, 1.0)], is_main_domain=True)
for segment in domain_x.full_bc_domain():
    domain_x.add_bc_domain(segment)
sampler = TensorizedSampler([DomainSampler(domain_x), UniformParametricSampler([[1.0, 2.0]])])
space = NNxSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[20, 20, 20])
# LINESEARCH=grid: the 10-point logarithmic grid scimba uses (default: Armijo)
grid = os.environ.get("LINESEARCH") == "grid"
pinn = NaturalGradientPinnsElliptic(
    MixedLaplacian(space),
    bc_type="weak",
    bc_weight=30.0,
    one_loss_by_equation=True,
    **(
        {"type_linesearch": "logarithmic_grid", "data_linesearch": {"m": 10}}
        if grid
        else {}
    ),
)

start = timeit.default_timer()
pinn.solve(epochs=50, n_collocation=2000, n_bc_collocation=3000, verbose=False)
end = timeit.default_timer()
print(f"old scimba_torch (Dirichlet, {'grid' if grid else 'armijo'}), time for 50 epochs:", end - start)
print("best loss:", pinn.best_loss)
