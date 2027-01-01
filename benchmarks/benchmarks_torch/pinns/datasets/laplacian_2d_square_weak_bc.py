import torch
from benchopt import BaseDataset

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_2d import Square2D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.elliptic_pde.laplacians import zeros
from scimba_torch.physical_models.elliptic_pde.linear_order_2 import LinearOrder2PDE

N_COLLOC = 1000
N_BC_COLLOC = 1000  # not used

DOMAIN_BOUNDS = [(-1.0, 1.0), (-1.0, 1.0)]


def f_rhs(x, mu):
    """Right-hand side function for the Laplacian PDE.

    Solution: u(x, y) = sin(pi * x) * sin(pi * y)
    """
    x1, x2 = x.get_components()
    return 2 * torch.pi**2 * torch.sin(torch.pi * x1) * torch.sin(torch.pi * x2)


class Dataset(BaseDataset):
    name = "laplacian_2d_square_weak_bc"
    parameters = {"hidden_layer_sizes": [[32, 32]], "n_colloc": [N_COLLOC]}

    def get_data(self):
        torch.manual_seed(0)

        # Use a dummy parameter domain with a single fixed value
        domain_mu = [[1.0, 1.0]]  # Single parameter with bounds [1.0, 1.0]
        domain = Square2D(DOMAIN_BOUNDS, is_main_domain=True)
        sampler = TensorizedSampler(
            [DomainSampler(domain), UniformParametricSampler(domain_mu)]
        )

        space = NNxSpace(
            1,  # nb_components
            1,  # nb_parameters (one dummy parameter)
            GenericMLP,
            domain,
            sampler,
            layer_sizes=self.hidden_layer_sizes,
        )

        # Use LinearOrder2PDE for the Laplacian with spatial_dim=2
        model = LinearOrder2PDE(
            space,
            spatial_dim=2,
            f=f_rhs,
            g=zeros,  # Dirichlet BCs with g=0
        )

        args_for_init = {
            "all": {"one_loss_by_equation": True, "bc_type": "weak"},
            "ANaGRAM": {"svd_threshold": 1e-2},
            "ENG": {"matrix_regularization": 1e-6},
            "SNG": {"tol": 1e-11},
        }
        args_for_run = {
            "n_colloc": self.n_colloc,
            "n_bc_colloc": self.n_colloc,
        }

        return dict(
            pde=model,
            space=space,
            sampler=sampler,
            args_for_init=args_for_init,
            args_for_run=args_for_run,
        )
