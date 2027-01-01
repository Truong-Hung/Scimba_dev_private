import torch
from benchopt import BaseDataset

from scimba_torch.approximation_space.nn_space import NNxSpace
from scimba_torch.domain.meshless_domain.domain_nd import HypercubeND
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.elliptic_pde.linear_order_2 import LinearOrder2PDE

N_COLLOC = 10000

dim = 4
DOMAIN_BOUNDS = [(-1.0, 1.0)] * dim


def f_rhs(x, mu):
    """RHS such that u = prod_i sin(pi * x_i)."""
    # x is a LabelTensor
    x_components = x.get_components()
    result = dim * torch.pi**2
    for x_i in x_components:
        result = result * torch.sin(torch.pi * x_i)
    return result


def post_processing(inputs, x, mu):
    """Enforce homogeneous Dirichlet BC strongly: multiply by prod_i (1 - x_i^2)."""
    factor = 1.0
    for x_i in x.get_components():
        factor = factor * (1.0 - x_i**2)
    return inputs * factor


def functional_post_processing(u, x, mu, theta):
    """Pointwise counterpart of post_processing, for the natural gradient."""
    factor = 1.0
    for i in range(dim):
        factor = factor * (1.0 - x[i] ** 2)
    return u(x, mu, theta) * factor


class Laplacian4DDirichletStrongFormNoParam(LinearOrder2PDE):
    """Plain -Delta u = f, with no dependency on a parameter mu.

    LinearOrder2PDE's default operator scales by alpha = mu.get_components();
    with a dummy, near-constant mu (as the other datasets in this folder use),
    that constant input is functionally redundant with the first layer's bias,
    creating an exact zero direction in the natural-gradient Gram matrix. This
    subclass drops mu entirely (nb_parameters=0), matching the JAX benchmark.
    """

    def operator(self, w, x, mu):
        u = w.get_components()
        grad_u = torch.cat(tuple(self.grad(u, x)), dim=-1)
        div_grad_u = tuple(self.grad(grad_u[:, 0], x))[0]
        for i in range(1, self.spatial_dim):
            div_grad_u = div_grad_u + tuple(self.grad(grad_u[:, i], x))[i]
        return -div_grad_u

    def functional_operator(self, func, x, mu, theta):
        grad_u = torch.func.jacrev(func, 0)
        hessian_u = torch.func.jacrev(grad_u, 0, chunk_size=None)(x, mu, theta)
        return -sum(hessian_u[..., i, i] for i in range(self.spatial_dim))


class Dataset(BaseDataset):
    name = "laplacian_4d_hypercube_strong_bc"

    def get_data(self):
        torch.manual_seed(0)

        domain = HypercubeND(DOMAIN_BOUNDS, is_main_domain=True)
        sampler = TensorizedSampler(
            [DomainSampler(domain), UniformParametricSampler([])]
        )

        space = NNxSpace(
            1,  # nb_components
            0,  # nb_parameters: none, see Laplacian4DDirichletStrongFormNoParam
            GenericMLP,
            domain,
            sampler,
            layer_sizes=[24, 24, 24],
            post_processing=post_processing,
        )

        model = Laplacian4DDirichletStrongFormNoParam(space, spatial_dim=dim, f=f_rhs)

        args_for_init = {
            "all": {
                "one_loss_by_equation": True,
                "bc_type": "strong",
                "functional_post_processing": functional_post_processing,
            },
            "ANaGRAM": {"svd_threshold": 1e-1},
            "ENG": {"matrix_regularization": 1e-4},
            "SNG": {"tol": 1e-5},
        }
        args_for_run = {
            "n_colloc": N_COLLOC,
        }

        return dict(
            pde=model,
            space=space,
            sampler=sampler,
            args_for_init=args_for_init,
            args_for_run=args_for_run,
        )
