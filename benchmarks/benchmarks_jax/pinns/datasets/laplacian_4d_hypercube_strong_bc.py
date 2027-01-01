from benchopt import BaseDataset

import scimba
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)

# from scimba_jax.nonlinear_approximation.losses.loss_computation import make_grad_theta
from scimba_jax.nonlinear_approximation.networks.mlp import MLP

# import scimba_jax
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

N_COLLOC = 10000

dim = 4
DOMAIN_BOUNDS = [(-1.0, 1.0)] * dim


def f_rhs(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """RHS such that u = prod_i sin(pi * x_i)."""
    return (
        dim
        * scimba.xp.pi**2
        * scimba.xp.prod(scimba.xp.sin(scimba.xp.pi * x), axis=-1, keepdims=True)
    )


def post_processing(
    approx: scimba.xp.ndarray, x: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """Enforce homogeneous Dirichlet BC strongly: multiply by prod_i (1 - x_i^2)."""
    return approx * scimba.xp.prod(1.0 - x**2)


class Dataset(BaseDataset):
    name = "laplacian_4d_hypercube_strong_bc"

    def get_data(self):
        key = scimba.random.key(0)

        domain = HypercubeND(DOMAIN_BOUNDS, is_main_domain=True)
        sampler = TensorizedSampler([DomainSampler(domain)], bc=False)
        nn = MLP(in_size=dim, out_size=1, hidden_sizes=[24, 24, 24], key=key)
        space = ApproximationSpace(
            {"x": dim},
            [(nn, "scalar", None)],
            model_type="x",
            post_processing=post_processing,
        )
        model = LaplacianDirichletND(
            domain, lambda *args: f_rhs(*args), bc="strong", model_type="x"
        )
        args_for_init = {
            "ANaGRAM": {"svd_threshold": 1e-1},
            "ENG": {"matrix_regularization": 1e-4},
            "MFENG": {"matrix_regularization": 1e-4},
        }
        args_for_run = {
            "n_colloc": N_COLLOC,
        }
        return dict(
            model=model,
            space=space,
            sampler=sampler,
            args_for_init=args_for_init,
            args_for_run=args_for_run,
        )
