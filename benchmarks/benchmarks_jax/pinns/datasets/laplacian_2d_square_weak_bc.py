from benchopt import BaseDataset

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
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

N_COLLOC = 1000
N_BC_COLLOC = 1000

DOMAIN_BOUNDS = [(-1.0, 1.0), (-1.0, 1.0)]


def f_rhs(xy: scimba.xp.ndarray) -> scimba.xp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


class Dataset(BaseDataset):
    name = "laplacian_2d_square_weak_bc"
    parameters = {"hidden_layer_sizes": [[32, 32]], "n_colloc": [N_COLLOC]}

    def get_data(self):
        key = scimba.random.key(0)

        domain = Square2D(DOMAIN_BOUNDS, is_main_domain=True)
        sampler = TensorizedSampler([DomainSampler(domain)], bc=True)
        nn = MLP(in_size=2, out_size=1, hidden_sizes=self.hidden_layer_sizes, key=key)
        space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x")
        model = LaplacianDirichletND(
            domain, lambda *args: f_rhs(*args), bc="weak", model_type="x"
        )
        args_for_init = {
            "ANaGRAM": {"svd_threshold": 1e-2},
        }
        args_for_run = {
            "n_colloc": self.n_colloc,
            "n_bc_colloc": self.n_colloc,
        }
        return dict(
            model=model,
            space=space,
            sampler=sampler,
            args_for_init=args_for_init,
            args_for_run=args_for_run,
        )
