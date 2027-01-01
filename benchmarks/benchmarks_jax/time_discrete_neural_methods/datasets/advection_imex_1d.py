"""1D advection, u_t + c u_x = 0, with c split into a slow (explicit) and a fast
(implicit) part and solved with IMEX schemes.

Port of ``1d_advection_imex_compare_order.py``: constants unchanged.
"""

from benchopt import BaseDataset

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.temporal_pde.advection import SteadyAdvectionND
from scimba_jax.time_discrete.butcher_tableau import (
    build_ars222_tableau,
    build_imex_euler_tableau,
    build_midpoint_tableau,
)

N_COLLOC = 1000
N_BC_COLLOC = 200
N_EPOCHS_INIT = 150
N_EPOCHS = 25

# number of time steps of each refinement level, one list per scheme
NT_LISTS = {
    "imex_euler": [80, 160, 320],
    "midpoint": [10, 20, 40],
    "ars222": [10, 20, 40],
}

DOMAIN_X = (0.0, 1.0)
DOMAIN_T = (0.0, 0.5)

SLOW_VELOCITY = 0.1
FAST_VELOCITY = 0.9
VELOCITY = SLOW_VELOCITY + FAST_VELOCITY


def exact_sol(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Gaussian bump advected at VELOCITY."""
    return scimba.xp.exp(-((x - (0.25 + VELOCITY * t)) ** 2) * 150)


def f_init(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Initial condition, u(0, x) = exact_sol(0, x)."""
    return exact_sol(scimba.xp.zeros_like(x), x)


class Dataset(BaseDataset):
    name = "advection_imex_1d"

    def get_data(self):
        key = scimba.random.key(0)

        dom_x = Segment1D(DOMAIN_X, is_main_domain=True)
        sampler = TensorizedSampler([DomainSampler(dom_x)], model_type="x")
        nn = MLP(in_size=1, out_size=1, hidden_sizes=[12] * 2, key=key)
        space = ApproximationSpace({"x": 1}, [(nn, "scalar", None)], model_type="x")

        tableaux = {
            "imex_euler": build_imex_euler_tableau(),
            "midpoint": build_midpoint_tableau(),
            "ars222": build_ars222_tableau(),
        }
        schemes = {
            name: {
                "tableau": tableau,
                "explicit_pde": SteadyAdvectionND(dom_x, DOMAIN_T, SLOW_VELOCITY),
                "implicit_pde": SteadyAdvectionND(dom_x, DOMAIN_T, FAST_VELOCITY),
                "nt_list": NT_LISTS[name],
                "n_epochs": N_EPOCHS,
            }
            for name, tableau in tableaux.items()
        }
        colloc_args = {"n_colloc": N_COLLOC, "n_bc_colloc": N_BC_COLLOC}
        return dict(
            dom_x=dom_x,
            dom_t=DOMAIN_T,
            sampler=sampler,
            space=space,
            f_init=f_init,
            exact_sol=exact_sol,
            discrete_pinn=schemes,
            n_epochs_init=N_EPOCHS_INIT,
            args_for_init={},
            args_for_run=colloc_args,
        )
