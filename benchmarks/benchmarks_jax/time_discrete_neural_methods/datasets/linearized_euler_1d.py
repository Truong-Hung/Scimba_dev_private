"""1D linearized Euler equations, periodic boundary conditions through a
periodic embedding of the network, for three architectures sized to have close
to the same number of degrees of freedom (~525).

Port of ``1d_linearized_euler_compare_architectures.py``: constants unchanged.
The regression test runs each scheme at a single ``nt`` (chosen per kind);
here it is refinement level 0, and further levels double it.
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
from scimba_jax.nonlinear_approximation.networks.pirate_net import PirateNet
from scimba_jax.nonlinear_approximation.networks.resnet_mlp import ResNet
from scimba_jax.physical_models.temporal_pde.linearized_euler import (
    SteadyLinearizedEuler,
)
from scimba_jax.time_discrete.butcher_tableau import (
    build_dirk_4_5_tableau,
    build_pareschi_russo_tableau,
    build_rk2_tableau,
    build_rk4_tableau,
)

N_COLLOC = 400
N_EPOCHS_INIT = 400
N_EPOCHS = 10
NT_EXPLICIT = 80
NT_IMPLICIT = 40

DOMAIN_X = (0.0, 2.0)
DOMAIN_T = (0.0, 1.75)

REGULARIZATION_ARGS = {
    "matrix_regularization": 1e-3,
    "adaptive_matrix_regularization": True,
    "linesearch": "strong-wolfe",
}

SCHEMES = {
    "rk2": (build_rk2_tableau, "explicit"),
    "rk4": (build_rk4_tableau, "explicit"),
    "pareschi_russo": (build_pareschi_russo_tableau, "implicit"),
    "dirk_4_5": (build_dirk_4_5_tableau, "implicit"),
}

ARCHITECTURES = {
    "MLP": lambda key: MLP(
        in_size=1,
        out_size=2,
        hidden_sizes=[20, 20],
        key=key,
        embedding="periodic",
        periods=[2.0],
    ),
    "ResNet": lambda key: ResNet(
        in_size=1,
        out_size=2,
        block_class=MLP,
        block_kwargs={
            "in_size": 6,
            "out_size": 6,
            "hidden_sizes": [6],
            "activation": "tanh",
        },
        n_blocks=6,
        key=key,
        embedding="periodic",
        periods=[2.0],
    ),
    "PirateNet": lambda key: PirateNet(
        in_size=1,
        out_size=2,
        hidden_size=7,
        n_blocks=5,
        key=key,
        embedding="periodic",
        periods=[2.0],
    ),
}


def exact_sol(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Exact (pressure, velocity) of two periodic Gaussian waves."""
    sigma = 0.02
    coeff = 1.0 / scimba.xp.sqrt(4.0 * scimba.xp.pi * sigma)
    x2_plus = ((x - t) % 2.0 - 1.0) ** 2
    x2_minus = ((x + t) % 2.0 - 1.0) ** 2
    p_plus_u = coeff * scimba.xp.exp(-x2_plus / (4.0 * sigma))
    p_minus_u = coeff * scimba.xp.exp(-x2_minus / (4.0 * sigma))
    pressure = 0.5 * (p_plus_u + p_minus_u)
    velocity = 0.5 * (p_plus_u - p_minus_u)
    return scimba.xp.concatenate((pressure, velocity), axis=-1)


def f_init(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Initial condition, (p, u)(0, x) = exact_sol(0, x)."""
    return exact_sol(scimba.xp.zeros_like(x), x)


class Dataset(BaseDataset):
    name = "linearized_euler_1d"
    parameters = {"architecture": list(ARCHITECTURES)}

    def get_data(self):
        key = scimba.random.key(0)

        dom_x = Segment1D(DOMAIN_X, is_main_domain=True)
        sampler = TensorizedSampler([DomainSampler(dom_x)], model_type="x")
        nn = ARCHITECTURES[self.architecture](key)
        space = ApproximationSpace({"x": 1}, [(nn, "vec", 2)], model_type="x")

        schemes = {}
        for name, (build_tableau, kind) in SCHEMES.items():
            pde = SteadyLinearizedEuler(
                main_domain=dom_x, time_domain=DOMAIN_T, bc="strong"
            )
            schemes[name] = {
                "tableau": build_tableau(),
                "explicit_pde": pde if kind == "explicit" else None,
                "implicit_pde": pde if kind == "implicit" else None,
                "nt_list": [NT_EXPLICIT if kind == "explicit" else NT_IMPLICIT],
                "n_epochs": N_EPOCHS,
            }
        # the same optimiser settings for the initial condition and the time steps
        args_for_init = {
            "initial_condition": REGULARIZATION_ARGS,
            "time_steps": REGULARIZATION_ARGS,
        }
        return dict(
            dom_x=dom_x,
            dom_t=DOMAIN_T,
            sampler=sampler,
            space=space,
            f_init=f_init,
            exact_sol=exact_sol,
            discrete_pinn=schemes,
            n_epochs_init=N_EPOCHS_INIT,
            args_for_init=args_for_init,
            args_for_run={"n_colloc": N_COLLOC},
        )
