"""1D viscous Burgers equation with a source term, homogeneous Dirichlet
boundary conditions imposed strongly, solved with explicit and implicit
Runge-Kutta schemes.

Port of ``1d_viscous_burgers_with_source_compare_order.py``: constants
unchanged, including the per-scheme ``nt`` sweeps and epoch budgets, which
were tuned there (explicit schemes stay just above their explicit-diffusion
stability wall, multi-stage schemes get more epochs per stage).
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
from scimba_jax.physical_models.temporal_pde.viscous_burgers import ViscousBurgers
from scimba_jax.time_discrete.butcher_tableau import (
    build_crank_nicolson_tableau,
    build_crouzeix_tableau,
    build_dirk_3_4_tableau,
    build_dirk_4_5_tableau,
    build_explicit_euler_tableau,
    build_implicit_euler_tableau,
    build_pareschi_russo_tableau,
    build_qin_zhang_tableau,
    build_rk2_tableau,
    build_rk4_38_tableau,
    build_rk4_tableau,
    build_ssprk3_tableau,
)

N_COLLOC = 500
N_EPOCHS_INIT = 800

SIGMA = 1e-2

DOMAIN_X = (0.0, 1.0)
DOMAIN_T = (0.0, 1.0)

# per scheme: (build_tableau, kind, nt of each refinement level, epochs/stage)
SCHEMES = {
    "explicit_euler": (build_explicit_euler_tableau, "explicit", [40, 80, 160], 30),
    "rk2": (build_rk2_tableau, "explicit", [16, 32, 64], 30),
    "ssprk3": (build_ssprk3_tableau, "explicit", [8, 16, 32], 30),
    "rk4": (build_rk4_tableau, "explicit", [8, 10, 12, 16], 100),
    "rk4_38": (build_rk4_38_tableau, "explicit", [9, 12, 16], 100),
    "implicit_euler": (build_implicit_euler_tableau, "implicit", [40, 80, 160], 30),
    "crank_nicolson": (build_crank_nicolson_tableau, "implicit", [16, 32, 64], 30),
    "qin_zhang": (build_qin_zhang_tableau, "implicit", [16, 32, 64], 60),
    "pareschi_russo": (build_pareschi_russo_tableau, "implicit", [16, 32, 64], 60),
    "crouzeix": (build_crouzeix_tableau, "implicit", [8, 16, 32], 60),
    "dirk_3_4": (build_dirk_3_4_tableau, "implicit", [4, 6, 8, 12], 100),
    "dirk_4_5": (build_dirk_4_5_tableau, "implicit", [2, 3, 4], 100),
}


def exact_sol(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Exact solution u(t, x) = sin(2 pi x) exp(-t)."""
    return scimba.xp.sin(2 * scimba.xp.pi * x) * scimba.xp.exp(-t)


def f_init(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Initial condition, u(0, x) = exact_sol(0, x)."""
    return exact_sol(scimba.xp.zeros_like(x), x)


def post_processing(
    approx: scimba.xp.ndarray, x: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    """Strong homogeneous Dirichlet condition at x = 0 and x = 1."""
    return approx * x * (1.0 - x)


def rhs(t: scimba.xp.ndarray, x: scimba.xp.ndarray, sigma: float) -> scimba.xp.ndarray:
    """Source term making exact_sol a solution."""
    exp_neg_t = scimba.xp.exp(-t)
    sin_x = scimba.xp.sin(2 * scimba.xp.pi * x)
    cos_x = scimba.xp.cos(2 * scimba.xp.pi * x)
    return (
        exp_neg_t
        * sin_x
        * (2 * scimba.xp.pi * (cos_x * exp_neg_t + 2 * scimba.xp.pi * sigma) - 1.0)
    )


class Dataset(BaseDataset):
    name = "viscous_burgers_1d"

    def get_data(self):
        key = scimba.random.key(0)

        dom_x = Segment1D(DOMAIN_X, is_main_domain=True)
        sampler = TensorizedSampler([DomainSampler(dom_x)], model_type="x")
        nn = MLP(in_size=1, out_size=1, hidden_sizes=[16] * 3, key=key)
        space = ApproximationSpace(
            {"x": 1},
            [(nn, "scalar", None)],
            model_type="x",
            post_processing=post_processing,
        )

        schemes = {}
        for name, (build_tableau, kind, nt_list, n_epochs) in SCHEMES.items():
            pde = ViscousBurgers(dom_x, DOMAIN_T, rhs, sigma=SIGMA)
            schemes[name] = {
                "tableau": build_tableau(),
                "explicit_pde": pde if kind == "explicit" else None,
                "implicit_pde": pde if kind == "implicit" else None,
                "nt_list": nt_list,
                "n_epochs": n_epochs,
            }
        colloc_args = {"n_colloc": N_COLLOC}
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
