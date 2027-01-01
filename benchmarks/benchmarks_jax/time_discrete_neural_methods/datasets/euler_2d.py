"""2D compressible Euler equations: Shu's isentropic vortex advected by a
nonzero background velocity, on a disk large enough for the far-field
Dirichlet condition (freestream state, imposed weakly) to be exact.

Port of ``2d_euler_run_schemes.py``: constants unchanged. The regression test
runs each scheme at a single ``nt`` (chosen per kind); here it is refinement
level 0, and further levels double it.
"""

from benchopt import BaseDataset

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.temporal_pde.euler import SteadyEuler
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

GAMMA = 1.4
EPSILON = 5.0  # vortex strength
X0, Y0 = 0.0, 0.0  # vortex center at t=0
U_INF, V_INF = 1.0, 0.5  # background velocity: makes the vortex unsteady
R = 8.0  # disk radius; the vortex stays well clear of the boundary for all t

N_COLLOC = 1500
N_EPOCHS_INIT = 800
N_EPOCHS = 30
NT_EXPLICIT = 60  # large enough that every explicit scheme stays stable
NT_IMPLICIT = 10  # implicit schemes are unconditionally stable

DOMAIN_T = (0.0, 1.0)

SCHEMES = {
    "explicit_euler": (build_explicit_euler_tableau, "explicit"),
    "rk2": (build_rk2_tableau, "explicit"),
    "ssprk3": (build_ssprk3_tableau, "explicit"),
    "rk4": (build_rk4_tableau, "explicit"),
    "rk4_38": (build_rk4_38_tableau, "explicit"),
    "implicit_euler": (build_implicit_euler_tableau, "implicit"),
    "crank_nicolson": (build_crank_nicolson_tableau, "implicit"),
    "qin_zhang": (build_qin_zhang_tableau, "implicit"),
    "pareschi_russo": (build_pareschi_russo_tableau, "implicit"),
    "crouzeix": (build_crouzeix_tableau, "implicit"),
    "dirk_3_4": (build_dirk_3_4_tableau, "implicit"),
    "dirk_4_5": (build_dirk_4_5_tableau, "implicit"),
}


def exact_sol(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Shu's isentropic vortex, advected at (U_INF, V_INF) -- exact for all t."""
    xi = x[..., 0:1] - (X0 + U_INF * t)
    eta = x[..., 1:2] - (Y0 + V_INF * t)
    r2 = xi**2 + eta**2

    dT = (
        -(GAMMA - 1.0)
        * EPSILON**2
        / (8.0 * GAMMA * scimba.xp.pi**2)
        * scimba.xp.exp(1.0 - r2)
    )
    factor = EPSILON / (2.0 * scimba.xp.pi) * scimba.xp.exp(0.5 * (1.0 - r2))
    u = U_INF - factor * eta
    v = V_INF + factor * xi

    T = 1.0 + dT
    rho = T ** (1.0 / (GAMMA - 1.0))  # from p = rho^gamma and T = rho^(gamma-1)
    p = rho**GAMMA

    m_x = rho * u
    m_y = rho * v
    E = p / (GAMMA - 1.0) + 0.5 * rho * (u**2 + v**2)

    return scimba.xp.concatenate([rho, m_x, m_y, E], axis=-1)


def f_init(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Initial condition W(t=0, x)."""
    return exact_sol(scimba.xp.zeros_like(x[..., :1]), x)


W_INF = scimba.xp.array(
    [1.0, U_INF, V_INF, 1.0 / (GAMMA - 1.0) + 0.5 * (U_INF**2 + V_INF**2)]
)


def f_bc_rhs(x: scimba.xp.ndarray, n: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Far-field Dirichlet target: the constant freestream state."""
    return W_INF


class Dataset(BaseDataset):
    name = "euler_2d"

    def get_data(self):
        key = scimba.random.key(0)

        dom_x = Disk2D((0.0, 0.0), R, is_main_domain=True)
        sampler = TensorizedSampler([DomainSampler(dom_x)], model_type="x")
        nn = MLP(in_size=2, out_size=4, hidden_sizes=[12, 12], key=key)
        space = ApproximationSpace({"x": 2}, [(nn, "vec", 4)], model_type="x")

        schemes = {}
        for name, (build_tableau, kind) in SCHEMES.items():
            pde = SteadyEuler(
                main_domain=dom_x, time_domain=DOMAIN_T, gamma=GAMMA, f_bc_rhs=f_bc_rhs
            )
            schemes[name] = {
                "tableau": build_tableau(),
                "explicit_pde": pde if kind == "explicit" else None,
                "implicit_pde": pde if kind == "implicit" else None,
                "nt_list": [NT_EXPLICIT if kind == "explicit" else NT_IMPLICIT],
                "n_epochs": N_EPOCHS,
            }
        # the initial-condition fit and the time steps use different
        # regularizations in the original script
        args_for_init = {
            "initial_condition": {
                "linesearch": "strong-wolfe",
                "adaptive_matrix_regularization": True,
                "matrix_regularization": 1e-2,
            },
            "time_steps": {
                "linesearch": "strong-wolfe",
                "adaptive_matrix_regularization": True,
                "matrix_regularization": 1e-6,
            },
        }
        args_for_run = {"n_colloc": N_COLLOC}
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
            args_for_run=args_for_run,
        )
