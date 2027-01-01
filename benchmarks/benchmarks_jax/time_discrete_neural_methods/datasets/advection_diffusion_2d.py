"""2D advection-diffusion, u_t + a . grad u - sigma lap u = 0, periodic on
(-1, 1)^2.

Solved with discrete PINNs with IMEX schemes, advection explicit and diffusion
implicit (collocation points, epochs per stage). The network has a periodic
embedding: a discrete PINN has no characteristic foot to wrap, so periodicity
must come from the network. (The old neural semi-Lagrangian solver was removed
on 2026-11-18.)
"""

from benchopt import BaseDataset

import scimba
from scimba_jax.domains.meshless_domains.base import VolumetricDomain
from scimba_jax.domains.meshless_domains.domains_nd import HypercubeND
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.model_class.funcparam_scalar import (
    ParamScalarFunction,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.abstract_physical_model import (
    PHYSICAL_RESIDUALS_TYPE,
    AbstractPhysicalModel,
)
from scimba_jax.physical_models.abstract_residuals import (
    PARAM_FUNC_TYPE,
    InteriorResidual,
)
from scimba_jax.physical_models.temporal_pde.advection import SteadyAdvectionND
from scimba_jax.time_discrete.butcher_tableau import (
    build_ars222_tableau,
    build_imex_euler_tableau,
    build_midpoint_tableau,
)

DIM = 2

N_COLLOC = 2000 * DIM
N_EPOCHS_INIT = 300
N_EPOCHS = 30

# number of time steps of each refinement level
NT_LIST = [8, 16, 32]
DIFFUSION_COEFFICIENT = 0.1
VELOCITY = 1.0  # advection speed, identical in every direction
FREQUENCY = scimba.xp.pi

# End time set so that the diffusive decay halves the amplitude of the
# solution's oscillating part.
END_TIME = scimba.xp.log(2.0) / (DIM * DIFFUSION_COEFFICIENT * FREQUENCY**2)
DOMAIN_T = (0.0, float(END_TIME))

# Phase shift per axis, so that no two axes carry the same phase.
PHASE_SHIFT = scimba.xp.linspace(0, 1 - 1 / DIM, DIM)


def exact_sol(t: scimba.xp.ndarray, x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Exact solution: a single advecting/diffusing Fourier mode."""
    x = scimba.xp.atleast_2d(x)
    t = scimba.xp.atleast_1d(t).reshape(x.shape[0], 1)[:, 0]
    arg = scimba.xp.sum(x - PHASE_SHIFT[None, :] - VELOCITY * t[:, None], axis=1)
    decay = scimba.xp.exp(-DIM * DIFFUSION_COEFFICIENT * FREQUENCY**2 * t)
    result = 2 + scimba.xp.sin(FREQUENCY * arg) * decay
    return result if result.shape[0] == 1 else result.reshape(-1, 1)


def f_init(x: scimba.xp.ndarray) -> scimba.xp.ndarray:
    """Initial condition, u(0, x) = exact_sol(0, x)."""
    t = scimba.xp.zeros((1,)) if x.ndim == 1 else scimba.xp.zeros((x.shape[0], 1))
    return exact_sol(t, x)


class SteadyDiffusionResidual(InteriorResidual):
    """Interior residual -sigma lap(u) of the semi-discrete diffusion.

    Args:
        domain: Spatial domain.
        time_domain: Time interval ``(t0, T)``.
        sigma: Constant, isotropic diffusion coefficient.
    """

    def __init__(
        self,
        domain: VolumetricDomain,
        time_domain: tuple[float, float],
        sigma: float,
    ):
        super().__init__(domain=domain, size=1, model_type="x", time_domain=time_domain)
        self.sigma = sigma

    def construct_residual(self, *vars: PARAM_FUNC_TYPE) -> PARAM_FUNC_TYPE:
        """Compute -sigma lap(u).

        Args:
            *vars: The network variables (u as the first element).

        Returns:
            The residual as a ParamScalarFunction.
        """
        u = vars[0]
        assert isinstance(u, ParamScalarFunction)
        return -self.sigma * u.laplacian("x")


class SteadyDiffusionND(AbstractPhysicalModel):
    """Semi-discrete isotropic diffusion, without boundary residual.

    Only meant for a network that is periodic by construction: `SteadyHeatND`
    would do, but it has no diffusion coefficient.

    Args:
        main_domain: Spatial domain.
        time_domain: Time interval ``(t0, T)``.
        sigma: Constant, isotropic diffusion coefficient.
    """

    def __init__(
        self,
        main_domain: VolumetricDomain,
        time_domain: tuple[float, float],
        sigma: float,
    ):
        super().__init__(main_domain=main_domain, time_domain=time_domain)
        self.physical_residuals: PHYSICAL_RESIDUALS_TYPE = {
            self.main_domain.get_label(): SteadyDiffusionResidual(
                main_domain, time_domain, sigma
            ),
        }


class Dataset(BaseDataset):
    name = "advection_diffusion_2d"

    def get_data(self):
        key = scimba.random.key(0)

        dom_x = HypercubeND([(-1.0, 1.0)] * DIM, is_main_domain=True)
        sampler = TensorizedSampler([DomainSampler(dom_x)], model_type="x")
        nn = MLP(in_size=DIM, out_size=1, hidden_sizes=[7 * DIM] * 3, key=key)
        space = ApproximationSpace({"x": DIM}, [(nn, "scalar", None)], model_type="x")

        periodic_nn = MLP(
            in_size=DIM,
            out_size=1,
            hidden_sizes=[7 * DIM] * 3,
            key=key,
            embedding="periodic",
            periods=[2.0] * DIM,
        )
        periodic_space = ApproximationSpace(
            {"x": DIM}, [(periodic_nn, "scalar", None)], model_type="x"
        )
        tableaux = {
            "imex_euler": build_imex_euler_tableau(),
            "midpoint": build_midpoint_tableau(),
            "ars222": build_ars222_tableau(),
        }
        discrete_pinn = {
            name: {
                "tableau": tableau,
                # no boundary residual: periodicity comes from the network
                "explicit_pde": SteadyAdvectionND(dom_x, DOMAIN_T, VELOCITY, bc="none"),
                "implicit_pde": SteadyDiffusionND(
                    dom_x, DOMAIN_T, DIFFUSION_COEFFICIENT
                ),
                "nt_list": NT_LIST,
                "n_epochs": N_EPOCHS,
                "space": periodic_space,
            }
            for name, tableau in tableaux.items()
        }

        colloc_args = {"n_colloc": N_COLLOC}
        return dict(
            dom_x=dom_x,
            dom_t=DOMAIN_T,
            sampler=sampler,
            space=space,
            f_init=f_init,
            exact_sol=exact_sol,
            n_epochs_init=N_EPOCHS_INIT,
            args_for_init={},
            args_for_run=colloc_args,
            discrete_pinn=discrete_pinn,
        )
