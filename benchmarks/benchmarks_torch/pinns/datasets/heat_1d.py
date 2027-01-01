import torch
from benchopt import BaseDataset

from scimba_torch.approximation_space.nn_space import NNxtSpace
from scimba_torch.domain.meshless_domain.domain_1d import Segment1D
from scimba_torch.integration.monte_carlo import DomainSampler, TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import GenericMLP
from scimba_torch.physical_models.temporal_pde.heat_equation import (
    HeatEquation1DDirichletStrongForm,
)
from scimba_torch.utils.scimba_tensors import LabelTensor

N_COLLOC = 900
N_BC_COLLOC = 2000
N_IC_COLLOC = 2000

T_MIN, T_MAX = 0.0, 1.0
DOMAIN_X = (0.0, 1.0)
# HeatEquation1DDirichletStrongForm reuses Laplacian1DDirichletStrongForm as its
# space_component, whose operator multiplies by mu as a diffusion coefficient
# (unlike the JAX HeatResidual, which has no such coefficient) -- so mu can't
# just be dropped (nb_parameters=0) the way it is for e.g. BimaterialElectrostatic;
# it needs a single near-constant "coefficient" parameter fixed at 1.0.
DOMAIN_MU = [(1.0, 1.0 + 1e-5)]


def exact_sol(t: LabelTensor, x: LabelTensor) -> torch.Tensor:
    """Exact solution u(t, x) = exp(-t * pi^2) * sin(pi * x)."""
    t1 = t.get_components()
    x1 = x.get_components()
    return torch.exp(-(t1 * torch.pi**2)) * torch.sin(torch.pi * x1)


def f_ini(x: LabelTensor, mu: LabelTensor) -> torch.Tensor:
    """Initial condition, u(0, x) = exact_sol(0, x)."""
    t = LabelTensor(torch.zeros_like(x.x))
    return exact_sol(t, x)


class Dataset(BaseDataset):
    name = "heat_1d"

    def get_data(self):
        torch.manual_seed(0)

        domain_x = Segment1D(DOMAIN_X, is_main_domain=True)
        sampler = TensorizedSampler(
            [
                UniformTimeSampler((T_MIN, T_MAX)),
                DomainSampler(domain_x),
                UniformParametricSampler(DOMAIN_MU),
            ]
        )

        space = NNxtSpace(1, 1, GenericMLP, domain_x, sampler, layer_sizes=[16, 16])
        # g defaults to zero, matching exact_sol vanishing at x=0 and x=1.
        pde = HeatEquation1DDirichletStrongForm(space, init=f_ini)

        args_for_init = {
            "all": {"bc_type": "weak", "ic_type": "weak"},
            "ANaGRAM": {"svd_threshold": 5e-4},
            "SNG": {"tol": 1e-9},
        }
        args_for_run = {
            "n_colloc": N_COLLOC,
            "n_bc_colloc": N_BC_COLLOC,
            "n_ic_colloc": N_IC_COLLOC,
        }

        return dict(
            pde=pde,
            space=space,
            sampler=sampler,
            args_for_init=args_for_init,
            args_for_run=args_for_run,
        )
