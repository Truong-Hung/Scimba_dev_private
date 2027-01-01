import pytest
import torch

from scimba_torch.approximation_space.nn_space import NNtSpace
from scimba_torch.integration.monte_carlo import TensorizedSampler
from scimba_torch.integration.monte_carlo_parameters import UniformParametricSampler
from scimba_torch.integration.monte_carlo_time import UniformTimeSampler
from scimba_torch.neural_nets.coordinates_based_nets.mlp import (
    GenericMLP,
)
from scimba_torch.physical_models.ode.damped_harmonic_oscillator import (
    DampedHarmonicOscillator,
)
from scimba_torch.physical_models.ode.rigid_body import RigidBody
from scimba_torch.physical_models.ode.simple_ode import SimpleODE

# %%

N_COLLOC = 5

ODE_KEYS = ["simple_ode", "damped_harmonic_oscillator", "rigid_body"]
ODE_DICT = {
    # key: (ODE class, n_equations, n_parameters)
    "simple_ode": (SimpleODE, 1, 1),
    "damped_harmonic_oscillator": (DampedHarmonicOscillator, 2, 1),
    "rigid_body": (RigidBody, 3, 3),
}


def create_ode(ode_model, n_equations, n_parameters):
    def exact_sol(t, mu):
        return torch.zeros_like(t.x).expand(-1, n_equations)

    def f_ini(mu):
        return torch.zeros_like(mu.x).expand(-1, n_equations)

    def initial(mu):
        return torch.zeros_like(mu.x).expand(-1, n_equations)

    def exact(t, mu):
        return torch.zeros_like(t.x).expand(-1, n_equations)

    def rhs_func(w, t, mu):
        return torch.zeros_like(w.w)

    domain_t = (0.0, 1.0)
    domain_mu = [(0.0, 1.0)] * n_parameters

    sampler = TensorizedSampler(
        [UniformTimeSampler(domain_t), UniformParametricSampler(domain_mu)]
    )

    space = NNtSpace(n_equations, n_parameters, GenericMLP, sampler, layer_sizes=[2, 3])
    return ode_model(space, init=f_ini, rhs_func=rhs_func)


@pytest.mark.parametrize("ode_key", ODE_KEYS)
def test_ode_models(ode_key):
    ode_class, n_equations, n_parameters = ODE_DICT[ode_key]
    ode = create_ode(ode_class, n_equations, n_parameters)

    t, mu = ode.space.integrator.sample(N_COLLOC)
    w = ode.space.evaluate(t, mu)
    r = ode.operator(w, t, mu)
    rhs = ode.rhs(w, t, mu)
    init = ode.initial_condition(mu)

    if n_equations == 1:
        assert r.shape == (N_COLLOC, 1)
        assert rhs.shape == (N_COLLOC, 1)
        assert init.shape == (N_COLLOC, 1)
    else:
        assert len(r) == n_equations
        for r_i in r:
            assert isinstance(r_i, torch.Tensor)
            assert r_i.shape == (N_COLLOC, 1)
        assert rhs.shape == (N_COLLOC, n_equations)
        assert init.shape == (N_COLLOC, n_equations)
