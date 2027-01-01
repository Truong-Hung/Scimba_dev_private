from __future__ import annotations

import pytest

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa: E501
    AbstractApproxSpace,
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    SAMPLE_TYPE,
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_time import (
    UniformTimeSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.partition_parameters import (
    default_combine,
    default_partition,
)
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    Projector,
)
from scimba_jax.nonlinear_approximation.optimizers.optimizers import (
    AbstractPhysicInformedGradientDescent,
)
from scimba_jax.physical_models.temporal_pde.linearized_euler import LinearizedEuler

NDARRAY_TYPE = scimba.xp.ndarray

N_COLLOC = 11


class DummyPIGD(AbstractPhysicInformedGradientDescent):
    def preconditioned_grad(
        self,
        space: AbstractApproxSpace,
        cur_grad: NDARRAY_TYPE,
        sample_dict: SAMPLE_TYPE,
    ) -> tuple[NDARRAY_TYPE, DummyPIGD]:
        return cur_grad, self


def exact_solution(t, x):
    D = 0.02
    coeff = 1 / (4 * scimba.xp.pi * D) ** 0.5
    p_plus_u = coeff * scimba.xp.exp(-((x - t - 1) ** 2) / (4 * D))
    p_minus_u = coeff * scimba.xp.exp(-((x + t - 1) ** 2) / (4 * D))
    p = (p_plus_u + p_minus_u) / 2
    u = (p_plus_u - p_minus_u) / 2
    return scimba.xp.concatenate((p, u), axis=-1)


def initial_solution(x):
    return exact_solution(scimba.xp.zeros_like(x), x)


def get_pinn_weak_bc_system():
    key = scimba.random.key(0)
    t_min, t_max = 0.0, 0.5
    domain_t = (t_min, t_max)
    domain_x = Segment1D((-1.0, 3.0), is_main_domain=True)

    sampler = TensorizedSampler(
        [
            UniformTimeSampler(domain_t),
            DomainSampler(domain_x),
        ],
        model_type="t_x",
    )
    nn = MLP(in_size=2, out_size=2, hidden_sizes=[8, 8], key=key)
    space = ApproximationSpace({"x": 1}, [(nn, "vec", 2)], model_type="t_x")
    model = LinearizedEuler(
        main_domain=domain_x,
        time_domain=domain_t,
        f_ic_rhs=lambda *args: initial_solution(*args),
    )
    custom_weights = {
        "interior": [1.0, 2.0],
        "boundary": [10.0, 20.0],
        "ic interior": [10.0, 20.0],
    }

    pinn = Projector(
        model,
        space,
        sampler,
        weights=custom_weights,
    )

    return pinn


@pytest.fixture(scope="module")
def pinn_weak_bc_system():
    yield get_pinn_weak_bc_system()


@pytest.mark.parametrize("linesearch", ["logarithmic_grid", "armijo", "strong-wolfe"])
def test_abstract_pigd_init(pinn_weak_bc_system, linesearch):
    pinn = pinn_weak_bc_system
    optimizer = DummyPIGD(
        pinn.space,
        pinn.losses_function,
        pinn.evaluator,
        pinn.losses,
        default_partition,
        default_combine,
        linesearch=linesearch,
    )

    assert isinstance(optimizer, AbstractPhysicInformedGradientDescent)
    assert optimizer.space is pinn.space
    assert optimizer.losses_function is pinn.losses_function
    assert optimizer.evaluator is pinn.evaluator
    assert optimizer.losses is pinn.losses
    assert optimizer.partition is default_partition
    assert optimizer.combine is default_combine
    assert optimizer.linesearch == linesearch


@pytest.mark.parametrize("linesearch", ["logarithmic_grid", "armijo", "strong-wolfe"])
def test_abstract_pigd_linesearch_fn(pinn_weak_bc_system, linesearch):
    pinn = pinn_weak_bc_system
    optimizer = DummyPIGD(
        pinn.space,
        pinn.losses_function,
        pinn.evaluator,
        pinn.losses,
        default_partition,
        default_combine,
        linesearch=linesearch,
    )

    key = scimba.random.key(0)
    _, sample_dict = pinn.sampler.sample(key, N_COLLOC)
    cur_grad, new_grad, new_opt = optimizer.grad_and_precond_grad(
        pinn.space, sample_dict
    )
    eta, new_loss, new_space = new_opt.linesearch_fn(
        pinn.space, cur_grad, new_grad, sample_dict
    )
    assert isinstance(eta, NDARRAY_TYPE)
    # LOSS_VALUE_TYPE = dict[str, NDARRAY_TYPE]
    assert isinstance(new_loss, dict)
    assert all(isinstance(key, str) for key in new_loss.keys())
    assert all(isinstance(val, NDARRAY_TYPE) for val in new_loss.values())
    assert isinstance(new_space, AbstractApproxSpace)
