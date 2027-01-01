r"""Learns the exact solution of a linearized Euler equation in 1D.

The goal is to learn a function from :math:`\mathbb{R} \times \mathbb{R} \times \mathbb{R} \to \mathbb{R}^2`.

This example compares three projection methods: Adam, SS-BFGS and natural gradient preconditioning.
"""

import timeit

import matplotlib.pyplot as plt

import scimba
from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_time import (
    UniformTimeSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import (
    Projector,
)
from scimba_jax.physical_models.function_approximator.function_approximator import (
    FunctionApproximator,
)
from scimba_jax.plots.plots_nd import (
    plot_abstract_approx_spaces,
)

N_EPOCHS = 50
N_EPOCHS_ADAM = 2000
N_EPOCHS_SSBFGS = 2000

N_COLLOC = 900


def exact_solution(t, x):
    D = 0.02
    coeff = 1 / (4 * scimba.xp.pi * D) ** 0.5
    p_plus_u = coeff * scimba.xp.exp(-((x - t - 1) ** 2) / (4 * D))
    p_minus_u = coeff * scimba.xp.exp(-((x + t - 1) ** 2) / (4 * D))
    p = (p_plus_u + p_minus_u) / 2
    u = (p_plus_u - p_minus_u) / 2
    return scimba.xp.concatenate((p, u), axis=-1)


dx = Segment1D((-1.0, 3.0), is_main_domain=True)
domain_t = (0.0, 0.5)
sampler = TensorizedSampler(
    [
        UniformTimeSampler(domain_t),
        DomainSampler(dx),
    ],
    model_type="t_x",
    bc=False,
    ic=False,
)

key = scimba.random.key(0)


print("\n@@@@@@@@@@@@@@@ with Adam @@@@@@@@@@@@@@@@@@@@@@")

nn = MLP(in_size=2, out_size=2, hidden_sizes=[32, 32], key=key)

space = ApproximationSpace({"x": 1}, [(nn, "vec", 2)], model_type="t_x")

model = FunctionApproximator(
    main_domain=dx,
    size=2,
    model_type="t_x",
    f_rhs=lambda *args: exact_solution(*args),
    time_domain=domain_t,
)
projector = Projector(model, space, sampler, optimizer="Adam")

start = timeit.default_timer()
key, projector = projector.project(key, space, N_EPOCHS_ADAM, N_COLLOC)
end = timeit.default_timer()
print("best loss: ", projector.best_loss)
print("time for %d epochs: " % N_EPOCHS_ADAM, end - start)

print("\n@@@@@@@@@@@@@@@ with SS-BFGS @@@@@@@@@@@@@@@@@@@@@@")

nn = MLP(in_size=2, out_size=2, hidden_sizes=[32, 32], key=key)

space2 = ApproximationSpace({"x": 1}, [(nn, "vec", 2)], model_type="t_x")

projector2 = Projector(model, space2, sampler, optimizer="SS-BFGS")

start = timeit.default_timer()
key, projector2 = projector2.project(key, space2, N_EPOCHS_SSBFGS, N_COLLOC)
end = timeit.default_timer()
print("best loss: ", projector2.best_loss)
print("time for %d epochs: " % N_EPOCHS_ADAM, end - start)

print("@@@@@@@@@@@@@@@ with ENG @@@@@@@@@@@@@@@@@@@@@@")

nn = MLP(in_size=2, out_size=2, hidden_sizes=[32, 32], key=key)
space3 = ApproximationSpace({"x": 1}, [(nn, "vec", 2)], model_type="t_x")

projector3 = Projector(model, space3, sampler)

start = timeit.default_timer()
key, projector3 = projector3.project(key, space3, N_EPOCHS, N_COLLOC)
end = timeit.default_timer()
print("best loss: ", projector3.best_loss)
print("time for %d epochs: " % N_EPOCHS, end - start)

plot_abstract_approx_spaces(
    (projector.space, projector2.space, projector3.space),
    dx,
    time_domains=domain_t,
    loss=(projector.losses, projector2.losses, projector3.losses),
    solution=exact_solution,
    error=exact_solution,
)

plt.show()
