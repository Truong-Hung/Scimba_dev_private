r"""Solves the heat equation in 1D using a PINN.

.. math::

    \partial_t u - \partial_{xx} u & = 0 in \Omega \times (0, T) \\
    u & = 0 on \partial \Omega \times (0, T) \\
    u & = u_0 on \Omega \times {0}

where :math:`u: \Omega \times (0, T) \to \mathbb{R}` is the unknown function,
:math:`\Omega = (0, 1)` is the spatial domain and
:math:`(0, T) = (0, 1)` is the time domain.
Homogeneous Dirichlet boundary conditions are prescribed, and the initial condition
is a sine, so that :math:`u(t, x) = e^{-\pi^2 t} \sin(\pi x)`.

The equation is solved on a segment domain; strong boundary and initial conditions are
used, through the post-processing :math:`u = u_0(x) + t\, x (1 - x)\, N_\theta(t, x)`.
The solution is approximated with a standard temporal PINN trained with ENG optimizer.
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
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.temporal_pde.heat_equations import HeatND
from scimba_jax.plots.plots_nd import (
    plot_abstract_approx_space,
)

N_COLLOC = 900
N_EPOCHS = 50


def exact_sol(t: scimba.xp.ndarray, x: scimba.xp.ndarray):
    return scimba.xp.exp(-(t * scimba.xp.pi**2)) * scimba.xp.sin(scimba.xp.pi * x)


def f_init(x: scimba.xp.ndarray):
    t = scimba.xp.zeros_like(x)
    return exact_sol(t, x)


def post_processing(
    approx: scimba.xp.ndarray, t: scimba.xp.ndarray, x: scimba.xp.ndarray
) -> scimba.xp.ndarray:
    return f_init(x) + approx * t * x * (1.0 - x)


domain_t = (0.0, 1.0)
domain_x = [(0.0, 1.0)]

dx = Segment1D(domain_x[0], is_main_domain=True)
sampler = TensorizedSampler(
    [
        UniformTimeSampler(domain_t),
        DomainSampler(dx),
    ],
    model_type="t_x",
    bc=False,
    ic=False,
)

# create the model
model = HeatND(
    main_domain=dx,
    time_domain=domain_t,
    bc="strong",
    ic="strong",
    f_ic_rhs=lambda *args: f_init(*args),
)

# create the approximation space
key = scimba.random.key(0)

nn = MLP(in_size=2, out_size=1, hidden_sizes=[16, 16], key=key)

space = ApproximationSpace(
    {"x": 2},
    [(nn, "scalar", None)],
    model_type="t_x",
    post_processing=post_processing,
)
# create the pinn
print("\n\n")
print("@@@@@@@@@@@@@@@ train with ENG @@@@@@@@@@@@@@@@@@@@@@")
pinn = Projector(model, space, sampler)

key, sample_dict = sampler.sample(key, N_COLLOC)
loss0 = pinn.evaluate_loss(space, sample_dict)

print("initial loss: ", loss0)

start = timeit.default_timer()
key, pinn = pinn.project(key, space, N_EPOCHS, N_COLLOC)
end = timeit.default_timer()

print("best loss: ", pinn.best_loss)
print("time for %d epochs: " % N_EPOCHS, end - start)

plot_abstract_approx_space(
    pinn.space,
    dx,
    time_domain=domain_t,
    time_values=[0.0, 1e-3, 0.1],
    loss=pinn.losses,
    residual=pinn.model,
    solution=exact_sol,
    error=exact_sol,
    derivatives=["ux", "ut", "utx"],
    title="learning sol of 1D heat equation with TemporalPinns",
)

plt.show()
