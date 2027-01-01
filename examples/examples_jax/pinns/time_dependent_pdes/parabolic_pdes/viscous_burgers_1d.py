r"""Solves the viscous Burgers advection equation in 1D using a PINN.

.. math::

    \partial_t u + \partial_x \frac {u^2}{2} - \sigma \partial_{xx} u & = 0 in \Omega \times (0, T) \\
    u & = g on \partial \Omega \times (0, T) \\
    u & = u_0 on \Omega \times {0}

where :math:`u: \partial \Omega \times (0, T) \to \mathbb{R}` is the unknown function, :math:`\Omega \subset \mathbb{R}` is the spatial domain and :math:`(0, T) \subset \mathbb{R}` is the time domain.
Dirichlet boundary conditions are prescribed.

The equation is solved on a segment domain; weak boundary and initial conditions are used.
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
from scimba_jax.physical_models.temporal_pde.viscous_burgers import ViscousBurgers1D
from scimba_jax.plots.plots_nd import (
    plot_abstract_approx_space,
)

N_COLLOC = 2000
N_BC_COLLOC = 2000
N_IC_COLLOC = 2000
N_EPOCHS = 200


def f_init(x: scimba.xp.ndarray):
    return -scimba.xp.sin(scimba.xp.pi * x)


domain_t = (0.0, 1.0)
domain_x = [(-1.0, 1.0)]

dx = Segment1D(domain_x[0], is_main_domain=True)
sampler = TensorizedSampler(
    [
        UniformTimeSampler(domain_t),
        DomainSampler(dx),
    ],
    model_type="t_x",
    bc=True,
    ic=True,
)

# create the model
model = ViscousBurgers1D(
    main_domain=dx,
    time_domain=domain_t,
    bc="weak",
    ic="weak",
    f_ic_rhs=lambda *args: f_init(*args),
    sigma=1e-2 / scimba.xp.pi,
)

key = scimba.random.key(42)

# create the pinn

print("@@@@@@@@@@@@@@@ train with ENG @@@@@@@@@@@@@@@@@@@@@@")
nn = MLP(in_size=2, out_size=1, hidden_sizes=[12, 12, 12], key=key)

space = ApproximationSpace(
    {"x": 1},
    [(nn, "scalar", None)],
    model_type="t_x",
)
pinn = Projector(model, space, sampler)

start = timeit.default_timer()
key, pinn = pinn.project(key, space, N_EPOCHS, N_COLLOC, N_BC_COLLOC, N_IC_COLLOC)
end = timeit.default_timer()

print("best loss: ", pinn.best_loss)
print("time for %d epochs: " % N_EPOCHS, end - start)

plot_abstract_approx_space(
    pinn.space,
    dx,
    time_domain=domain_t,
    loss=pinn.losses,
    residual=pinn.model,
    title=("Approximated solution of 1D viscous Burgers equation"),
)

plt.show()
