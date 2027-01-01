r"""Solves the linearized Euler equations in 1D using a PINN.

.. math::

    \partial_t p + \partial_x u & = f_1 in \Omega \times (0, T) \\
    \partial_t u + \partial_x p & = f_2 in \Omega \times (0, T) \\
    p & = g_1 on \partial \Omega \times (0, T) \\
    u & = g_2 on \partial \Omega \times (0, T) \\
    p & = p_0 on \Omega \times {0} \\
    u & = u_0 on \Omega \times {0}

where :math:`p: \partial \Omega \times (0, T) \to \mathbb{R}` and :math:`u: \partial \Omega \times (0, T) \to \mathbb{R}` are the unknown functions, :math:`\Omega \subset \mathbb{R}` is the spatial domain and :math:`(0, T) \subset \mathbb{R}` is the time domain. Dirichlet boundary conditions are prescribed.

The equation is solved on a segment domain; weak boundary and initial
conditions are used, and the ENG (energy natural gradient) optimizer is used
throughout (see ``linearized_euler_1d_check_optimizers.py`` for a comparison
of optimizers on this same problem).

This validates the JAX :class:`~scimba_jax.nonlinear_approximation.networks.
pirate_net.PirateNet` architecture: an MLP, a ResNet, and a PirateNet with
similar capacity are trained on the same problem (same collocation points,
same optimizer, same number of epochs), and the three trained approximation
spaces are compared with :func:`plot_abstract_approx_spaces`.

The three networks are sized to have close to the same number of degrees of
freedom (~1200): a ResNet block (MLP-of-2-layers) and a PirateNet block
(3 dense layers + U/V gates) each pack more parameters per block than a
plain MLP layer, so matching "width" and "depth" alone does not match
parameter counts -- their hidden sizes/block counts are tuned accordingly.
This also matters for training speed: the ENG optimizer solves a dense
P x P system every step, so its cost grows roughly like P^2 to P^3, and
leaving the networks dof-mismatched here would make some of them far
slower to train than others for reasons unrelated to the architecture
itself.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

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
from scimba_jax.nonlinear_approximation.networks.pirate_net import PirateNet
from scimba_jax.nonlinear_approximation.networks.resnet_mlp import ResNet
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.temporal_pde.linearized_euler import LinearizedEuler
from scimba_jax.plots.plots_nd import (
    plot_abstract_approx_spaces,
)


def exact_solution(t, x):
    D = 0.02
    coeff = 1 / (4 * jnp.pi * D) ** 0.5
    p_plus_u = coeff * jnp.exp(-((x - t - 1) ** 2) / (4 * D))
    p_minus_u = coeff * jnp.exp(-((x + t - 1) ** 2) / (4 * D))
    p = (p_plus_u + p_minus_u) / 2
    u = (p_plus_u - p_minus_u) / 2
    return jnp.concatenate((p, u), axis=-1)


def initial_solution(x):
    return exact_solution(jnp.zeros_like(x), x)


N_EPOCHS = 50
N_COLLOC = 1000
N_BC_COLLOC = 2000
N_IC_COLLOC = 2000

t_min, t_max = 0.0, 0.5
domain_t = (t_min, t_max)
domain_x = [(-1.0, 3.0)]
dx = Segment1D(domain_x[0], is_main_domain=True)

sampler = TensorizedSampler(
    [
        UniformTimeSampler(domain_t),
        DomainSampler(dx),
    ],
    model_type="t_x",
)

# create the model
model = LinearizedEuler(
    main_domain=dx, time_domain=domain_t, f_ic_rhs=lambda *args: initial_solution(*args)
)

key = jax.random.key(0)

print("\n\n")
print("@@@@@@@@@@@@@@@ train an MLP @@@@@@@@@@@@@@@@@@@@@")

key, key_mlp = jax.random.split(key)
nn_mlp = MLP(
    in_size=2, out_size=2, hidden_sizes=[32, 32], activation="tanh", key=key_mlp
)
space_mlp = ApproximationSpace({"x": 1}, [(nn_mlp, "vec", 2)], model_type="t_x")
pinn_mlp = Projector(model, space_mlp, sampler)
key, pinn_mlp = pinn_mlp.project(
    key, space_mlp, N_EPOCHS, N_COLLOC, N_BC_COLLOC, N_IC_COLLOC
)
print("best loss: ", pinn_mlp.best_loss)

print("\n\n")
print("@@@@@@@@@@@@@@@ train a ResNet @@@@@@@@@@@@@@@@@@@@@")

key, key_resnet = jax.random.split(key)
nn_resnet = ResNet(
    in_size=2,
    out_size=2,
    block_class=MLP,
    block_kwargs={
        "in_size": 8,
        "out_size": 8,
        "hidden_sizes": [8],
        "activation": "tanh",
    },
    n_blocks=8,
    activation="tanh",
    key=key_resnet,
)
space_resnet = ApproximationSpace({"x": 1}, [(nn_resnet, "vec", 2)], model_type="t_x")
pinn_resnet = Projector(model, space_resnet, sampler)
key, pinn_resnet = pinn_resnet.project(
    key, space_resnet, N_EPOCHS, N_COLLOC, N_BC_COLLOC, N_IC_COLLOC
)
print("best loss: ", pinn_resnet.best_loss)

print("\n\n")
print("@@@@@@@@@@@@@@@ train a PirateNet @@@@@@@@@@@@@@@@@@@@@")

key, key_pirate = jax.random.split(key)
# a small Fourier embedding lifts the 2-dimensional (t, x) input to a
# dimension comparable to hidden_size, as is standard practice for PirateNet
nn_pirate = PirateNet(
    in_size=2,
    out_size=2,
    hidden_size=8,
    n_blocks=4,
    activation="tanh",
    embedding="fourier",
    n_fourier_features=4,
    key=key_pirate,
)
space_pirate = ApproximationSpace({"x": 1}, [(nn_pirate, "vec", 2)], model_type="t_x")
pinn_pirate = Projector(model, space_pirate, sampler)
key, pinn_pirate = pinn_pirate.project(
    key, space_pirate, N_EPOCHS, N_COLLOC, N_BC_COLLOC, N_IC_COLLOC
)
print("best loss: ", pinn_pirate.best_loss)


plot_abstract_approx_spaces(
    (pinn_mlp.space, pinn_resnet.space, pinn_pirate.space),
    dx,
    components=[0, 1],
    time_domains=domain_t,
    time_values=[t_max],
    # loss=(pinn_mlp.losses, pinn_resnet.losses, pinn_pirate.losses),
    residual=(pinn_mlp.model, pinn_resnet.model, pinn_pirate.model),
    solution=exact_solution,
    error=exact_solution,
    title="solving LinearizedEuler with TemporalPinns",
    titles=("MLP", "ResNet", "PirateNet"),
)

plt.show()
