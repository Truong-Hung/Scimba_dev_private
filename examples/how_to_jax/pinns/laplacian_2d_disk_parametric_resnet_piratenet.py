r"""Solves a 2D Poisson PDE with Dirichlet BCs and two parameters.

.. math::

    -\mu_1 \delta u & = f in \Omega \times M \\
    u & = g on \partial \Omega \times M

where :math:`x = (x_1, x_2) \in \Omega` (the unit disk), :math:`f` such that
:math:`u(x_1, x_2, \mu) = \mu_1 \exp(-\mu_2 (x_1^2 + x_2^2))`, and
:math:`\mu = (\mu_1, \mu_2) \in M = [1, 2] \times [0.1, 0.5]`. Boundary
conditions are enforced strongly. This emulates the torch example
``examples/examples_torch/pinns/stationary_pdes/elliptic_pdes/laplacian_2d_disk_parametric.py``.

This validates the JAX :class:`~scimba_jax.nonlinear_approximation.networks.
pirate_net.PirateNet` architecture: an MLP, a ResNet, and a PirateNet with
similar capacity are trained on the same problem (same collocation points,
same optimizer, same number of epochs), and the three trained approximation
spaces are compared with :func:`plot_abstract_approx_spaces`.

The three networks are sized to have close to the same number of degrees of
freedom (~960): a ResNet block (MLP-of-2-layers) and a PirateNet block
(3 dense layers + U/V gates) each pack more parameters per block than a
plain MLP layer, so matching "width" and "depth" alone does not match
parameter counts -- their hidden sizes/block counts are tuned accordingly.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo_parameters import (
    UniformParametricSampler,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.nonlinear_approximation.networks.pirate_net import PirateNet
from scimba_jax.nonlinear_approximation.networks.resnet_mlp import ResNet
from scimba_jax.nonlinear_approximation.numerical_solvers.projectors import Projector
from scimba_jax.physical_models.abstract_physical_model import AbstractPhysicalModel
from scimba_jax.physical_models.abstract_residuals import InteriorResidual
from scimba_jax.plots.plots_nd import plot_abstract_approx_spaces

N_COLLOC = 1000
N_EPOCHS = 500

key = jax.random.key(0)


def f_rhs(xy: jnp.ndarray, mu: jnp.ndarray) -> jnp.ndarray:
    x1, x2 = xy[0:1], xy[1:2]
    mu1, sigma = mu[0:1], mu[1:2]
    a = x1**2 + x2**2
    return -4 * mu1**2 * sigma * (-1.0 + sigma * a) * jnp.exp(-sigma * a)


def exact_sol(xy: jnp.ndarray, mu: jnp.ndarray) -> jnp.ndarray:
    x1, x2 = xy[..., 0:1], xy[..., 1:2]
    mu1, sigma = mu[..., 0:1], mu[..., 1:2]
    return mu1 * jnp.exp(-sigma * (x1**2 + x2**2))


def post_processing(
    inputs: jnp.ndarray, x: jnp.ndarray, mu: jnp.ndarray
) -> jnp.ndarray:
    x1, x2 = x[0:1], x[1:2]
    mu1, sigma = mu[0:1], mu[1:2]
    phi = x1**2 + x2**2 - 1.0
    boundary_value = mu1 * jnp.exp(-sigma)
    return inputs * phi + boundary_value


domain_x = Disk2D((0.0, 0.0), 1, is_main_domain=True)
domain_mu = [(1.0, 2.0), (0.1, 0.5)]
sampler = TensorizedSampler(
    [DomainSampler(domain_x), UniformParametricSampler(domain_mu)], bc=False
)


class Laplacian2DDirichletStrongForm2ParamsResidual(InteriorResidual):
    """``-mu_1 * laplacian(u) = f``: only the first parameter is a diffusivity."""

    def __init__(self, domain, f_rhs):
        super().__init__(domain=domain, size=1, model_type="x_mu", f_rhs=f_rhs)

    def construct_residual(self, *vars):
        rho = vars[0]
        lap = rho.laplacian("x")
        return -lap * (lambda x, mu: mu[0:1])


class Laplacian2DDirichletStrongForm2Params(AbstractPhysicalModel):
    """Strong-form Dirichlet BC: no boundary residual, enforced by post_processing."""

    def __init__(self, main_domain, f_rhs):
        super().__init__(main_domain=main_domain)
        self.physical_residuals = {
            "interior": Laplacian2DDirichletStrongForm2ParamsResidual(
                main_domain, f_rhs
            ),
        }


model = Laplacian2DDirichletStrongForm2Params(domain_x, f_rhs)

title = (
    "Solving "
    + r"$-\mu_1\nabla^2 u = 4\mu_1^2\mu_2(1-\mu_2(x^2+y^2))e^{-\mu_2(x^2+y^2)}$"
    + " on the unit disk"
)

print("\n\n")
print("@@@@@@@@@@@@@@@ train an MLP @@@@@@@@@@@@@@@@@@@@@")

key, key_mlp = jax.random.split(key)
nn_mlp = MLP(
    in_size=4, out_size=1, hidden_sizes=[20, 20, 20], activation="tanh", key=key_mlp
)
space_mlp = ApproximationSpace(
    {"x": 2, "mu": 2},
    [(nn_mlp, "scalar", 1)],
    model_type="x_mu",
    post_processing=post_processing,
)
pinn_mlp = Projector(model, space_mlp, sampler)
key, pinn_mlp = pinn_mlp.project(key, space_mlp, N_EPOCHS, N_COLLOC)
print("best loss: ", pinn_mlp.best_loss)

print("\n\n")
print("@@@@@@@@@@@@@@@ train a ResNet @@@@@@@@@@@@@@@@@@@@@")

key, key_resnet = jax.random.split(key)
nn_resnet = ResNet(
    in_size=4,
    out_size=1,
    block_class=MLP,
    block_kwargs={
        "in_size": 9,
        "out_size": 9,
        "hidden_sizes": [9],
        "activation": "tanh",
    },
    n_blocks=5,
    activation="tanh",
    key=key_resnet,
)
space_resnet = ApproximationSpace(
    {"x": 2, "mu": 2},
    [(nn_resnet, "scalar", 1)],
    model_type="x_mu",
    post_processing=post_processing,
)
pinn_resnet = Projector(model, space_resnet, sampler)
key, pinn_resnet = pinn_resnet.project(key, space_resnet, N_EPOCHS, N_COLLOC)
print("best loss: ", pinn_resnet.best_loss)

print("\n\n")
print("@@@@@@@@@@@@@@@ train a PirateNet @@@@@@@@@@@@@@@@@@@@@")

key, key_pirate = jax.random.split(key)
# a small Fourier embedding lifts the 4-dimensional (x, mu) input to a
# dimension comparable to hidden_size, as is standard practice for PirateNet
nn_pirate = PirateNet(
    in_size=4,
    out_size=1,
    hidden_size=7,
    n_blocks=3,
    activation="tanh",
    embedding="fourier",
    n_fourier_features=4,
    key=key_pirate,
)
space_pirate = ApproximationSpace(
    {"x": 2, "mu": 2},
    [(nn_pirate, "scalar", 1)],
    model_type="x_mu",
    post_processing=post_processing,
)
pinn_pirate = Projector(model, space_pirate, sampler)
key, pinn_pirate = pinn_pirate.project(key, space_pirate, N_EPOCHS, N_COLLOC)
print("best loss: ", pinn_pirate.best_loss)

plot_abstract_approx_spaces(
    (pinn_mlp.space, pinn_resnet.space, pinn_pirate.space),
    (domain_x,),
    (domain_mu,),
    loss=(pinn_mlp.losses, pinn_resnet.losses, pinn_pirate.losses),
    residual=(pinn_mlp.model, pinn_resnet.model, pinn_pirate.model),
    error=exact_sol,
    draw_contours=True,
    n_drawn_contours=20,
    parameters_values="mean",
    title=title,
    titles=("MLP", "ResNet", "PirateNet"),
)
plt.show()
