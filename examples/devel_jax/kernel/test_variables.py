import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import (
    KernelFunction,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)


class GreenKernel(KernelFunction):
    """
    k(x, y) = x*(1-y) if x < y, else y*(1-x).

    true green's function for -d^2/dx^2 on (0,1) with Dirichlet BCs

    Parameters
    ----------
    """

    def __init__(self):
        pass

    def __call__(self, x: jnp.ndarray, y: jnp.ndarray, i=None) -> jnp.ndarray:
        x_val = x[0]
        y_val = y[0]
        return jnp.where(x_val < y_val, x_val * (1 - y_val), y_val * (1 - x_val))


# First example: test variables on a 1D domain
domain = Segment1D((0.0, 1.0), is_main_domain=True)
sampler = TensorizedSampler(
    [
        DomainSampler(domain),
    ],
    bc=True,
)

key = jax.random.key(0)
N = 10_000
key, sample_dict = sampler.sample(key, N, 2)
x_centers = sample_dict["interior"][0]
x_centers_bc = sample_dict["boundary"][0]

basis = KernelBasis(
    dim=1,
    output_dim=1,
    kernel_function=GreenKernel(),
    centers=x_centers,
    learnable_center_bool=False,
    basis_type="scalar",
)

variables = CollocationVariables(basis=basis, nb_variables=1, post_processing=None)

x_centers = jnp.sort(
    x_centers, axis=0
)  # Ensure centers are sorted for the Green's function

variables.dofsl = jnp.ones((len(x_centers), 1)) / N

u_interior = jax.vmap(lambda x: variables.evaluate(x))(x_centers)
u_true = (
    0.5 * x_centers * (1 - x_centers)
)  # True solution for the PDE with f=1 and Dirichlet BCs

plt.plot(x_centers, u_true, "-", label="True solution")
plt.plot(x_centers, u_interior, "--", label="Interior points")
plt.scatter(x_centers, jnp.zeros_like(x_centers), color="blue", label="Interior points")
plt.scatter(
    x_centers_bc, jnp.zeros_like(x_centers_bc), color="red", label="Boundary points"
)
plt.legend()
plt.title("Evaluation of variables at collocation points")
plt.xlabel("x")
plt.ylabel("Variable value")
plt.show()
