r"""Solves a 2D Poisson problem by kernel collocation.

.. math::

    -\Delta u = f \text{ in } \Omega = (-1, 1)^2, \qquad u = 0 \text{ on } \partial\Omega,

with :math:`f` such that :math:`u(x, y) = \sin(\pi x) \sin(\pi y)`. The solution is
expanded on Gaussian kernels (:math:`\sigma = 0.5`) centered on the 1000 interior
collocation points; the PDE and the Dirichlet condition (at 100 boundary points)
are solved in the least-squares sense.
"""

import matplotlib.pyplot as plt

import scimba
from scimba_jax.domains.meshless_domains.domains_2d import Square2D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import GaussianKernel
from scimba_jax.linear_approximation.collocation.collocation_elliptic import (
    EllipticCollocationScheme,
)
from scimba_jax.linear_approximation.variables.collocation_variables import (
    CollocationVariables,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)
from scimba_jax.physical_models.elliptic_pde.laplacians import LaplacianDirichletND

N_COLLOC = 1000
N_BC_COLLOC = 100


key = scimba.random.key(0)


def f_rhs(xy: scimba.xp.ndarray, mu) -> scimba.xp.ndarray:
    x, y = xy[0:1], xy[1:2]
    return (
        2
        * scimba.xp.pi**2
        * scimba.xp.sin(scimba.xp.pi * x)
        * scimba.xp.sin(scimba.xp.pi * y)
    )


def f_bc(xy: scimba.xp.ndarray, n, mu) -> scimba.xp.ndarray:
    x, _ = xy[0:1], xy[1:2]
    return scimba.xp.zeros_like(x)


def exact_sol(xy: scimba.xp.ndarray, mu) -> scimba.xp.ndarray:
    x, y = xy[:, 0:1], xy[:, 1:2]
    return scimba.xp.sin(scimba.xp.pi * x) * scimba.xp.sin(scimba.xp.pi * y)


domain_x = [(-1.0, 1.0), (-1.0, 1.0)]

dx = Square2D(domain_x, is_main_domain=True)
sampler = TensorizedSampler([DomainSampler(dx)], bc=True)

# sample the domain
key, sample_dict = sampler.sample(key, N_COLLOC, N_BC_COLLOC)

pde = LaplacianDirichletND(
    dx, lambda *args: f_rhs(*args), bc="weak", f_bc_rhs=lambda *args: f_bc(*args)
)

x_centers = sample_dict["interior"][0]
x_centers_bc = sample_dict["boundary"][0]

basis = KernelBasis(
    dim=2,
    output_dim=1,
    kernel_function=GaussianKernel(sigma=0.5),
    centers=x_centers,
    learnable_center_bool=False,
    basis_type="scalar",
)

variables = CollocationVariables(
    basis=basis,
    nb_variables=1,
)

scheme = EllipticCollocationScheme(
    pde=pde,
    variables=variables,
    collocation_points=x_centers,
    bc_collocation_points=x_centers_bc,
)

# print(scheme.pde.physical_residuals["boundary"].construct_residual)

A = scheme.assembly_scheme()
print(A.shape)
scheme = EllipticCollocationScheme.solve(scheme)


# Evaluate the solution
# create test grid for evaluation
x_eval = scimba.xp.linspace(-1, 1, 50)
y_eval = scimba.xp.linspace(-1, 1, 50)
xx, yy = scimba.xp.meshgrid(x_eval, y_eval)
xy_eval = scimba.xp.stack([xx.flatten(), yy.flatten()], axis=-1)

var = scheme.variables
u_kernel = scimba.vmap(lambda x: var.evaluate(x))(xy_eval)
# True solution for the PDE with f=1 and Dirichlet BCs
u_true = exact_sol(xy_eval, None)
error = scimba.xp.linalg.norm(u_kernel - u_true) / scimba.xp.linalg.norm(u_true)
print(f"Relative L2 error at collocation points: {error:.2e}")

# Plot the solution side by side with the true solution

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.contourf(xx, yy, u_kernel.reshape(xx.shape), levels=50, cmap="turbo")
plt.colorbar()
plt.title("Kernel solution")
plt.subplot(1, 2, 2)
plt.contourf(xx, yy, u_true.reshape(xx.shape), levels=50, cmap="turbo")
plt.colorbar()
plt.title("True solution")
plt.show()
