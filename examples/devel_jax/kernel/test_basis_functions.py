import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from scimba_jax.domains.meshless_domains.domains_1d import Segment1D
from scimba_jax.domains.meshless_domains.domains_2d import Disk2D
from scimba_jax.linear_approximation.basis.kernel_basis import KernelBasis
from scimba_jax.linear_approximation.basis.kernel_function import (
    GaussianKernel,
)
from scimba_jax.nonlinear_approximation.integration.monte_carlo import (
    DomainSampler,
    TensorizedSampler,
)


def plot_1d_basis_functions(basis, x_centers, x_centers_bc):
    plt.plot([0, 1], [0, 0], "k", linewidth=2)
    plt.scatter(
        x_centers, jnp.zeros_like(x_centers), color="blue", label="Interior points"
    )
    plt.scatter(
        x_centers_bc, jnp.zeros_like(x_centers_bc), color="red", label="Boundary points"
    )
    plt.legend()
    plt.title("Collocation points")
    plt.xlabel("x")
    plt.yticks([])

    ## plot basis functions
    x = jnp.linspace(-0.5, 1.5, 200)[:, None]
    for i in range(len(x_centers)):
        val = jax.vmap(lambda x_: basis(i, x_))(x)
        plt.plot(x[:, 0], val, label=f"Basis function {i}")
    plt.show()


def plot_2d_basis_functions(basis, x_centers, x_centers_bc):
    n_basis = len(x_centers)
    n_cols = int(jnp.ceil(jnp.sqrt(n_basis)))
    n_rows = int(jnp.ceil(n_basis / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    if n_basis == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    x = jnp.linspace(-1.5, 1.5, 40)
    y = jnp.linspace(-1.5, 1.5, 40)
    X, Y = jnp.meshgrid(x, y)
    xy_stack = jnp.stack([X.flatten(), Y.flatten()], axis=-1)

    for i in range(n_basis):
        ax = axes[i]
        basis_vmap = jax.vmap(lambda pt: basis(i, pt), in_axes=0)
        Z = basis_vmap(xy_stack).reshape(X.shape)

        ax.contourf(X, Y, Z, levels=20, cmap="turbo")
        # Only plot the center of this specific basis function
        ax.scatter(
            [x_centers[i, 0]],
            [x_centers[i, 1]],
            color="red",
            marker="x",
            s=60,
            label="Center",
        )

        # Optionally plot the domain boundary
        theta_circle = jnp.linspace(0, 2 * jnp.pi, 100)
        ax.plot(jnp.cos(theta_circle), jnp.sin(theta_circle), "k--", alpha=0.5)

        ax.set_title(f"Basis {i}")
        ax.axis("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide any unused subplots
    for i in range(n_basis, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()


# First example: Plot basis functions on a 1D domain
domain = Segment1D((0.0, 1.0), is_main_domain=True)
sampler = TensorizedSampler(
    [
        DomainSampler(domain),
    ],
    bc=True,
)

key = jax.random.key(0)
key, sample_dict = sampler.sample(key, 5, 2)
x_centers = sample_dict["interior"][0]
x_centers_bc = sample_dict["boundary"][0]

basis = KernelBasis(
    dim=1,
    output_dim=1,
    kernel_function=GaussianKernel(sigma=0.1),
    centers=x_centers,
    learnable_center_bool=False,
    basis_type="scalar",
)

# plot collocation points and segment domain
plot_1d_basis_functions(basis, x_centers, x_centers_bc)


# Second example: Plot basis functions on a 2D domain
domain = Disk2D((0.0, 0.0), 1, is_main_domain=True)
sampler = TensorizedSampler(
    [
        DomainSampler(domain),
    ],
    bc=True,
)

key = jax.random.key(0)
key, sample_dict = sampler.sample(key, 9, 25)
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

plot_2d_basis_functions(basis, x_centers, x_centers_bc)


# print(basis(20, jnp.array([0.1, 0.2])))
