import jax

import scimba
from scimba_jax.domains.meshless_domains.base import SurfacicDomain
from scimba_jax.domains.meshless_domains.domains_2d import Circle2D
from scimba_jax.nonlinear_approximation.approximation_spaces.approximation_spaces import (  # noqa 501
    ApproximationSpace,
)
from scimba_jax.nonlinear_approximation.networks.mlp import MLP
from scimba_jax.physical_models.boundary_residuals import (
    DirichletResidual,
    NeumannResidual,
    RobinResidual,
)

# Enable JAX 64-bit mode for testing
jax.config.update("jax_enable_x64", True)

CENTER = scimba.xp.array((0.0, 0.0))
RADIUS = 1.0


def test_dirichlet_residual_construct_residual():
    """Test construct_residual of DirichletResidual."""

    domain_xy = Circle2D(CENTER, RADIUS)
    # domain_mu = []
    model_type = "x_mu"
    boundaries: dict[str, SurfacicDomain] = {"circle": domain_xy}

    dirichlet = DirichletResidual(boundaries, model_type=model_type)

    N_COLLOC = 10
    key = scimba.random.key(0)

    theta = scimba.xp.linspace(0.0, 2.0 * scimba.xp.pi, N_COLLOC)
    xy = scimba.xp.array([scimba.xp.cos(theta), scimba.xp.sin(theta)]).T
    n = scimba.xp.array([scimba.xp.cos(theta), scimba.xp.sin(theta)]).T - CENTER
    # print(xy.shape)
    mu = scimba.xp.zeros((N_COLLOC, 0))

    nn = MLP(in_size=2, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x_mu")
    rho = space.create_variables()

    rho_batched = scimba.vmap(rho[0], in_axes=(None, 0, 0))

    rho_dirichlet = dirichlet.pre_processed_construct_residual(*rho)

    assert rho_dirichlet.f_type == "x_n_mu"

    rho_dirichlet_batched = scimba.vmap(rho_dirichlet, in_axes=(None, 0, 0, 0))

    assert scimba.xp.all(
        rho_dirichlet_batched(space, xy, n, mu) == rho_batched(space, xy, mu)
    )


def test_neumann_residual_construct_residual():
    """Test construct_residual of NeumannResidual."""

    domain_xy = Circle2D(CENTER, RADIUS)
    # domain_mu = []
    model_type = "x_mu"
    boundaries: dict[str, SurfacicDomain] = {"circle": domain_xy}

    neumann = NeumannResidual(boundaries, model_type=model_type)

    N_COLLOC = 10
    key = scimba.random.key(0)

    theta = scimba.xp.linspace(0.0, 2.0 * scimba.xp.pi, N_COLLOC)
    xy = scimba.xp.array([scimba.xp.cos(theta), scimba.xp.sin(theta)]).T
    n = scimba.xp.array([scimba.xp.cos(theta), scimba.xp.sin(theta)]).T - CENTER
    # print(xy.shape)
    mu = scimba.xp.zeros((N_COLLOC, 0))

    nn = MLP(in_size=2, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x_mu")
    rho = space.create_variables()

    rho_neumann = neumann.pre_processed_construct_residual(*rho)

    assert rho_neumann.f_type == "x_n_mu"

    rho_neumann_batched = scimba.vmap(rho_neumann, in_axes=(None, 0, 0, 0))

    grad_x = scimba.grad(lambda xy, mu: nn(xy)[0], argnums=0)
    grad_x_eval = scimba.vmap(grad_x, in_axes=(0, 0))(xy, mu)
    dot_batched = scimba.vmap(lambda x, n: x @ n, in_axes=(0, 0))
    diff = rho_neumann_batched(space, xy, n, mu) - dot_batched(grad_x_eval, n)[:, None]
    # Two evaluation paths: equal bit for bit on JAX, 7e-18 apart on torch.
    assert scimba.xp.max(scimba.xp.abs(diff)) < 1e-14


def test_robin_residual_construct_residual():
    """Test construct_residual of RobinResidual."""

    domain_xy = Circle2D(CENTER, RADIUS)
    # domain_mu = []
    model_type = "x_mu"
    boundaries: dict[str, SurfacicDomain] = {"circle": domain_xy}

    robin = RobinResidual(
        boundaries,
        model_type=model_type,
        A=scimba.xp.eye(2),
        alpha=0.5,
        beta=0.5,
    )

    N_COLLOC = 10
    key = scimba.random.key(0)

    theta = scimba.xp.linspace(0.0, 2.0 * scimba.xp.pi, N_COLLOC)
    xy = scimba.xp.array([scimba.xp.cos(theta), scimba.xp.sin(theta)]).T
    n = scimba.xp.array([scimba.xp.cos(theta), scimba.xp.sin(theta)]).T - CENTER
    # print(xy.shape)
    mu = scimba.xp.zeros((N_COLLOC, 0))

    nn = MLP(in_size=2, out_size=1, hidden_sizes=[2, 2], key=key)
    space = ApproximationSpace({"x": 2}, [(nn, "scalar", None)], model_type="x_mu")
    rho = space.create_variables()

    rho_batched = scimba.vmap(rho[0], in_axes=(None, 0, 0))

    rho_robin = robin.pre_processed_construct_residual(*rho)

    assert rho_robin.f_type == "x_n_mu"

    rho_robin_batched = scimba.vmap(rho_robin, in_axes=(None, 0, 0, 0))

    grad_x = scimba.grad(lambda xy, mu: nn(xy)[0], argnums=0)
    grad_x_eval = scimba.vmap(grad_x, in_axes=(0, 0))(xy, mu)
    dot_batched = scimba.vmap(lambda x, n: x @ n, in_axes=(0, 0))

    expected = (
        0.5 * rho_batched(space, xy, mu) + 0.5 * dot_batched(grad_x_eval, n)[:, None]
    )
    assert scimba.xp.allclose(rho_robin_batched(space, xy, n, mu), expected)
